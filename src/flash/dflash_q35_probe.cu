// Explicit eager CLI validation adapter, not an optimized serving path.
#include "dflash_q35_probe.h"
#include "../kernels/gemv.cuh"
#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <vector>

namespace q35_dflash {
namespace {
constexpr int H = kDflHid, V = kDflVocab, B = kDflBlock, M = kDflDrafts;
constexpr int F = kDflTaps * H;
constexpr int HEAD_TILE_ROWS = 4096;
static_assert(V % 16 == 0 && HEAD_TILE_ROWS % 16 == 0);
static_assert(sizeof(bf16) == 2);

void check_cuda(cudaError_t rc, const char* what) {
    if (rc != cudaSuccess)
        throw std::runtime_error(std::string("Q35 target probe ") + what + ": " + cudaGetErrorString(rc));
}
const bf16* bf16_matrix(const SafeTensors& st, const char* name, int n, int k) {
    const auto& t = st.get(name);
    if (t.dtype != "BF16" || t.shape != std::vector<long long>{n,k} ||
        t.nbytes != size_t(n)*k*sizeof(bf16) || !t.data)
        throw std::runtime_error(std::string("Q35 target probe incompatible matrix: ") + name);
    return reinterpret_cast<const bf16*>(t.data);
}
__global__ void round_logits(float* logits, size_t n) {
    const size_t i = size_t(blockIdx.x)*blockDim.x + threadIdx.x;
    if (i < n) logits[i] = __bfloat162float(__float2bfloat16(logits[i]));
}
} // namespace

struct TargetProbe::Impl {
    int device, max_rows, next_pos = 0;
    bool reuse_head;
    Precision precision;
    cudaStream_t stream = nullptr;
    std::vector<void*> allocations;
    size_t bytes = 0;
    std::unique_ptr<Drafter> drafter;
    W16 head{};
    const bf16* embedding = nullptr;
    bf16 *tap = nullptr, *block = nullptr, *hidden = nullptr;
    float* logits = nullptr;
    float* merged = nullptr;
    int *position = nullptr, *seed = nullptr, *tokens = nullptr;

    Impl(int dev, int rows, bool reuse, Precision p)
        : device(dev), max_rows(rows), reuse_head(reuse), precision(p) {}
    ~Impl() {
        int old = -1;
        (void)cudaGetDevice(&old);
        if (cudaSetDevice(device) == cudaSuccess) {
            if (stream) (void)cudaStreamSynchronize(stream);
            drafter.reset(); // its caller-owned stream must outlive it
            for (auto i = allocations.rbegin(); i != allocations.rend(); ++i)
                (void)cudaFree(*i);
            if (stream) (void)cudaStreamDestroy(stream);
        }
        if (old >= 0) (void)cudaSetDevice(old);
    }
    void select_device() const { check_cuda(cudaSetDevice(device), "select device"); }
    void sync() const {
        check_cuda(cudaGetLastError(), "kernel launch");
        check_cuda(cudaStreamSynchronize(stream), "stream synchronization");
    }
    template<class T> T* alloc(size_t count) {
        void* p = nullptr;
        check_cuda(cudaMalloc(&p, count*sizeof(T)), "allocate");
        try { allocations.push_back(p); }
        catch (...) { (void)cudaFree(p); throw; }
        bytes += count*sizeof(T);
        return static_cast<T*>(p);
    }
    void initialize(const SafeTensors& target, const std::string& path) {
        if (max_rows < B || max_rows > 16384)
            throw std::invalid_argument("Q35 target probe invalid tap capacity");
        embedding = bf16_matrix(target, "model.language_model.embed_tokens.weight", V,H);
        const bf16* lm = reuse_head ? nullptr : bf16_matrix(target, "lm_head.weight", V,H);
        select_device();
        check_cuda(cudaStreamCreateWithFlags(&stream,cudaStreamNonBlocking), "create stream");
        {
            SafeTensors draft;
            draft.open(path);
            drafter = std::make_unique<Drafter>(draft,device,stream,precision);
        }
        // Row-tile packing is independent across consecutive 16-row groups.
        // Stage at most 16 MiB of raw BF16 at a time rather than a second
        // full 1 GB head. This is an exact BF16 diagnostic head, not QEngine's
        // usual quantized verifier head.
        if (!reuse_head) {
        auto* packed = alloc<uint4>(w16_bytes(V,H)/sizeof(uint4));
        bf16* tmp = nullptr;
        check_cuda(cudaMalloc(reinterpret_cast<void**>(&tmp), size_t(HEAD_TILE_ROWS)*H*sizeof(bf16)), "head scratch");
        try {
            for (int off=0; off<V; off+=HEAD_TILE_ROWS) {
                const int n=std::min(HEAD_TILE_ROWS,V-off);
                check_cuda(cudaMemcpyAsync(tmp,lm+size_t(off)*H,size_t(n)*H*sizeof(bf16),
                                          cudaMemcpyHostToDevice,stream),"head upload");
                auto* dst=packed+size_t(off)*H*sizeof(bf16)/sizeof(uint4);
                repack_w16(tmp,n,H,dst,stream);
                sync();
            }
        } catch (...) { (void)cudaFree(tmp); throw; }
        check_cuda(cudaFree(tmp),"free head scratch");
        head = W16{packed,V,H};
        }
        tap = alloc<bf16>(size_t(max_rows)*F);
        block = alloc<bf16>(B*H);
        hidden = alloc<bf16>(M*H);
        if (reuse_head) merged = alloc<float>(M*kDflTopK*2);
        else logits = alloc<float>(size_t(M)*V);
        position = alloc<int>(1);
        seed = alloc<int>(1);
        tokens = alloc<int>(B);
    }
    void require_pos(int pos) const {
        if (pos != next_pos || pos < 0 || pos >= 1048576)
            throw std::runtime_error("Q35 target probe discontinuous committed position");
    }
};

TargetProbe::TargetProbe(int device,const SafeTensors& target,const std::string& draft_file,int max_rows,
                         bool reuse_target_head,Precision precision)
    : impl_(std::make_unique<Impl>(device,max_rows,reuse_target_head,precision)) {
    impl_->initialize(target,draft_file);
}
TargetProbe::~TargetProbe() = default;
bf16* TargetProbe::taps() const { return impl_->tap; }
size_t TargetProbe::allocated_bytes() const { return impl_->bytes+impl_->drafter->allocated_bytes(); }

void TargetProbe::reset(int first_pos) {
    auto& d=*impl_;
    if (first_pos<0 || first_pos>=1048576)
        throw std::invalid_argument("Q35 target probe invalid first position");
    d.select_device();
    d.drafter->reset();
    d.sync();
    d.next_pos=first_pos;
}
void TargetProbe::append(int pos,int rows,int tap_row_offset) {
    auto& d=*impl_;
    d.select_device();
    d.require_pos(pos);
    if (rows<1 || tap_row_offset<0 || tap_row_offset>d.max_rows ||
        rows>d.max_rows-tap_row_offset || pos+rows>1048576)
        throw std::invalid_argument("Q35 target probe invalid committed span");
    check_cuda(cudaMemcpyAsync(d.position,&pos,sizeof(int),cudaMemcpyHostToDevice,d.stream),"upload context position");
    d.drafter->append_context(d.tap+size_t(tap_row_offset)*F,rows,d.position);
    d.sync();
    d.next_pos+=rows;
}
std::vector<bf16> TargetProbe::read_taps(int rows) const {
    auto& d=*impl_;
    d.select_device();
    if (rows<1 || rows>d.max_rows)
        throw std::invalid_argument("Q35 target probe invalid capture rows");
    std::vector<bf16> result(size_t(rows)*F);
    check_cuda(cudaMemcpy(result.data(),d.tap,result.size()*sizeof(bf16),cudaMemcpyDeviceToHost),"read capture");
    return result;
}
std::vector<int> TargetProbe::propose(int anchor,int pos,int count,const CandidateHead& candidate_head) {
    auto& d=*impl_;
    d.select_device();
    d.require_pos(pos);
    if (anchor<0 || anchor>=V || count<0 || count>M || pos+count+1>1048576)
        throw std::invalid_argument("Q35 target probe invalid draft request");
    if (!count) return {};
    if (d.reuse_head != bool(candidate_head))
        throw std::invalid_argument("Q35 target probe head mode/callback mismatch");
    // Reference embeddings: actual target's anchor and mask rows, no PLE
    // or hyper-connection expansion in the drafter itself.
    std::vector<bf16> host(B*H);
    for (int i=0;i<B;++i) {
        const int id=i==0 ? anchor : kDflMask;
        std::copy_n(d.embedding+size_t(id)*H,H,host.data()+size_t(i)*H);
    }
    check_cuda(cudaMemcpyAsync(d.block,host.data(),host.size()*sizeof(bf16),cudaMemcpyHostToDevice,d.stream),"upload block embeddings");
    check_cuda(cudaMemcpyAsync(d.position,&pos,sizeof(int),cudaMemcpyHostToDevice,d.stream),"upload block position");
    check_cuda(cudaMemcpyAsync(d.seed,&anchor,sizeof(int),cudaMemcpyHostToDevice,d.stream),"upload anchor");
    d.drafter->forward_block(d.block,d.position,d.hidden);
    // Keep the host pair buffer alive until the asynchronous H2D copy
    // and selector have completed.
    std::vector<float> candidates;
    if (d.reuse_head) {
        std::vector<bf16> host_hidden(M*H);
        check_cuda(cudaMemcpyAsync(host_hidden.data(),d.hidden,host_hidden.size()*sizeof(bf16),
                                  cudaMemcpyDeviceToHost,d.stream),"read draft hidden");
        d.sync();
        candidates = candidate_head(host_hidden.data(),M);
        if (candidates.size()!=size_t(M)*kDflTopK*2)
            throw std::runtime_error("Q35 target probe invalid merged candidate count");
        for (int row=0; row<M; ++row) {
            for (int j=0;j<kDflTopK;++j) {
                const size_t i=(size_t(row)*kDflTopK+j)*2;
                const int id=std::bit_cast<std::int32_t>(candidates[i+1]);
                if (!std::isfinite(candidates[i]) || id<0 || id>=V)
                    throw std::runtime_error("Q35 target probe invalid merged candidate");
                for (int k=0;k<j;++k)
                    if (std::bit_cast<std::int32_t>(candidates[(size_t(row)*kDflTopK+k)*2+1])==id)
                        throw std::runtime_error("Q35 target probe duplicate merged candidate");
            }
        }
        d.select_device();
        check_cuda(cudaMemcpyAsync(d.merged,candidates.data(),candidates.size()*sizeof(float),
                                  cudaMemcpyHostToDevice,d.stream),"upload merged candidates");
        d.drafter->select_from_candidates(d.hidden,d.merged,d.seed,d.tokens);
    } else {
        gemv_w16(d.head,d.hidden,H,d.logits,V,M,d.stream);
        constexpr size_t total=size_t(M)*V;
        round_logits<<<(total+255)/256,256,0,d.stream>>>(d.logits,total);
        d.drafter->select_from_logits(d.hidden,d.logits,d.seed,d.tokens);
    }
    int out[B]{};
    check_cuda(cudaMemcpyAsync(out,d.tokens,sizeof(out),cudaMemcpyDeviceToHost,d.stream),"read draft tokens");
    d.sync();
    if (out[0]!=anchor) throw std::runtime_error("Q35 target probe anchor mismatch");
    for (int i=1;i<=count;++i)
        if (out[i]<0 || out[i]>=V) throw std::runtime_error("Q35 target probe invalid proposal");
    return std::vector<int>(out+1,out+1+count);
}
} // namespace q35_dflash
