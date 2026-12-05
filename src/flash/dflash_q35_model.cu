// Correctness-first Qwen4 DFlash2, with optional INT8 dense projections.
// No server flag enables this until reference parity and target-state
// integration have been validated. Reuses QEngine's W16/W8 packed GEMVs.
#include "dflash_q35_model.h"
#include "../kernels/gemv.cuh"
#include <algorithm>
#include <array>
#include <cmath>
#include <initializer_list>
#include <stdexcept>
#include <string>
#include <vector>

namespace q35_dflash {
namespace {
constexpr int H = kDflHid, I = kDflInter, B = kDflBlock, M = kDflDrafts;
constexpr int Q = kDflNq * kDflHd, K = kDflNkv * kDflHd, QKV = Q + 2 * K;
constexpr int C = 8;  // context projection chunk, bounded independently of prompt length
static_assert(H==2048 && I==6144 && Q==2048 && K==256 && kDflLayers==5 && kDflTaps==5,
              "update the precision payload accounting for changed dimensions");

void cuda_ok(cudaError_t rc, const char* what) {
    if (rc != cudaSuccess)
        throw std::runtime_error(std::string("Q35 DFlash2 ") + what + ": " + cudaGetErrorString(rc));
}

struct DeviceGuard {
    int previous = -1;
    explicit DeviceGuard(int dev) {
        cuda_ok(cudaGetDevice(&previous), "get device");
        if (previous != dev) cuda_ok(cudaSetDevice(dev), "set device");
    }
    ~DeviceGuard() { if (previous >= 0) (void)cudaSetDevice(previous); }
};

struct Temporary {
    void* p = nullptr;
    explicit Temporary(size_t bytes) { cuda_ok(cudaMalloc(&p, bytes), "packing scratch allocation"); }
    ~Temporary() { if (p) (void)cudaFree(p); }
};

const TensorInfo& tensor(const SafeTensors& st, const std::string& name,
                         std::initializer_list<long long> dimensions) {
    const TensorInfo& t = st.get(name);
    const std::vector<long long> shape(dimensions);
    size_t bytes = sizeof(bf16);
    for (long long d : shape) bytes *= size_t(d);
    if (t.dtype != "BF16" || t.shape != shape || t.nbytes != bytes || !t.data)
        throw std::runtime_error("Q35 DFlash2 incompatible BF16 tensor: " + name);
    return t;
}

// Check every tensor we consume before any CUDA memory allocation. The
// Python checkpoint preflight additionally rejects unexpected names and
// validates config.json plus all file offsets.
void schema(const SafeTensors& st) {
    tensor(st, "fc.weight", {H, kDflTaps * H});
    tensor(st, "hidden_norm.weight", {H});
    tensor(st, "norm.weight", {H});
    tensor(st, "candidate_selector.hidden_projection.weight", {kDflRank, H});
    tensor(st, "candidate_selector.predecessor_codebook", {kDflVocab, kDflRank});
    tensor(st, "candidate_selector.successor_codebook", {kDflVocab, kDflRank});
    for (int l = 0; l < kDflLayers; ++l) {
        const std::string p = "layers." + std::to_string(l) + ".";
        tensor(st, p + "input_layernorm.weight", {H});
        tensor(st, p + "post_attention_layernorm.weight", {H});
        tensor(st, p + "self_attn.q_norm.weight", {kDflHd});
        tensor(st, p + "self_attn.k_norm.weight", {kDflHd});
        tensor(st, p + "self_attn.q_proj.weight", {Q,H});
        tensor(st, p + "self_attn.k_proj.weight", {K,H});
        tensor(st, p + "self_attn.v_proj.weight", {K,H});
        tensor(st, p + "self_attn.o_proj.weight", {H,Q});
        tensor(st, p + "mlp.gate_proj.weight", {I,H});
        tensor(st, p + "mlp.up_proj.weight", {I,H});
        tensor(st, p + "mlp.down_proj.weight", {H,I});
        for (const char* side : {"attention_conv", "mlp_conv"}) {
            tensor(st, p + side + ".base_kernel", {2,2,H});
            tensor(st, p + side + ".kernel_projection.weight", {kDflKp,H});
        }
    }
}

__global__ void bf_to_float(const bf16* src, float* dst, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = __bfloat162float(src[i]);
}

__global__ void bf_round_float(float* data, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) data[i] = __bfloat162float(__float2bfloat16(data[i]));
}

__global__ void swiglu_bf16(const float* gate, const float* up, bf16* dst, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        // The reference materializes both BF16 GEMM results before SiLU*up.
        const float g = __bfloat162float(__float2bfloat16(gate[i]));
        const float u = __bfloat162float(__float2bfloat16(up[i]));
        dst[i] = __float2bfloat16(g / (1.0f + expf(-g)) * u);
    }
}

void round_projection(float* data, int n, cudaStream_t s) {
    bf_round_float<<<(n + 255) / 256, 256, 0, s>>>(data, n);
}
} // namespace

struct Drafter::Impl {
    struct Layer {
        Lin q, k, v, o, gate, up, down, akp, mkp;
        const bf16 *in_ln = nullptr, *post_ln = nullptr, *qn = nullptr, *kn = nullptr;
        const bf16 *acb = nullptr, *mcb = nullptr;
    };
    int device;
    cudaStream_t stream;
    Precision precision;
    std::vector<void*> allocations;
    size_t bytes = 0, weights_bytes = 0;
    std::array<Layer, kDflLayers> layers{};
    Lin fc, selector;
    const bf16 *hidden_norm = nullptr, *norm = nullptr, *pred_cb = nullptr, *succ_cb = nullptr;
    float* inv = nullptr;
    DflRing ring_host{};
    DflRing* ring = nullptr;

    float *x = nullptr, *y = nullptr, *dyn = nullptr, *proj = nullptr, *kvp = nullptr;
    float *ov = nullptr, *gate = nullptr, *up = nullptr, *work = nullptr;
    float *chunk = nullptr, *pairs = nullptr, *unary = nullptr, *hp = nullptr;
    bf16 *h = nullptr, *hc = nullptr, *q = nullptr, *kb = nullptr, *vb = nullptr;
    bf16 *att = nullptr, *act = nullptr, *ctx = nullptr, *pc = nullptr, *sc = nullptr;
    int* cand = nullptr;

    Impl(int dev, cudaStream_t s, Precision p) : device(dev), stream(s), precision(p) {}
    ~Impl() {
        int previous = -1;
        (void)cudaGetDevice(&previous);
        if (cudaSetDevice(device) == cudaSuccess) {
            // Caller guarantees stream lifetime. Synchronize the object
            // before destroying weights or any in-flight scratch.
            if (!allocations.empty()) (void)cudaStreamSynchronize(stream);
            for (auto i = allocations.rbegin(); i != allocations.rend(); ++i) (void)cudaFree(*i);
        }
        if (previous >= 0) (void)cudaSetDevice(previous);
    }
    void check_device() const {
        int d = -1;
        cuda_ok(cudaGetDevice(&d), "get device");
        if (d != device) throw std::runtime_error("Q35 DFlash2 wrong current CUDA device");
    }
    template<class T> T* alloc(size_t count) {
        void* p = nullptr;
        const size_t n = count * sizeof(T);
        cuda_ok(cudaMalloc(&p, n), "allocation");
        try { allocations.push_back(p); }
        catch (...) { (void)cudaFree(p); throw; }
        bytes += n;
        return static_cast<T*>(p);
    }

    const bf16* raw(const SafeTensors& st, const std::string& name,
                    std::initializer_list<long long> shape) {
        const TensorInfo& t = tensor(st, name, shape);
        auto* p = alloc<bf16>(t.nbytes / sizeof(bf16));
        cuda_ok(cudaMemcpyAsync(p, t.data, t.nbytes, cudaMemcpyHostToDevice, stream), "weight upload");
        return p;
    }
    Lin matrix(const SafeTensors& st, const std::string& name, int n, int k, bool keep_bf16=false) {
        const TensorInfo& t = tensor(st, name, {n,k});
        Temporary tmp(t.nbytes);
        cuda_ok(cudaMemcpyAsync(tmp.p, t.data, t.nbytes, cudaMemcpyHostToDevice, stream), "matrix upload");
        Lin result{};
        if (precision == Precision::int8 && !keep_bf16) {
            if (n%16 || k%128) throw std::runtime_error("unsupported Q35 W8 matrix shape: "+name);
            auto* packed = alloc<uint4>(w8_qbytes(n,k)/sizeof(uint4));
            auto* scales = alloc<bf16>(w4_sbytes(n,k)/sizeof(bf16));
            quantize_w8(static_cast<const bf16*>(tmp.p),n,k,packed,scales,stream);
            result.q8 = W8{packed,scales,n,k};
            result.is8 = true;
        } else {
            auto* packed = alloc<uint4>(w16_bytes(n,k)/sizeof(uint4));
            repack_w16(static_cast<const bf16*>(tmp.p),n,k,packed,stream);
            result.f = W16{packed,n,k};
        }
        cuda_ok(cudaGetLastError(), "matrix pack/quantize launch");
        cuda_ok(cudaStreamSynchronize(stream), "matrix pack/quantize");
        return result;
    }
    void load(const SafeTensors& st) {
        schema(st);
        DeviceGuard on_device(device);
        fc = matrix(st, "fc.weight", H, kDflTaps*H);
        hidden_norm = raw(st, "hidden_norm.weight", {H});
        norm = raw(st, "norm.weight", {H});
        selector = matrix(st, "candidate_selector.hidden_projection.weight", kDflRank,H,true);
        pred_cb = raw(st, "candidate_selector.predecessor_codebook", {kDflVocab,kDflRank});
        succ_cb = raw(st, "candidate_selector.successor_codebook", {kDflVocab,kDflRank});
        for (int l = 0; l < kDflLayers; ++l) {
            Layer& a = layers[l];
            const std::string p = "layers." + std::to_string(l) + ".";
            a.in_ln = raw(st,p+"input_layernorm.weight",{H});
            a.post_ln = raw(st,p+"post_attention_layernorm.weight",{H});
            a.qn = raw(st,p+"self_attn.q_norm.weight",{kDflHd});
            a.kn = raw(st,p+"self_attn.k_norm.weight",{kDflHd});
            a.q = matrix(st,p+"self_attn.q_proj.weight",Q,H);
            a.k = matrix(st,p+"self_attn.k_proj.weight",K,H);
            a.v = matrix(st,p+"self_attn.v_proj.weight",K,H);
            a.o = matrix(st,p+"self_attn.o_proj.weight",H,Q);
            a.gate = matrix(st,p+"mlp.gate_proj.weight",I,H);
            a.up = matrix(st,p+"mlp.up_proj.weight",I,H);
            a.down = matrix(st,p+"mlp.down_proj.weight",H,I);
            a.acb = raw(st,p+"attention_conv.base_kernel",{2,2,H});
            a.mcb = raw(st,p+"mlp_conv.base_kernel",{2,2,H});
            a.akp = matrix(st,p+"attention_conv.kernel_projection.weight",kDflKp,H,true);
            a.mkp = matrix(st,p+"mlp_conv.kernel_projection.weight",kDflKp,H,true);
        }
        weights_bytes = bytes;
        if (weights_bytes != expected_weight_bytes(precision)) throw std::runtime_error("Q35 DFlash2 loaded weight size mismatch");
        inv = alloc<float>(kDflHd/2);
        std::array<float,kDflHd/2> frequencies{};
        for (int j=0; j<kDflHd/2; ++j)
            frequencies[j] = float(std::pow(kDflRopeTheta, -2.0*j/kDflHd));
        cuda_ok(cudaMemcpyAsync(inv,frequencies.data(),sizeof(frequencies),cudaMemcpyHostToDevice,stream),"RoPE frequencies");

        for (int l=0; l<kDflLayers; ++l) {
            ring_host.k[l] = alloc<bf16>(size_t(kDflRing)*K);
            ring_host.v[l] = alloc<bf16>(size_t(kDflRing)*K);
        }
        ring_host.tag = alloc<int>(kDflRing);
        ring = alloc<DflRing>(1);
        cuda_ok(cudaMemcpyAsync(ring,&ring_host,sizeof(ring_host),cudaMemcpyHostToDevice,stream),"ring descriptor");
        cuda_ok(cudaMemsetAsync(ring_host.tag,0xff,kDflRing*sizeof(int),stream),"ring reset");

        x=alloc<float>(B*H); y=alloc<float>(C*H); dyn=alloc<float>(B*kDflKp);
        proj=alloc<float>(B*QKV); kvp=alloc<float>(C*2*K); ov=alloc<float>(B*H);
        gate=alloc<float>(B*I); up=alloc<float>(B*I);
        work=alloc<float>(dfl_attn_work_floats());
        h=alloc<bf16>(B*H); hc=alloc<bf16>(B*H); ctx=alloc<bf16>(C*H);
        q=alloc<bf16>(B*Q); kb=alloc<bf16>(B*K); vb=alloc<bf16>(B*K);
        att=alloc<bf16>(B*Q); act=alloc<bf16>(B*I);
        chunk=alloc<float>(dfl_topk_chunk_floats(kDflVocab,M));
        pairs=alloc<float>(M*kDflTopK*2);
        unary=alloc<float>(M*kDflTopK); hp=alloc<float>(M*kDflRank);
        cand=alloc<int>(M*kDflTopK);
        pc=alloc<bf16>((1+M*kDflTopK)*kDflRank);
        sc=alloc<bf16>(M*kDflTopK*kDflRank);
        cuda_ok(cudaStreamSynchronize(stream), "load synchronization");
    }

    void append(const bf16* features, int count, const int* pos) {
        // Only the last window is useful at the next anchor. Tags carry
        // absolute positions, so a long prefill never grows the ring.
        for (int r=std::max(0,count-kDflWin); r<count; r+=C) {
            const int m=std::min(C,count-r);
            gemv(fc,features+size_t(r)*kDflTaps*H,kDflTaps*H,y,H,m,stream);
            round_projection(y,m*H,stream);
            dfl_rms(y,H,hidden_norm,m,kDflNormEps,ctx,stream);
            for (int l=0; l<kDflLayers; ++l) {
                const Layer& a=layers[l];
                gemv(a.k,ctx,H,kvp,2*K,m,stream);
                gemv(a.v,ctx,H,kvp+K,2*K,m,stream);
                round_projection(kvp,m*2*K,stream);
                dfl_kv_ctx(kvp,a.kn,inv,pos,r,m,kDflNormEps,ring,l,l==kDflLayers-1,stream);
            }
        }
    }

    void forward(const bf16* embeddings,const int* pos,bf16* out) {
        bf_to_float<<<(B*H+255)/256,256,0,stream>>>(embeddings,x,B*H);
        for (const Layer& a: layers) {
            dfl_rms(x,H,a.in_ln,B,kDflNormEps,h,stream);
            gemv(a.akp,h,H,dyn,kDflKp,B,stream);
            dfl_conv(nullptr,h,dyn,0,a.acb,B,hc,nullptr,stream);
            gemv(a.q,hc,H,proj,QKV,B,stream);
            gemv(a.k,hc,H,proj+Q,QKV,B,stream);
            gemv(a.v,hc,H,proj+Q+K,QKV,B,stream);
            round_projection(proj,B*QKV,stream);
            dfl_qkv_block(proj,a.qn,a.kn,inv,pos,B,kDflNormEps,q,kb,vb,stream);
            dfl_attn(q,kb,vb,ring,int(&a-layers.data()),pos,work,att,stream);
            gemv(a.o,att,Q,ov,H,B,stream);
            dfl_conv(ov,nullptr,dyn,1,a.acb+2*H,B,nullptr,x,stream);
            round_projection(x,B*H,stream);

            dfl_rms(x,H,a.post_ln,B,kDflNormEps,h,stream);
            gemv(a.mkp,h,H,dyn,kDflKp,B,stream);
            dfl_conv(nullptr,h,dyn,0,a.mcb,B,hc,nullptr,stream);
            gemv(a.gate,hc,H,gate,I,B,stream);
            gemv(a.up,hc,H,up,I,B,stream);
            swiglu_bf16<<<(B*I+255)/256,256,0,stream>>>(gate,up,act,B*I);
            gemv(a.down,act,I,ov,H,B,stream);
            dfl_conv(ov,nullptr,dyn,1,a.mcb+2*H,B,nullptr,x,stream);
            round_projection(x,B*H,stream);
        }
        dfl_rms(x+H,H,norm,M,kDflNormEps,out,stream);
    }
};

Drafter::Drafter(const SafeTensors& weights,int device,cudaStream_t stream,Precision precision)
    : impl_(std::make_unique<Impl>(device,stream,precision)) { impl_->load(weights); }
Drafter::~Drafter()=default;
size_t Drafter::weight_bytes() const { return impl_->weights_bytes; }
size_t Drafter::allocated_bytes() const { return impl_->bytes; }
void Drafter::reset() { invalidate(0); }
void Drafter::invalidate(int from) {
    impl_->check_device();
    if (from<0) throw std::invalid_argument("Q35 DFlash2 negative ring cut");
    dfl_ring_inval(impl_->ring,nullptr,from,impl_->stream);
    cuda_ok(cudaGetLastError(),"ring invalidation launch");
}
void Drafter::append_context(const bf16* features,int count,const int* pos) {
    impl_->check_device();
    if (count<0 || count>1048576 || (count>0 && (!features || !pos)))
        throw std::invalid_argument("Q35 DFlash2 invalid committed context span");
    if (count==0) return;
    impl_->append(features,count,pos);
    cuda_ok(cudaGetLastError(),"append context launch");
}
void Drafter::forward_block(const bf16* embeddings,const int* pos,bf16* hidden) {
    impl_->check_device();
    if (!embeddings || !pos || !hidden) throw std::invalid_argument("Q35 DFlash2 null block argument");
    impl_->forward(embeddings,pos,hidden);
    cuda_ok(cudaGetLastError(),"forward block launch");
}
void Drafter::select_from_logits(const bf16* hidden,const float* logits,
                                 const int* anchor,int* out_tokens) {
    impl_->check_device();
    if (!hidden || !logits || !anchor || !out_tokens)
        throw std::invalid_argument("Q35 DFlash2 null selector argument");
    auto& d=*impl_;
    dfl_topk_local(logits,kDflVocab,M,nullptr,0,d.chunk,d.pairs,d.stream);
    select_from_candidates(hidden,d.pairs,anchor,out_tokens);
}
void Drafter::select_from_candidates(const bf16* hidden,const float* pairs,
                                     const int* anchor,int* out_tokens) {
    impl_->check_device();
    if (!hidden || !pairs || !anchor || !out_tokens)
        throw std::invalid_argument("Q35 DFlash2 null candidate argument");
    auto& d=*impl_;
    dfl_set_block_tokens(out_tokens,anchor,d.stream);
    dfl_topk_merge(pairs,1,M,d.unary,d.cand,d.stream);
    gemv(d.selector,hidden,H,d.hp,kDflRank,M,d.stream);
    dfl_cb_fetch(d.pred_cb,d.succ_cb,out_tokens,d.cand,M,d.pc,d.sc,kDflVocab,d.stream);
    dfl_select(d.unary,d.cand,d.hp,d.pc,d.sc,M,out_tokens,kDflVocab,d.stream);
    cuda_ok(cudaGetLastError(),"selector launch");
}
} // namespace q35_dflash
