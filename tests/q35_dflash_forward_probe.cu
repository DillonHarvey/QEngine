// Run against the downloaded RadixArk BF16 checkpoint after metadata preflight.
// Not an end-to-end inference test: embeddings/features/logits are synthetic.
#include "flash/dflash_q35_model.h"
#include <cmath>
#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

namespace df = q35_dflash;
template<class T> struct Managed {
    T* p = nullptr;
    explicit Managed(size_t count) {
        CUDA_CHECK(cudaMallocManaged(reinterpret_cast<void**>(&p), count*sizeof(T)));
    }
    ~Managed() { if (p) (void)cudaFree(p); }
};
int main(int argc,char** argv) {
    if (argc!=2 && argc!=3) {
        std::fprintf(stderr,"usage: q35_dflash_forward_probe /path/to/model.safetensors [bf16|int8]\n");
        return 2;
    }
    try {
        CUDA_CHECK(cudaSetDevice(0));
        SafeTensors weights;
        weights.open(argv[1]);
        const auto precision=df::parse_precision(argc==3?argv[2]:"bf16");
        df::Drafter d(weights,0,nullptr,precision);
        if (d.weight_bytes()!=df::expected_weight_bytes(precision))
            throw std::runtime_error("unexpected drafter weight allocation");
        constexpr int H=df::kDflHid,B=df::kDflBlock,M=df::kDflDrafts;
        constexpr int N=19,V=df::kDflVocab;
        Managed<bf16> features(N*df::kDflTaps*H), embeddings(B*H), out(M*H);
        Managed<float> logits(size_t(M)*V);
        Managed<int> context_pos(1), block_pos(1), token(1), tokens(B);
        *context_pos.p=2040; *block_pos.p=*context_pos.p+N; *token.p=42;
        for (int i=0; i<N*df::kDflTaps*H; ++i)
            features.p[i]=__float2bfloat16(float((i*31)%97-48)*0.01f);
        for (int i=0; i<B*H; ++i)
            embeddings.p[i]=__float2bfloat16(float((i*7)%31-15)*0.02f);
        for (int r=0; r<M; ++r)
            for (int v=0; v<V; ++v) logits.p[size_t(r)*V+v]=-float((v+r*13)%101);
        d.append_context(features.p,N,context_pos.p);
        d.forward_block(embeddings.p,block_pos.p,out.p);
        d.select_from_logits(out.p,logits.p,token.p,tokens.p);
        CUDA_CHECK(cudaDeviceSynchronize());
        float energy=0;
        std::vector<bf16> first(out.p,out.p+M*H);
        std::vector<int> first_tokens(tokens.p,tokens.p+B);
        for (int i=0; i<M*H; ++i) {
            const float v=__bfloat162float(out.p[i]);
            if (!std::isfinite(v)) throw std::runtime_error("nonfinite forward output");
            energy+=v*v;
        }
        if (!(energy>0) || !std::isfinite(energy)) throw std::runtime_error("degenerate forward output");
        if (tokens.p[0]!=42) throw std::runtime_error("anchor changed");
        for (int j=1; j<B; ++j)
            if (tokens.p[j]<0 || tokens.p[j]>=V) throw std::runtime_error("invalid draft ID");
        // Reset and replay the same committed context. Check no uncommitted
        // draft KV or stale scratch changes the next block.
        d.reset();
        d.append_context(features.p,N,context_pos.p);
        d.forward_block(embeddings.p,block_pos.p,out.p);
        d.select_from_logits(out.p,logits.p,token.p,tokens.p);
        CUDA_CHECK(cudaDeviceSynchronize());
        if (std::memcmp(out.p,first.data(),first.size()*sizeof(bf16))!=0 ||
            std::memcmp(tokens.p,first_tokens.data(),first_tokens.size()*sizeof(int))!=0)
            throw std::runtime_error("reset/replay mismatch");
        std::printf("Q35 standalone %s forward smoke passed; weights=%zu allocated=%zu energy=%f\n",
                    df::precision_name(precision),d.weight_bytes(),d.allocated_bytes(),energy);
        std::printf("proposals:");
        for (int j=0;j<B;++j) std::printf(" %d",tokens.p[j]);
        std::puts("");
    } catch (const std::exception& e) {
        std::fprintf(stderr,"%s\n",e.what());
        return 1;
    }
    return 0;
}
