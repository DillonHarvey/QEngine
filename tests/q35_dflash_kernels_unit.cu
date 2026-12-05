// CUDA smoke test for the isolated Q35 DFlash2 primitives. No model weights required.
#include "flash/dflash_q35_kernels.cuh"
#include "flash/q35_prefill_trace.cuh"
#include <bit>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <vector>

namespace df = q35_dflash;
static_assert(df::kDflHid == 2048 && df::kDflNq == 16 && df::kDflNkv == 2);
static_assert(df::kDflCausal && df::kDflMask == 248077);
static_assert(df::kDflNq / df::kDflNkv == 8);
template<class T> T* alloc(size_t n) {
    T* p = nullptr;
    CUDA_CHECK(cudaMallocManaged(reinterpret_cast<void**>(&p), n * sizeof(T)));
    return p;
}
static bf16 b(float x) { return __float2bfloat16(x); }
static void near(float got, float want, const char* which, int row, int head) {
    if (!std::isfinite(got) || std::fabs(got - want) > 0.51f) {
        std::fprintf(stderr, "%s: row=%d head=%d got=%f expected=%f\n", which, row, head, got, want);
        std::exit(1);
    }
}
static void test_prefill_fingerprint() {
    namespace tr=q35_pftrace;
    constexpr int W=128, S=4, rows=35, n=rows*W*S;
    auto* r=alloc<float>(n);
    auto* y=alloc<float>(rows*W);
    auto* inj=alloc<float>(rows*S);
    auto* out=alloc<tr::Digest>(2*tr::kBlocks);
    std::vector<float> r0(n),y0(rows*W),i0(rows*S);
    for(int i=0;i<n;++i) r[i]=r0[i]=float(i%101-50)/16;
    for(int i=0;i<rows*W;++i) y[i]=y0[i]=float(i%41-20)/16;
    for(int i=0;i<rows*S;++i) inj[i]=i0[i]=float(i%9-4)/8;
    // Write every result block, even when the digest range is smaller
    // than the grid. No host access to managed data until synchronization.
    tr::hash_words<W,S><<<tr::kBlocks,tr::kThreads>>>(reinterpret_cast<const unsigned*>(r),n,nullptr,nullptr,out);
    tr::hash_words<W,S><<<tr::kBlocks,tr::kThreads>>>(reinterpret_cast<const unsigned*>(r),n,y,inj,out+tr::kBlocks);
    CUDA_CHECK(cudaDeviceSynchronize());
    for(int k=0;k<2;++k) {
        tr::Digest got{},want{};
        for(int b=0;b<tr::kBlocks;++b) got=tr::combine(got,out[k*tr::kBlocks+b]);
        for(int i=0;i<n;++i) {
            int row=i/(W*S),channel=i%(W*S);
            float v=k?std::fma(i0[row*S+channel/W],y0[row*W+channel%W],r0[i]):r0[i];
            want=tr::combine(want,tr::word(std::bit_cast<unsigned>(v),i));
        }
        if(got.sum!=want.sum || got.xors!=want.xors) {
            std::fprintf(stderr,"prefill fingerprint mismatch mode=%d\n",k); std::exit(4);
        }
    }
    for(int i=0;i<n;++i) if(std::bit_cast<unsigned>(r[i])!=std::bit_cast<unsigned>(r0[i])) std::exit(5);
    for(int i=0;i<rows*W;++i) if(y[i]!=y0[i]) std::exit(6);
    for(int i=0;i<rows*S;++i) if(inj[i]!=i0[i]) std::exit(7);
    for(void* p:{static_cast<void*>(r),static_cast<void*>(y),static_cast<void*>(inj),static_cast<void*>(out)})
        CUDA_CHECK(cudaFree(p));
    std::puts("Q35 read-only prefill fingerprint test passed");
}
int main() {
    test_prefill_fingerprint();
    constexpr int B = df::kDflBlock, H = df::kDflHid, D = df::kDflHd;
    constexpr int Q = df::kDflNq, K = df::kDflNkv, R = df::kDflRing;
    int* pos = alloc<int>(1);
    *pos = 4096;
    const int anchor = *pos;
    auto* ring = alloc<df::DflRing>(1);
    *ring = {};
    ring->tag = alloc<int>(R);
    ring->k[0] = alloc<bf16>(R*K*D);
    ring->v[0] = alloc<bf16>(R*K*D);
    for (int i=0; i<R; ++i) ring->tag[i] = -1;
    // A row exactly 2048 behind must be invisible, one 2047 behind must
    // contribute to the anchor only, and the immediately preceding row must contribute.
    const int past[] = {anchor - 2048, anchor - 2047, anchor - 1};
    const float base[] = {100, 6, 2};
    for (int i=0; i<3; ++i) {
        int r = past[i] % R;
        ring->tag[r] = past[i];
        for (int h=0; h<K; ++h)
            for (int d=0; d<D; ++d) {
                ring->k[0][(r*K+h)*D+d] = b(0);
                ring->v[0][(r*K+h)*D+d] = b(base[i]+20*h);
            }
    }
    bf16* q = alloc<bf16>(B*Q*D);
    bf16* kb = alloc<bf16>(B*K*D);
    bf16* vb = alloc<bf16>(B*K*D);
    bf16* out = alloc<bf16>(B*Q*D);
    float* work = alloc<float>(df::dfl_attn_work_floats());
    for (int i=0; i<B*Q*D; ++i) q[i] = b(0);
    for (int j=0; j<B; ++j) for (int h=0; h<K; ++h)
        for (int d=0; d<D; ++d) {
            kb[(j*K+h)*D+d] = b(0);
            vb[(j*K+h)*D+d] = b(10+2*j+20*h);
        }
    df::dfl_attn(q, kb, vb, ring, 0, pos, work, out, nullptr);
    CUDA_CHECK(cudaDeviceSynchronize());
    // All dot products are zero, so the expected output is the mean of
    // exactly the causal/window-visible values for every query head.
    for (int t=0; t<B; ++t) for (int h=0; h<Q; ++h) {
        const int kv = h/(Q/K);
        float sum = 0;
        int count = 0;
        for (int i=0; i<3; ++i)
            if (anchor+t-past[i] < df::kDflWin) {sum += base[i]+20*kv; ++count;}
        for (int j=0; j<=t; ++j) {sum += 10+2*j+20*kv; ++count;}
        for (int d=0; d<D; ++d)
            near(__bfloat162float(out[(t*Q+h)*D+d]), sum/count, "causal GQA", t, h);
    }
    // BF16 tap copies must preserve exact row/tap offsets and untouched neighbors.
    bf16* feat = alloc<bf16>(2*H);
    bf16* taps = alloc<bf16>(4*df::kDflTaps*H);
    for (int i=0; i<2*H; ++i) feat[i]=b(float(i%61));
    for (int i=0; i<4*df::kDflTaps*H; ++i) taps[i]=b(-1);
    int* tokens=alloc<int>(B);
    int* seed=alloc<int>(1); *seed=42;
    // Host access to managed memory must finish before the GPU starts work.
    df::dfl_tap_bf16(feat, 2, 3, taps, 1, nullptr);
    df::dfl_set_block_tokens(tokens, seed, nullptr);
    CUDA_CHECK(cudaDeviceSynchronize());
    for (int r=0; r<4; ++r) for (int j=0; j<df::kDflTaps; ++j)
        for (int d=0; d<H; ++d) {
            float expected=(r>=1 && r<=2 && j==3) ? __bfloat162float(feat[(r-1)*H+d]) : -1.f;
            near(__bfloat162float(taps[(r*df::kDflTaps+j)*H+d]), expected, "BF16 tap", r, j);
        }
    for (int i=0; i<B; ++i)
        if (tokens[i] != (i==0 ? 42 : df::kDflMask)) return 2;
    // Invalidate only rows at and above the cut, including a wrapped ring.
    df::dfl_ring_inval(ring, nullptr, anchor-1, nullptr);
    CUDA_CHECK(cudaDeviceSynchronize());
    if (ring->tag[(anchor-1)%R] != -1 || ring->tag[(anchor-2047)%R] != anchor-2047) return 3;
    void* ptrs[] = {ring->tag,ring->k[0],ring->v[0],ring,pos,q,kb,vb,out,work,feat,taps,tokens,seed};
    for (void* p : ptrs) CUDA_CHECK(cudaFree(p));
    std::puts("Q35 DFlash2 primitive smoke test passed");
    return 0;
}
