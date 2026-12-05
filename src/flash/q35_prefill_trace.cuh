#pragma once
#include "q35_prefill_trace.h"
#include <cuda_runtime.h>

namespace q35_pftrace {
// Stream-ordered, read-only fingerprint. For a deferred HC residual, hash
// the logical result of R += inj*y without writing R or clearing y. No
// host/device fence or atomics, and each block owns its output cell.
// Launch with kBlocks blocks of kThreads threads; every output is written.
template<int Width, int Streams>
__global__ void hash_words(const unsigned* data, std::size_t n,
                           const float* y, const float* inj, Digest* out) {
    constexpr int stride = Width * Streams;
    Digest d{};
    for (std::size_t i = blockIdx.x * std::size_t(blockDim.x) + threadIdx.x;
         i < n; i += std::size_t(gridDim.x) * blockDim.x) {
        unsigned v = data[i];
        if (y) {
            const std::size_t row = i / stride;
            const int channel = int(i % stride);
            v = __float_as_uint(__fmaf_rn(inj[row*Streams + channel/Width],
                                         y[row*Width + channel%Width], __uint_as_float(v)));
        }
        d = combine(d, word(v,i));
    }
    for (int off=16; off>0; off>>=1) {
        d.sum += __shfl_xor_sync(0xffffffffu,d.sum,off);
        d.xors ^= __shfl_xor_sync(0xffffffffu,d.xors,off);
    }
    __shared__ Word sum[kThreads/32], xors[kThreads/32];
    if ((threadIdx.x & 31) == 0) {
        sum[threadIdx.x/32] = d.sum;
        xors[threadIdx.x/32] = d.xors;
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        Digest total{};
        for (int w=0; w<kThreads/32; ++w) total=combine(total,{sum[w],xors[w]});
        out[blockIdx.x]=total;
    }
}
}  // namespace q35_pftrace
