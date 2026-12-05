#pragma once
#include "dflash_q35_kernels.cuh"
#include "dflash_q35_precision.h"
#include "../safetensors.h"
#include <cstddef>
#include <memory>

namespace q35_dflash {

// Standalone Q35 drafter (BF16 or mixed INT8/BF16). Deliberately not connected to the
// serving scheduler until reference and GPU tests pass. One context ring,
// one CUDA device and caller-owned stream; not thread-safe. Stream and
// device context must outlive this object. Inputs/outputs below are device
// pointers; enqueue in the same stream, synchronize before host inspection.
class Drafter {
public:
    Drafter(const SafeTensors& weights, int device, cudaStream_t stream,
            Precision precision = Precision::bf16);
    ~Drafter();
    Drafter(const Drafter&) = delete;
    Drafter& operator=(const Drafter&) = delete;

    size_t weight_bytes() const;
    size_t allocated_bytes() const;

    // Clear the ring, or discard rows at/above an absolute position.
    void reset();
    void invalidate(int from);

    // Append ONLY committed target features [count][5][2048]. pos points
    // to the first absolute (0-based) target position. Rows older than
    // the window can be skipped when ingesting a long prompt.
    void append_context(const bf16* features, int count, const int* pos);

    // Input: target embeddings for [anchor, mask, ..., mask], [8][2048].
    // Output: final normalized draft features for rows 1..7, [7][2048].
    // The block's transient K/V do not modify the committed context ring.
    void forward_block(const bf16* embeddings, const int* pos, bf16* hidden);

    // Greedy selector only, initially. logits are full-vocabulary target-head
    // logits of the seven draft features [7][248320], not verifier logits.
    // out_tokens[0..7] receives anchor plus the seven proposed token IDs.
    void select_from_logits(const bf16* hidden, const float* logits,
                            const int* anchor, int* out_tokens);

    // Same greedy selector, but consume the already merged top-16 pairs
    // [7][16][2] (score, global token ID encoded as int32 bits in a float).
    // Caller validates IDs, distinctness, finite scores and buffer size.
    // These are device pointers on the drafter's stream.
    void select_from_candidates(const bf16* hidden, const float* pairs,
                                const int* anchor, int* out_tokens);

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace q35_dflash
