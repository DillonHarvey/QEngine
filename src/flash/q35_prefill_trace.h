#pragma once
// CPU/CUDA shared trace format. Hashes are diagnostic fingerprints, not a
// proof of equality. Each sample includes its word index so permutations
// and signed-zero/NaN bit changes can be distinguished.
#include <cstddef>

namespace q35_pftrace {
constexpr int kLayers = 40;
constexpr int kMaxRows = 64;
constexpr int kBlocks = 32;
constexpr int kThreads = 256;
constexpr int kMaxRecords = 128;
using Word = unsigned long long;
static_assert(sizeof(Word) == 8);
struct Digest { Word sum = 0, xors = 0; };
#ifdef __CUDACC__
#define Q35_TRACE_HD __host__ __device__
#else
#define Q35_TRACE_HD
#endif
Q35_TRACE_HD constexpr Word mix(Word v) {
    v = (v ^ (v >> 30)) * 0xbf58476d1ce4e5b9ull;
    v = (v ^ (v >> 27)) * 0x94d049bb133111ebull;
    return v ^ (v >> 31);
}
Q35_TRACE_HD constexpr Digest word(unsigned value, std::size_t index) {
    const Word h = mix((Word(index) << 32) | Word(value));
    return {h, h};
}
Q35_TRACE_HD constexpr Digest combine(Digest a, Digest b) {
    return {a.sum + b.sum, a.xors ^ b.xors};
}
#undef Q35_TRACE_HD

enum class Site {
    positions, tokens, ple_rows, embedding, ple_output,
    recurrent_state, conv_history, ple_history, index_tail, step_counter,
    attention_input, attention_injection, attention_local, attention_reduced,
    attention_residual, moe_input, moe_injection, route_ids, route_weights,
    shared_route_weight, moe_local, moe_reduced, moe_residual,
    final_residual, head_input, local_head_pair, gathered_head_pairs, output_token,
    count
};
inline constexpr const char* name(Site s) {
    constexpr const char* names[] = {
        "positions", "tokens", "ple_rows", "embedding", "ple_output",
        "recurrent_state", "conv_history", "ple_history", "index_tail", "step_counter",
        "attention_input", "attention_injection", "attention_local", "attention_reduced",
        "attention_residual", "moe_input", "moe_injection", "route_ids", "route_weights",
        "shared_route_weight", "moe_local", "moe_reduced", "moe_residual",
        "final_residual", "head_input", "local_head_pair", "gathered_head_pairs", "output_token"
    };
    static_assert(sizeof(names)/sizeof(names[0]) == std::size_t(Site::count));
    const auto i = std::size_t(s);
    return i < std::size_t(Site::count) ? names[i] : "invalid";
}
struct Record { int layer; Site site; std::size_t words; };
// At most 80 layer residuals, one PLE output, 4 initial records,
// 5 final records and <= 14 additional records for one detailed layer.
static_assert(kMaxRecords >= 2*kLayers + 1 + 4 + 5 + 14);
constexpr bool matches(int pos, int rows, int only_rows) {
    return pos == 0 && rows > 0 && rows <= kMaxRows &&
           (only_rows == 0 || rows == only_rows);
}
constexpr bool valid_layer(int layer) { return layer >= -1 && layer < kLayers; }
}  // namespace q35_pftrace
