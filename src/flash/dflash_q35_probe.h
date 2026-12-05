#pragma once
#include "dflash_q35_model.h"
#include "../safetensors.h"
#include <memory>
#include <functional>
#include <string>
#include <vector>

namespace q35_dflash {

// Diagnostic adapter: rank 0 owns a standalone BF16 or mixed INT8 drafter. Either keep
// an exact full BF16 diagnostic head, or borrow the target workers' existing
// quantized head shards. Load before the workers' memory planning. The target supplies
// captured mixed attention features through the caller-owned tap buffer.
// No server / multi-conversation integration, graphs or sampling here.
class TargetProbe {
public:
    TargetProbe(int device, const SafeTensors& target, const std::string& draft_file,
                int max_rows, bool reuse_target_head = false,
                Precision precision = Precision::bf16);
    ~TargetProbe();
    TargetProbe(const TargetProbe&) = delete;
    TargetProbe& operator=(const TargetProbe&) = delete;
    bf16* taps() const;
    size_t allocated_bytes() const;
    // Reset empty draft context; first_pos may omit a prompt prefix that
    // is outside the draft attention window. Target position IDs stay absolute.
    void reset(int first_pos = 0);
    void append(int pos, int committed_rows, int tap_row_offset = 0);
    std::vector<bf16> read_taps(int rows) const;
    // Optional host callback: score all seven BF16 draft hidden rows using
    // the target's existing head shards; return merged global top-16 pairs.
    // Input remains valid only during the call.
    using CandidateHead = std::function<std::vector<float>(const bf16*, int)>;
    // Returns up to seven proposed tokens, never the pending anchor.
    std::vector<int> propose(int anchor, int pos, int count,
                             const CandidateHead& candidate_head = {});
private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace q35_dflash
