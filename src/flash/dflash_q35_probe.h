#pragma once
#include "dflash_q35_model.h"
#include "../safetensors.h"
#include <memory>
#include <string>
#include <vector>

namespace q35_dflash {

// Diagnostic adapter only: rank 0 owns a standalone BF16 drafter and a
// full BF16 copy of the target's output head. Load before target workers
// so their memory planner sees these allocations. The target supplies
// captured mixed attention features through the caller-owned tap buffer.
// No server / multi-conversation integration, graphs or sampling here.
class TargetProbe {
public:
    TargetProbe(int device, const SafeTensors& target, const std::string& draft_file,
                int max_rows);
    ~TargetProbe();
    TargetProbe(const TargetProbe&) = delete;
    TargetProbe& operator=(const TargetProbe&) = delete;
    bf16* taps() const;
    size_t allocated_bytes() const;
    void reset();
    void append(int pos, int committed_rows);
    std::vector<bf16> read_taps(int rows) const;
    // Returns up to seven proposed tokens, never the pending anchor.
    std::vector<int> propose(int anchor, int pos, int count);
private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace q35_dflash
