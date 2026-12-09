#pragma once

#include <algorithm>

namespace flash {
struct ConstrainedStep {
    int verify;
    int next;
    int end;
};

// The target verifies "verify" drafts plus a replacement/bonus token. Its next
// proposal can use a different depth (DFlash block vs MTP chain). Reserve both
// in the slot and trim speculation at the context edge before giving up a row.
constexpr ConstrainedStep constrained_step(int position, int context, int remaining,
                                           int planned, int proposal_depth, int mask_rows) {
    const int room = std::max(0, context - position - 2);
    const int limit = remaining >= 0 ? std::max(0, remaining - 1) : proposal_depth;
    const int verify = std::max(0, std::min({planned, proposal_depth, limit, mask_rows - 1, room}));
    const int next = std::max(0, std::min({proposal_depth, limit, room - verify}));
    return {verify, next, position + verify + next + 2};
}
}
