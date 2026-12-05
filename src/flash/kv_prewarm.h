#pragma once
// Choose only complete committed common-prefix checkpoints. No GPU state is
// created here, and no assumption is made about the DFlash draft window.
#include "kv_disk.h"
#include <limits>

namespace kvwarm {
struct Choice { int pos = 0; uint64_t bytes = 0; int kind = 0; };
inline bool add_rounded(uint64_t& total, uint64_t n, uint64_t limit) {
    if (n > UINT64_MAX-4095) return false;
    const uint64_t rounded = (n+4095)/4096*4096;
    if (total > limit || rounded > limit-total) return false;
    total += rounded;
    return true;
}
inline Choice choose(const kvd::Meta& m, int minimum, uint64_t limit) {
    Choice best;
    if (!m.steer.empty() || m.ng <= 0 || m.toks.empty() || !limit) return best;
    for (const auto& ck : m.blobs) {
        if (ck.kind != kvd::CK_STATE || ck.pend || (ck.st_kind != 1 && ck.st_kind != 10) ||
            ck.a < std::max(1,minimum) || ck.a > m.kv_n || (size_t)ck.a >= m.toks.size()) continue;
        uint64_t bytes = 0;
        bool ok = true;
        int covered = 0;
        // Exactly the same blobs as dk_begin's partial-restore selection.
        // Check the row union has no gaps (later overlapping segments are OK).
        std::vector<std::pair<int,int>> ranges;
        for (const auto& b : m.blobs) {
            if (b.kind == kvd::KV_SEG && b.a < ck.a) {
                if (b.a < 0 || b.b <= b.a) { ok = false; break; }
                ranges.emplace_back(b.a,std::min(b.b,ck.a));
            } else if (b.kind == kvd::CK_STATE && b.a == ck.a) {
                if (b.pend) { ok = false; break; }
            } else continue;
            if ((int)b.size.size() != m.ng) { ok = false; break; }
            for (uint64_t n : b.size) if (!add_rounded(bytes,n,limit)) { ok = false; break; }
            if (!ok) break;
        }
        if (!ok || !bytes) continue;
        std::sort(ranges.begin(),ranges.end());
        for (const auto& [lo,hi] : ranges) {
            if (lo > covered) break;
            covered = std::max(covered,hi);
        }
        if (covered < ck.a) continue;
        // Prefer the longest eligible shared checkpoint, then cheaper bytes.
        if (ck.a > best.pos || (ck.a == best.pos && bytes < best.bytes)) best = {ck.a,bytes,ck.st_kind};
    }
    return best;
}
} // namespace kvwarm
