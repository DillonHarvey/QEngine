#pragma once
// Latency estimates for already-validated cache candidates. Nothing here can
// authorize a prefix, modify KV, or bypass the engine's exact-match checks.
#include "kv_disk.h"
#include <cmath>
#include <limits>

namespace kvadaptive {
constexpr double mib = 1048576.;
constexpr double infinity = std::numeric_limits<double>::infinity();
enum class Tier { Fresh, Live, Device, Host, Disk };

struct Rate {
    double per_ms = 0.;
    unsigned samples = 0;
    bool ready() const { return samples >= 2 && std::isfinite(per_ms) && per_ms > 0.; }
    void observe(double units, double ms) {
        if (!std::isfinite(units) || !std::isfinite(ms) || units <= 0. || ms < .1) return;
        double rate = units/ms;
        if (!std::isfinite(rate) || rate <= 0.) return;
        // Clip single outliers; learn gradually from successful operations.
        if (samples) rate = std::clamp(rate, per_ms*.5, per_ms*2.);
        per_ms = samples ? .75*per_ms + .25*rate : rate;
        if (samples < 1000000) ++samples;
    }
};

struct Candidate {
    Tier tier = Tier::Fresh;
    int rows = 0;
    uint64_t host_bytes = 0, disk_bytes = 0;
    bool measurable = true;
};

struct Model {
    Rate prefill, host, disk;
    bool memory_ready() const { return prefill.ready() && host.ready(); }
    bool disk_ready() const { return memory_ready() && disk.ready(); }
    void observe_prefill(int rows, double ms) { if (rows >= 128) prefill.observe(rows,ms); }
    void observe_host(uint64_t bytes, double ms) { if (bytes >= (1u<<20)) host.observe(bytes/mib,ms); }
    void observe_disk(uint64_t bytes, double ms) { if (bytes >= (1u<<20)) disk.observe(bytes/mib,ms); }

    double restore_ms(const Candidate& c) const {
        if (!c.measurable || c.rows < 0) return infinity;
        if (c.tier == Tier::Fresh || c.tier == Tier::Live) return 0.;
        if (!host.ready()) return infinity;
        // Discount prefill savings and inflate copy costs to favor safe reuse
        // when the estimates are close. Rates are aggregate across TP ranks.
        double ms = 5. + 1.15*(c.host_bytes/mib)/host.per_ms;
        if (c.tier == Tier::Disk) {
            if (!disk.ready()) return infinity;
            ms += 10. + 1.15*(c.disk_bytes/mib)/disk.per_ms;
        }
        return ms;
    }
    double saved_ms(const Candidate& c) const {
        if (!prefill.ready() || c.rows < 0) return -infinity;
        return .85*c.rows/prefill.per_ms - restore_ms(c);
    }
    bool prefer(const Candidate& candidate, const Candidate& incumbent) const {
        const double a = saved_ms(candidate), b = saved_ms(incumbent);
        if (!std::isfinite(a) || !std::isfinite(b)) return false;
        const double margin = std::max(25., .15*std::max(restore_ms(candidate),restore_ms(incumbent)));
        return a-b > margin;
    }
    // Maximum extra read wait before recomputing the difference is cheaper.
    // Existing configured disk timeout remains a separate upper bound.
    double wait_budget_ms(Candidate from_disk, const Candidate& incumbent) const {
        if (from_disk.tier != Tier::Disk || !disk_ready()) return infinity;
        from_disk.tier = Tier::Host;
        from_disk.disk_bytes = 0;
        const double a = saved_ms(from_disk), b = saved_ms(incumbent);
        if (!std::isfinite(a) || !std::isfinite(b)) return infinity;
        return std::max(0., a-b-25.);
    }
};

inline bool add(uint64_t& total, uint64_t n) {
    if (n > UINT64_MAX-total) return false;
    total += n;
    return true;
}
inline bool round_add(uint64_t& total, uint64_t n) {
    if (n > UINT64_MAX-4095) return false;
    return add(total,(n+4095)/4096*4096);
}
struct DiskCost { bool valid = false; uint64_t read = 0, copy = 0, allocation = 0; };
// Must mirror dk_begin: whole loads every blob; partial loads all segments
// starting below L and all checkpoints at L. Host copy estimates charge the
// entire overlapping segments, even if xfer_part would copy fewer rows.
inline DiskCost disk_cost(const kvd::Meta& m, int L, bool whole) {
    DiskCost out;
    if (L <= 0 || L > m.kv_n || m.ng <= 0 || (size_t)L > m.toks.size() ||
        (whole && (size_t)L != m.toks.size())) return out;
    bool state = false;
    std::vector<std::pair<int,int>> ranges;
    for (const auto& b : m.blobs) {
        const bool rows = b.kind == kvd::KV_SEG && b.a < L;
        const bool end = whole && b.kind == kvd::END_STATE && b.a == L;
        const bool ck = !whole && b.kind == kvd::CK_STATE && b.a == L;
        if (!(whole || rows || ck)) continue;
        if ((int)b.size.size() != m.ng) return {};
        if (rows) {
            if (b.a < 0 || b.b <= b.a) return {};
            ranges.emplace_back(b.a,std::min(b.b,L));
        }
        state |= end || ck;
        for (uint64_t n : b.size) {
            if (!add(out.read,n) || !round_add(out.allocation,n) ||
                ((rows || end || ck) && !add(out.copy,n))) return {};
        }
    }
    int covered = 0;
    std::sort(ranges.begin(),ranges.end());
    for (const auto& [a,b] : ranges) {
        if (a > covered) break;
        covered = std::max(covered,b);
    }
    out.valid = state && covered >= L && out.read && out.copy;
    return out;
}
} // namespace kvadaptive
