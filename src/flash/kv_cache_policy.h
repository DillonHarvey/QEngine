#pragma once
// Heuristics for the persistent disk tier only: no scheduling or KV math.
#include <algorithm>
#include <cmath>
#include <cstdint>

namespace kvpolicy {
constexpr uint64_t hour_ns = 3600000000000ULL;
constexpr double max_heat = 32.0;
inline double age_hours(uint64_t now, uint64_t at) {
    return now > at ? double(now-at)/double(hour_ns) : 0.;
}
inline double decay(double heat, uint64_t at, uint64_t now) {
    if (!std::isfinite(heat)) return 0.;
    return std::clamp(heat,0.,max_heat)*std::exp2(-std::min(64.,age_hours(now,at)));
}
inline double value(bool compatible, int tokens, uint64_t reclaim_bytes,
                    uint64_t used, double heat, uint64_t heat_at, uint64_t now) {
    if (!compatible) return 0.;  // another fingerprint is useless to this engine
    const double work = 1. + std::log2(1. + std::max(0,tokens)/512.);
    const double cost = std::sqrt(1. + double(reclaim_bytes)/(1<<20));
    return work*(1.+decay(heat,heat_at,now))/((1.+age_hours(now,used))*cost);
}
} // namespace kvpolicy
