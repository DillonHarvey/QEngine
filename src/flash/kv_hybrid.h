#pragma once
// Logical live KV address space: an exclusive VRAM prefix and an exclusive RAM suffix.
// No shadow copy of the VRAM rows is required. Helpers are CPU-testable independently of CUDA.
#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cmath>
#include <limits>

namespace qe_kvhybrid {

struct Span {
    size_t gpu_offset, gpu_rows, ram_offset, ram_rows;
};

inline Span split(size_t start, size_t count, size_t resident_rows) {
    const size_t gpu_rows = start < resident_rows ? std::min(count, resident_rows - start) : 0;
    return {std::min(start, resident_rows), gpu_rows,
            start < resident_rows ? 0 : start - resident_rows, count - gpu_rows};
}

inline size_t next_span(size_t start, size_t count, size_t resident_rows) {
    return start < resident_rows ? std::min(count, resident_rows - start) : count;
}

// Whole periods only: boundaries stay aligned to every rank's indexer block.
inline int periods(double bytes, double per_period, int limit) {
    if (!std::isfinite(bytes) || !std::isfinite(per_period) || bytes <= 0 || per_period <= 0 || limit <= 0)
        return 0;
    return (int)std::min((double)limit, std::floor(bytes / per_period));
}

inline size_t spill_rows(size_t logical_rows, size_t resident_rows) {
    return logical_rows > resident_rows ? logical_rows - resident_rows : 0;
}

// Move only toward the resident tier. A lower all-VRAM placement may also
// coalesce a gap for the next active request; never shuffle RAM-only regions.
inline bool promote_to(int base, int target, int resident) {
    return target >= 0 && target < base && target < resident;
}

// A successful write of the *current* snapshot and a still-indexed, unprotected
// file are required before dropping its in-memory owner.
inline bool disk_committed(uint64_t current, uint64_t saved, bool indexed, bool busy) {
    return current != 0 && current == saved && indexed && !busy;
}

}  // namespace qe_kvhybrid
