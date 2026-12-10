// CPU-only tests of live KV tier boundaries and host planning.
#include "flash/kv_hybrid.h"
#include "host_budget.h"
#include <cassert>
#include <cstdio>
#include <vector>

int main() {
    using namespace qe_kvhybrid;
    const size_t boundary = 12;
    auto a = split(2, 4, boundary);
    assert(a.gpu_offset == 2 && a.gpu_rows == 4 && a.ram_rows == 0);
    auto b = split(10, 5, boundary);
    assert(b.gpu_offset == 10 && b.gpu_rows == 2 && b.ram_offset == 0 && b.ram_rows == 3);
    auto c = split(16, 5, boundary);
    assert(c.gpu_rows == 0 && c.ram_offset == 4 && c.ram_rows == 5);
    auto d = split(0, 7, 0);
    assert(d.gpu_rows == 0 && d.ram_offset == 0 && d.ram_rows == 7);
    assert(periods(9999, 1000, 20) == 9);
    assert(periods(9999, 1000, 3) == 3);
    assert(periods(-1, 1000, 20) == 0);
    assert(periods(1, 0, 20) == 0);
    // Active-first promotion only targets a lower region intersecting VRAM.
    assert(promote_to(20, 4, 12));
    assert(promote_to(8, 0, 12));
    assert(!promote_to(20, 13, 12)); // RAM -> RAM gives no VRAM benefit
    assert(!promote_to(4, 4, 12));
    assert(!promote_to(4, -1, 12));
    // Never discard a RAM owner for a queued, stale, missing or busy SSD file.
    assert(disk_committed(7, 7, true, false));
    assert(!disk_committed(7, 6, true, false));
    assert(!disk_committed(7, 7, false, false));
    assert(!disk_committed(7, 7, true, true));
    assert(!disk_committed(0, 0, true, false));
    // Simulate the ordered nonoverlapping chunks of the actual slot mover.
    auto move = [&](size_t src, size_t dst, size_t n) {
        std::vector<int> gpu(boundary), ram(20), expected(32);
        for (size_t i = 0; i < expected.size(); ++i) {
            expected[i] = int(i + 1);
            if (i < boundary) gpu[i] = expected[i];
            else ram[i-boundary] = expected[i];
        }
        const auto original = expected;
        for (size_t i = 0; i < n; ++i) expected[dst+i] = original[src+i];
        const size_t shift = src > dst ? src-dst : dst-src;
        std::vector<size_t> chunks;
        for (size_t p = 0; p < n; p += shift) chunks.push_back(p);
        if (dst > src) std::reverse(chunks.begin(), chunks.end());
        for (auto p : chunks) {
            size_t a = src+p, b = dst+p, left = std::min(shift, n-p);
            while (left) {
                const size_t k = std::min(next_span(a,left,boundary), next_span(b,left,boundary));
                assert(k > 0);
                for (size_t j=0; j<k; ++j) {
                    const int v = a+j < boundary ? gpu[a+j] : ram[a+j-boundary];
                    if (b+j < boundary) gpu[b+j] = v;
                    else ram[b+j-boundary] = v;
                }
                a += k; b += k; left -= k;
            }
        }
        for (size_t i=0;i<expected.size();++i)
            assert(expected[i] == (i<boundary ? gpu[i] : ram[i-boundary]));
    };
    move(0, 6, 18);
    move(8, 2, 19);
    move(2, 13, 8);
    move(14, 1, 8);
    // Hybrid reserves 64 GB for live overflow and keeps a smaller staging archive
    // when physical RAM and the GPU's host-mapping budget permit it.
    qe_hostbudget::In in;
    in.qfn = true;
    in.cards = 2;
    in.total = 128e9;
    in.avail = 115e9;
    in.fixed = 2e9;
    in.experts = 2e9;
    in.ngram = 20.8e9;
    in.arch_def = 8e9;
    in.pref_def = 1e9;
    in.kv_tok = 11440;
    in.kv_want = 64e9;
    in.kv_aux_reserve = 4e9;
    auto full = qe_hostbudget::plan(in);
    assert(full.kv == 64e9);
    assert(full.archive + full.prefix >= 4e9);
    in.pin_cap = 50e9;
    auto capped = qe_hostbudget::plan(in);
    assert(capped.kv < full.kv);
    assert(capped.kv >= 0);
    assert(capped.pinned + in.fixed + capped.archive + capped.prefix <= in.pin_cap + 1e6);
    assert(capped.archive + capped.prefix >= 3.8e9);
    std::puts("kv_hybrid_unit: ok");
    return 0;
}
