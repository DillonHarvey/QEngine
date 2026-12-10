// CPU regression of the production archive policy (no GPU/model needed).
#include <cassert>
#include <cstdio>
#include <memory>
#include <numeric>
#include <vector>
#include "flash/kv_evict.h"

struct Seg { int t0, t1; };
struct State { int pos; bool pend; };
struct Conv {
    std::vector<int> toks;
    std::vector<std::shared_ptr<Seg>> segs;
    std::vector<std::shared_ptr<State>> ck;
    std::shared_ptr<State> end;
    int kv_n = 0;
};
static auto state(int pos, bool pend = false) {
    return std::make_shared<State>(State{pos, pend});
}
static Conv sample() {
    Conv c;
    c.toks.resize(45);
    std::iota(c.toks.begin(), c.toks.end(), 1);
    c.kv_n = 45;
    c.segs = {std::make_shared<Seg>(Seg{0, 35}), std::make_shared<Seg>(Seg{35, 45})};
    c.ck = {state(10), state(28), state(29), state(35), state(40)};
    c.end = state(45, true);
    return c;
}

int main() {
    // Original 29-token failure: 16 generated tokens must be unreachable, exact retry keeps n-1.
    {
        Conv c = sample();
        Conv independent = c;  // shared immutable blobs/checkpoints remain usable for other owners
        auto hist = c.toks;
        assert(kve::committed_prefix_pos(c, 29) == 29);
        assert(kve::retain_committed_prefix(c, hist, 29) == 29);
        assert(c.toks.size() == 29 && c.kv_n == 29 && c.segs.size() == 1);
        assert(c.end && !c.end->pend && c.end->pos == 29);
        assert(kve::end_usable(c, 29));
        assert(c.ck.size() == 3 && c.ck[1]->pos == 28);
        assert(kve::ck_usable(c, *c.ck[1], 29, false));
        assert(!kve::ck_usable(c, *independent.ck[3], 29, false));
        assert(independent.toks.size() == 45 && independent.kv_n == 45 && independent.ck.size() == 5);
    }
    // Failed RAM allocation / paused slot: a checkpoint with no archived rows cannot be published.
    {
        Conv c = sample();
        auto hist = c.toks;
        c.kv_n = 28;
        assert(kve::retain_committed_prefix(c, hist, 29) == 28);
        assert(c.end->pos == 28 && c.toks.size() == 28 && c.kv_n == 28);
    }
    // Partial prefill cancellation: cap by actual history, not requested length.
    {
        Conv c = sample();
        std::vector<int> hist(c.toks.begin(), c.toks.begin() + 15);
        assert(kve::retain_committed_prefix(c, hist, 29) == 10);
        assert(c.end->pos == 10 && c.toks.size() == 10 && c.kv_n == 10);
    }
    // A parked archive aliases its token vector. Pending speculative states cannot certify the cut.
    {
        Conv c = sample();
        c.ck = {state(10), state(29, true), state(40)};
        assert(kve::retain_committed_prefix(c, c.toks, 29) == 10);
        assert(c.end->pos == 10 && c.toks.size() == 10 && c.kv_n == 10 && c.ck.size() == 1);
    }
    // No committed checkpoint or no covering KV: never invent a recurrent state.
    {
        Conv c = sample();
        c.ck = {state(29, true)};
        assert(kve::retain_committed_prefix(c, c.toks, 29) == 0);
        assert(c.toks.empty() && c.kv_n == 0 && c.segs.empty() && !c.end && c.ck.empty());
    }
    {
        Conv c = sample();
        c.kv_n = 0;
        assert(kve::retain_committed_prefix(c, c.toks, 29) == 0);
    }
    // Already committed archive end without a duplicate checkpoint.
    {
        Conv c = sample();
        c.ck.clear();
        c.end = state(29);
        assert(kve::retain_committed_prefix(c, c.toks, 29) == 29);
        assert(kve::end_usable(c, 29));
    }
    std::puts("PASS: rejected-reply committed input retention (7 cases)");
}
