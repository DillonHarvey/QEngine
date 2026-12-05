#include "flash/dflash_q35_verify.h"
#include <cstdio>
#include <cstdlib>
#include <initializer_list>
#include <vector>

using q35_dflash::greedy_commit;
constexpr int eos = 248044, eos2 = 248046;
static int tests = 0;
static void check(bool condition, const char* what) {
    if (!condition) { std::fprintf(stderr, "FAIL: %s\n", what); std::exit(1); }
}
static void verify(std::vector<int> inputs, std::vector<int> predictions,
                   int budget, std::vector<int> emitted, int accepted, bool stop = false) {
    auto r = greedy_commit(inputs, predictions, budget, eos, eos2);
    check(r.emitted == emitted, "emitted sequence");
    check(r.accepted_drafts == accepted, "accepted proposals");
    check(r.committed_rows == int(emitted.size()), "committed input rows");
    check(r.stopped == stop, "stop flag");
    ++tests;
}
int main() {
    verify({10}, {11}, 1, {11}, 0);
    verify({10,20,30}, {21,99,99}, 3, {21}, 0);
    verify({10,20,30}, {20,31,99}, 3, {20,31}, 1);
    verify({10,20,30}, {20,30,40}, 3, {20,30,40}, 2);
    verify({10,20,30}, {20,30,40}, 1, {20}, 1);
    verify({10,20,30}, {20,30,40}, 2, {20,30}, 2);
    verify({10,20,30}, {eos,30,40}, 3, {eos}, 0, true);
    verify({10,eos,30}, {eos,30,40}, 3, {eos}, 1, true);
    verify({10,20,30}, {20,30,eos2}, 3, {20,30,eos2}, 2, true);
    // Exhaust every mismatch position, output budget and proposal depth.
    for (int m=1; m<=8; ++m) for (int miss=0; miss<m; ++miss)
        for (int budget=1; budget<=8; ++budget) {
            std::vector<int> in, pred, expected;
            for (int i=0;i<m;++i) { in.push_back(100+i); pred.push_back(101+i); }
            pred[miss]=900;
            const int count = (budget < miss+1) ? budget : miss+1;
            for (int i=0;i<count;++i) expected.push_back(i==miss?900:101+i);
            const int acc = count < miss+1 ? count : miss;
            verify(in,pred,budget,expected,acc);
        }
    for (int mode=0;mode<5;++mode) {
        bool rejected=false;
        try {
            if (mode==0) greedy_commit({}, {}, 1, eos,eos2);
            if (mode==1) greedy_commit({1,2}, {3}, 1, eos,eos2);
            if (mode==2) greedy_commit({1}, {2}, 0, eos,eos2);
            if (mode==3) greedy_commit({eos}, {2}, 1, eos,eos2);
            if (mode==4) greedy_commit(std::vector<int>(9,1), std::vector<int>(9,2), 9,eos,eos2);
        } catch (const std::invalid_argument&) { rejected=true; }
        check(rejected,"invalid input rejected"); ++tests;
    }
    std::printf("Q35 greedy verify: %d cases passed\n", tests);
}
