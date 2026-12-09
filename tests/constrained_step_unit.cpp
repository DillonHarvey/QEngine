#include "flash/constrained_step.h"

#include <cassert>

int main() {
    using flash::constrained_step;
    // DFlash can propose a longer block than the configured two-token MTP chain.
    const auto block = constrained_step(20, 100, -1, 5, 5, 8);
    assert(block.verify == 5 && block.next == 5 && block.end == 32);
    const auto last = constrained_step(98, 100, 1, 5, 5, 8);
    assert(last.verify == 0 && last.next == 0 && last.end == 100);
    for (int pos = 0; pos <= 98; pos++) {
        for (int remaining : {-1, 0, 1, 2, 7, 16}) {
            for (int depth : {0, 2, 5, 12}) {
                const auto s = constrained_step(pos, 100, remaining, depth, depth, 8);
                assert(s.verify >= 0 && s.verify < 8 && s.verify <= depth);
                assert(s.next >= 0 && s.next <= depth);
                assert(s.end == pos + s.verify + s.next + 2 && s.end <= 100);
                if (remaining > 0) assert(s.verify + 1 <= remaining);
            }
        }
    }
}
