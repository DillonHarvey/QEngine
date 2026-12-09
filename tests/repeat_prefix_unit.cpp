#include "flash/repeat_prefix.h"
#include <cassert>
#include <iostream>
int main() {
    using namespace repeat_cache;
    assert(checkpoint(60, 0, 4096, true));
    assert(checkpoint(20000, 19995, 4096, true));
    assert(!checkpoint(60, 59, 4096, true));
    assert(!checkpoint(1, 0, 4096, true));
    assert(!checkpoint(60, 0, 4096, false));
    assert(checkpoint(8192, 0, 4096, false));
    assert(prefer_disk(59, 0, 60, 512, true));
    assert(prefer_disk(999, 980, 1000, 512, true));
    assert(!prefer_disk(59, 59, 60, 512, true));
    assert(!prefer_disk(59, 0, 60, 512, false));
    assert(!prefer_disk(40, 0, 60, 512, true));
    assert(prefer_disk(2048, 512, 4096, 512, false));
    std::cout << "repeat-prefix policy PASS\n";
}
