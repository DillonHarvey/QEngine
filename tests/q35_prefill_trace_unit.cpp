#include "flash/q35_prefill_trace.h"
#include <array>
#include <cassert>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <string_view>
#include <set>
#include <vector>
using namespace q35_pftrace;
static bool eq(Digest a, Digest b) { return a.sum == b.sum && a.xors == b.xors; }
static Digest hash(const std::vector<unsigned>& a, int workers = 1) {
    Digest d{};
    for (int w = 0; w < workers; ++w) {
        Digest p{};
        for (std::size_t i = w; i < a.size(); i += workers) p = combine(p, word(a[i], i));
        d = combine(d,p);
    }
    return d;
}
int main() {
    int cases = 0;
    auto check = [&](bool b) { ++cases; if (!b) { std::fprintf(stderr,"failed trace check %d\n",cases); std::abort(); } };
    std::vector<unsigned> v(4097);
    for (std::size_t i = 0; i < v.size(); ++i) v[i] = unsigned(i * 2654435761u + 17u);
    auto ref = hash(v);
    for (int n : {1,2,3,7,32,64,255,256}) check(eq(ref, hash(v,n)));
    for (std::size_t i : {0u,1u,31u,256u,4096u}) {
        auto changed = v; changed[i] ^= 1u; check(!eq(ref,hash(changed)));
        changed = v; std::swap(changed[0],changed[i]);
        check(i == 0 ? eq(ref,hash(changed)) : !eq(ref,hash(changed)));
    }
    check(!eq(hash({0u}), hash({0x80000000u})));
    check(!eq(hash({0x7fc00000u}), hash({0x7fc00001u})));
    check(eq(combine({}, ref),ref));
    check(combine({std::numeric_limits<Word>::max(),7},{1,3}).sum == 0);
    check(combine({0,7},{0,3}).xors == 4);
    std::set<std::string_view> names;
    for (int i=0;i<int(Site::count);++i) {
        auto s=std::string_view(name(Site(i)));
        check(s != "invalid" && names.insert(s).second);
    }
    check(std::string_view(name(Site::count)) == "invalid");
    for (int pos : {0,1,100}) for (int rows : {0,1,42,64,65,512}) for (int filter : {0,42})
        check(matches(pos,rows,filter) == (pos==0 && rows>=1 && rows<=64 && (filter==0 || rows==filter)));
    for (int li : {-2,-1,0,39,40,100}) check(valid_layer(li) == (li>=-1 && li<40));
    check(kMaxRecords>=100 && kBlocks*kThreads==8192);
    std::printf("q35 prefill trace: %d CPU checks passed\n",cases);
}
