#include "flash/dflash_q35_window.h"
#include <cstdio>
#include <cstdlib>
#include <initializer_list>
using namespace q35_dflash;
static int cases=0;
static void check(bool ok) {if(!ok){std::fputs("window test failed\n",stderr);std::exit(1);} }
template<class F> static void rejects(F fn) {bool bad=false;try{fn();}catch(const std::invalid_argument&){bad=true;}check(bad);++cases;}
int main(){
    for(int n:{1,2047,2048,2049,4096,1048576}) {
        int tail=prompt_tail_begin(n,2048), limit=cache_lookup_rows(n,2048);
        check(limit==(tail?tail+1:0)); ++cases;
    }
    for(int prompt:{1,2,17,2047,2048,2049,2065,4095,4096,8192,32769,1048576})
        for(int chunk:{1,7,17,64,512,2048,4096,65536,1048576}) {
            constexpr int win=2048;
            int first=prompt_tail_begin(prompt,win), next=first,total=0;
            for(int pos=0;pos<prompt;pos+=std::min(chunk,prompt-pos)) {
                const int n=std::min(chunk,prompt-pos);
                auto span=prompt_tail_slice(pos,n,prompt,win);
                check(span.rows>=0&&span.offset>=0&&span.offset+span.rows<=n);
                if(!span.rows) {check(pos+n<=first);continue;}
                check(pos+span.offset==next);
                check(pos+span.offset>=first);
                next+=span.rows;total+=span.rows;
            }
            check(next==prompt&&total==std::min(prompt,win));++cases;
        }
    auto split=prompt_tail_slice(0,17,2050,2048);
    check(split.offset==2&&split.rows==15);++cases;
    auto empty=prompt_tail_slice(0,17,4096,2048);
    check(empty.offset==0&&empty.rows==0);++cases;
    rejects([]{prompt_tail_begin(0,2048);});
    rejects([]{prompt_tail_begin(1048577,2048);});
    rejects([]{prompt_tail_begin(1,0);});
    rejects([]{prompt_tail_begin(1,1048577);});
    rejects([]{prompt_tail_slice(-1,1,3,2048);});
    rejects([]{prompt_tail_slice(0,0,3,2048);});
    rejects([]{prompt_tail_slice(2,2,3,2048);});
    rejects([]{prompt_tail_slice(4,1,3,2048);});
    std::printf("Q35 prompt tail: %d cases passed\n",cases);
}
