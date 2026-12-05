#pragma once
// Keep only the drafter's required prompt tail; the target still consumes
// the entire prompt. Independent of CUDA and usable with arbitrary chunking.
#include <algorithm>
#include <stdexcept>

namespace q35_dflash {
constexpr int kMaxTargetPositions=1048576;
inline int prompt_tail_begin(int prompt_rows,int window) {
    if (prompt_rows<1 || prompt_rows>kMaxTargetPositions || window<1 || window>kMaxTargetPositions)
        throw std::invalid_argument("invalid draft prompt/window length");
    return std::max(0,prompt_rows-window);
}
// best()/dk_plan() select a checkpoint strictly before their supplied
// length. Zero means no target prefix can be restored without missing taps.
inline int cache_lookup_rows(int prompt_rows,int window) {
    const int tail=prompt_tail_begin(prompt_rows,window);
    return tail ? tail+1 : 0;
}
struct PromptTailSlice {
    int offset=0; // local row in the captured target chunk
    int rows=0;
};
inline PromptTailSlice prompt_tail_slice(int pos,int rows,int prompt_rows,int window) {
    const int first=prompt_tail_begin(prompt_rows,window);
    if (pos<0 || rows<1 || pos>prompt_rows || rows>prompt_rows-pos)
        throw std::invalid_argument("invalid target prompt chunk");
    const int start=std::max(first,pos);
    const int end=pos+rows;
    if (start>=end) return {};
    return {start-pos,end-start};
}
} // namespace q35_dflash
