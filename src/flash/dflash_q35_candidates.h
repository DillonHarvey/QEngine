#pragma once
// CPU oracle/diagnostic bridge for the Q35 draft head. CUDA heads return
// pairs (score, local vocabulary row encoded as int32 bits in a float).
#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <vector>

namespace q35_dflash {
inline void validate_candidate_partition(const std::vector<std::vector<int>>& maps, int vocab) {
    if (vocab <= 0 || maps.empty() || maps.size() > 2)
        throw std::invalid_argument("invalid draft head partition");
    std::vector<unsigned char> seen(vocab, 0);
    for (const auto& map : maps) {
        if (map.empty()) throw std::invalid_argument("empty draft head rank");
        for (int id : map) {
            if (id < 0 || id >= vocab || seen[id]++)
                throw std::invalid_argument("invalid or duplicate draft head token mapping");
        }
    }
    if (std::find(seen.begin(), seen.end(), 0) != seen.end())
        throw std::invalid_argument("incomplete draft head vocabulary");
}

// Precondition: maps have been validated once at startup. Every row is
// merged independently. Ordering is deterministic even when the target
// stores its vocabulary in a permuted order. Never dereference a sentinel
// row ID or pass one to the drafter's selector codebooks.
inline std::vector<float> merge_rank_candidates(
        const std::vector<std::vector<float>>& ranks,
        const std::vector<std::vector<int>>& maps,
        int rows, int local_k, int global_k, int vocab) {
    if (ranks.empty() || ranks.size() != maps.size() || ranks.size() > 2 ||
        rows < 1 || rows > 7 || local_k < 1 || local_k > 64 ||
        global_k < 1 || global_k > local_k || vocab < global_k)
        throw std::invalid_argument("invalid draft candidate dimensions");
    for (const auto& rank : ranks)
        if (rank.size() != std::size_t(rows)*local_k*2)
            throw std::invalid_argument("invalid draft candidate buffer size");
    struct Candidate { float score; int id; };
    std::vector<float> out(std::size_t(rows)*global_k*2);
    std::vector<Candidate> candidates;
    candidates.reserve(ranks.size()*local_k);
    for (int row=0; row<rows; ++row) {
        candidates.clear();
        for (std::size_t r=0; r<ranks.size(); ++r) {
            for (int j=0;j<local_k;++j) {
                const std::size_t p=(std::size_t(row)*local_k+j)*2;
                const float score=ranks[r][p];
                const int local=std::bit_cast<std::int32_t>(ranks[r][p+1]);
                // QEngine pads exhausted top-k rows with -FLT_MAX or -inf.
                if (score == -std::numeric_limits<float>::infinity() ||
                    score == -std::numeric_limits<float>::max()) continue;
                if (!std::isfinite(score) || local<0 || std::size_t(local)>=maps[r].size())
                    throw std::runtime_error("invalid draft head candidate");
                const int id=maps[r][local];
                if (id<0 || id>=vocab) throw std::runtime_error("invalid mapped draft token");
                if (std::any_of(candidates.begin(),candidates.end(),[&](const Candidate& c){return c.id==id;}))
                    throw std::runtime_error("duplicate draft candidate");
                candidates.push_back({score,id});
            }
        }
        if (candidates.size()<std::size_t(global_k))
            throw std::runtime_error("insufficient valid draft candidates");
        std::partial_sort(candidates.begin(),candidates.begin()+global_k,candidates.end(),
            [](const Candidate& a,const Candidate& b){
                return a.score>b.score || (a.score==b.score && a.id<b.id);
            });
        for (int j=0;j<global_k;++j) {
            const auto& c=candidates[j];
            const std::size_t p=(std::size_t(row)*global_k+j)*2;
            out[p]=c.score;
            out[p+1]=std::bit_cast<float>(std::int32_t(c.id));
        }
    }
    return out;
}
} // namespace q35_dflash
