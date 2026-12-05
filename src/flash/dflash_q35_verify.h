#pragma once
// Host-side acceptance for the experimental greedy Q35 DFlash2 probe.
// This is independent of CUDA and never modifies target or draft state.
#include <cstddef>
#include <stdexcept>
#include <vector>

namespace q35_dflash {
struct GreedyCommit {
    int accepted_drafts = 0;
    int committed_rows = 0;
    std::vector<int> emitted;
    bool stopped = false;
};

// inputs = [already emitted anchor, up to seven proposed tokens].
// predictions[i] is the target's next token after inputs[i]. The first
// mismatch ends verification; that prediction is the correction (or the
// bonus token if all proposals match). Only committed_rows input features
// may enter the draft KV ring or the target's deferred recurrent state.
// The anchor is not emitted again. The caller excludes an anchor that is
// already EOS and requests no more than its remaining output budget.
inline GreedyCommit greedy_commit(const std::vector<int>& inputs,
                                   const std::vector<int>& predictions,
                                   int remaining, int eos, int eos2) {
    if (inputs.empty() || inputs.size() > 8 || predictions.size() != inputs.size() ||
        remaining < 1 || inputs[0] == eos || inputs[0] == eos2)
        throw std::invalid_argument("invalid greedy verification block");
    GreedyCommit result;
    for (std::size_t i = 0; i < inputs.size(); ++i) {
        const int next = predictions[i];
        const bool matches = i + 1 < inputs.size() && next == inputs[i + 1];
        result.emitted.push_back(next);
        ++result.committed_rows;
        if (matches) ++result.accepted_drafts;
        result.stopped = next == eos || next == eos2;
        // A matching last emitted token remains pending, as does a bonus
        // or correction. Its own features have not yet been committed.
        if (result.stopped || int(result.emitted.size()) == remaining || !matches) break;
    }
    return result;
}
} // namespace q35_dflash
