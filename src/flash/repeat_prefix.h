#pragma once
// An exact retry cannot resume at n: it needs logits from processing the last input token.
// These decisions are independent of session/agent identity; callers compare actual tokens,
// validate model/layout/steering and verify the state and KV rows before restoring.
namespace repeat_cache {
inline bool checkpoint(int n, int reused, int legacy_cut, bool exact_replay) {
    const int remaining = n - 1 - reused;
    return remaining > 0 && (exact_replay || remaining >= legacy_cut);
}
inline bool prefer_disk(int candidate, int resident, int n, int minimum_gain, bool exact_replay) {
    return candidate > resident &&
           (candidate - resident >= minimum_gain || (exact_replay && candidate == n - 1));
}
}  // namespace repeat_cache
