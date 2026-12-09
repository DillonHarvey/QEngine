"""Exact, connection-local rendered-token prefix acceleration.

This is a CPU tokenization optimization, never a conversation source or a
claim of GPU KV reuse. The authoritative chat template is rendered first.
A snapshot ends immediately before an atomic message boundary; its text,
tokenizer identity, and segment-cache generation must all still match.
"""
from array import array
from collections import OrderedDict
from dataclasses import dataclass
import sys


@dataclass(frozen=True)
class Prefix:
    text: str
    tokens: array
    hint: int
    user_seen: bool
    assistant_seen: bool
    leading_users: tuple
    identity: tuple

    @property
    def size(self):
        return (sys.getsizeof(self.text) + sys.getsizeof(self.tokens)
                + sys.getsizeof(self.leading_users) + len(self.leading_users) * 32 + 256)


class RenderedPrefixCache:
    def __init__(self, budget=32 << 20):
        self.budget = max(0, budget)
        self.entries = OrderedDict()
        self.bytes = 0

    def get(self, lane, text, marker, identity):
        entry = self.entries.get(lane)
        if (entry is not None and entry.identity == identity
                and text.startswith(entry.text)
                and text.startswith(marker, len(entry.text))):
            self.entries.move_to_end(lane)
            return entry
        return None

    def put(self, lane, text, tokens, count, hint, user_seen, assistant_seen,
            leading_users, identity):
        old = self.entries.pop(lane, None)
        if old is not None:
            self.bytes -= old.size
        # Do not allocate another huge token vector merely to reject it.
        if len(text) < 4096 or count < 256 or sys.getsizeof(text) + 4 * count > self.budget:
            return
        snapshot = Prefix(text, array("i", tokens[:count]), hint, user_seen,
                          assistant_seen, tuple(leading_users), identity)
        if snapshot.size > self.budget:
            return
        self.entries[lane] = snapshot
        self.bytes += snapshot.size
        while self.bytes > self.budget:
            _, victim = self.entries.popitem(last=False)
            self.bytes -= victim.size

    def discard(self, lane):
        old = self.entries.pop(lane, None)
        if old is not None:
            self.bytes -= old.size

    def clear(self):
        self.entries.clear()
        self.bytes = 0
