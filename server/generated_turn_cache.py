"""Exact, context-bound replay of generated Qwen assistant turns.

Generated IDs are not interchangeable with ordinary tokenization of the
same visible text. Preserve the original IDs only if the preceding token
history, full rendered text, and real control-token boundaries all match.
This cache never restores omitted/changed history or injects a hidden turn.
"""
import array
import collections
import hashlib

from shared_token_cache import pack_ids

START = "<|im_start|>assistant\n"
END = "<|im_end|>\n"
DOMAIN = b"qengine-generated-turn-v1\0"


def _key(prefix_digest, events):
    """Length-framed exact text/control events: no whitespace normalization."""
    h = hashlib.sha256(DOMAIN + prefix_digest)
    for control, value in events:
        if control:
            h.update(b"\x01" + value.to_bytes(4, "little"))
        elif value:
            # Incomplete UTF-8 can decode to U+FFFD for different bytes.
            # Reject ambiguous text, including literal replacement characters.
            if "\ufffd" in value:
                return None
            data = value.encode("utf-8")
            h.update(b"\x00" + len(data).to_bytes(8, "little"))
            h.update(data)
    return h.hexdigest()


def text_key(prefix_digest, segment, marks):
    if not segment.startswith(START) or not segment.endswith(END):
        return None
    events = ((True, marks.atom_id[piece]) if i % 2 else
              (False, marks.restore(piece))
              for i, piece in enumerate(marks.atoms_rx.split(segment)))
    try:
        return _key(prefix_digest, events)
    except (UnicodeError, ValueError, KeyError, OverflowError):
        return None


def ids_key(prefix_digest, ids, tok, atoms):
    def events():
        run = []
        for token in ids:
            if token in atoms:
                if run:
                    yield False, tok.decode(run, skip_special_tokens=False)
                    run.clear()
                yield True, token
            else:
                run.append(token)
        if run:
            yield False, tok.decode(run, skip_special_tokens=False)
    try:
        return _key(prefix_digest, events())
    except (UnicodeError, ValueError, OverflowError, TypeError, KeyError, RuntimeError):
        return None


class GeneratedTurnReplay:
    """Use one existing, bounded SQLite index; keep a small exact RAM LRU.

    The Generator's seg_lock serializes begin/get/advance/remember. Native KV
    state is still chosen independently by the engine's exact prefix matcher.
    """
    def __init__(self, store, tok, marks, im_start, im_end_nl, eos,
                 max_tokens=8_000_000, max_entries=8192):
        self.store, self.tok, self.marks = store, tok, marks
        self.atoms = set(marks.atom_id.values())
        self.im_start = im_start
        self.end = list(im_end_nl)
        self.forbidden = set(eos) | {im_start, marks.atom_id.get("<|im_end|>")}
        self.max_tokens = max(0, max_tokens)
        self.max_entries = max(0, max_entries)
        self.ram = collections.OrderedDict()
        self.ram_tokens = 0
        self.version = None

    def _sync_version(self):
        # SQLite changes from another connection invalidate RAM replay entries
        # (including conflicts marked by another writer).
        version = self.store.data_version()
        if version is None or version != self.version:
            self.ram.clear()
            self.ram_tokens = 0
            self.version = version

    def begin(self):
        self._sync_version()
        return hashlib.sha256()

    @staticmethod
    def advance(prefix, ids):
        prefix.update(pack_ids(ids))

    def _forget(self, key):
        old = self.ram.pop(key, None)
        if old is not None:
            self.ram_tokens -= len(old)

    def _retain(self, key, ids):
        self._forget(key)
        if not ids or len(ids) > self.max_tokens or not self.max_entries:
            return
        self.ram[key] = array.array("I", ids)
        self.ram_tokens += len(ids)
        while self.ram_tokens > self.max_tokens or len(self.ram) > self.max_entries:
            _, victim = self.ram.popitem(last=False)
            self.ram_tokens -= len(victim)

    def get(self, prefix, segment):
        before = prefix.digest()
        key = text_key(before, segment, self.marks)
        if key is None:
            return None
        hit = self.ram.get(key)
        if hit is not None:
            self.ram.move_to_end(key)
            self.store.note_generated_ram_hit(len(hit), key)
            return list(hit)
        ids = self.store.get_generated(key)
        # Validate the payload against the lookup, not just its disk checksum.
        # A swapped/corrupt row or mismatched marker cannot be replayed.
        if not ids:
            self.store.note_generated_disk_lookup()
            return None
        if ids_key(before, ids, self.tok, self.atoms) != key:
            self.store.note_generated_disk_lookup(invalid=True)
            return None
        self.store.note_generated_disk_lookup(tokens=len(ids), key=key)
        self._retain(key, ids)
        return ids

    def remember(self, prompt, out):
        # Qwen generation prompt's final assistant header must be present.
        # Job.check_done already excludes images, aborted replies and untrimmed
        # stops. Never preserve a fabricated turn boundary in generated output.
        if not out or self.im_start is None or not self.end or self.im_start not in prompt[-16:]:
            return False
        if any(t in self.forbidden for t in out):
            return False
        start = len(prompt) - prompt[-16:][::-1].index(self.im_start) - 1
        head = list(prompt[start:])
        try:
            if not self.tok.decode(head, skip_special_tokens=False).startswith(START):
                return False
            before = hashlib.sha256(pack_ids(prompt[:start])).digest()
        except (ValueError, OverflowError, TypeError, KeyError, RuntimeError):
            return False
        ids = head + list(out) + self.end
        key = ids_key(before, ids, self.tok, self.atoms)
        if key is None:
            return False
        self._sync_version()
        # A same-context/same-text but different original tokenization is
        # ambiguous. The store records a tombstone, not last-writer-wins.
        saved = self.store.put_generated(key, ids)
        self._forget(key)
        if saved:
            self._retain(key, ids)
        return saved
