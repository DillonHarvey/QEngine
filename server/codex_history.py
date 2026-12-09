"""Explicit Responses history; it must never be a global prompt-cache source."""
import hashlib
import json
from dataclasses import dataclass


class HistoryError(ValueError):
    """Invalid or ambiguous previous_response_id."""


def request_items(body):
    items = body.get("input", [])
    if isinstance(items, str):
        return [{"type": "message", "role": "user", "content": items}]
    if not isinstance(items, list) or not all(isinstance(item, dict) for item in items):
        raise ValueError("input must be text or an array of objects")
    return items


def session_scope(body, headers):
    """A continuity guard, not authentication. Other clients may omit a session ID."""
    metadata = body.get("metadata")
    for value in (headers.get("thread-id"), headers.get("session-id"),
                  headers.get("session_id"), headers.get("x-codex-session-id"),
                  metadata.get("session_id") if isinstance(metadata, dict) else None):
        if isinstance(value, str) and value.strip():
            return hashlib.sha256(value.encode("utf-8")).hexdigest()
    return None


def normalized_item(item, semantic=False):
    # Ignore transport fields not used in rendering, never text whitespace.
    item = dict(item)
    kind = item.setdefault("type", "message")
    if kind in ("message", "function_call", "custom_tool_call", "reasoning"):
        item.pop("status", None)
    elif kind in ("function_call_output", "custom_tool_call_output", "mcp_tool_call_output"):
        # Completed/omitted are equivalent. Pending, failed and cancelled
        # results affect continuation state and must not hash as completed.
        if item.get("status") in (None, "completed"):
            item.pop("status", None)
    if semantic:
        item.pop("id", None)
    if kind == "message":
        item.setdefault("role", "user")
        content = item.get("content")
        if isinstance(content, list) and all(
            isinstance(p, dict) and p.get("type") in ("input_text", "output_text", "text")
            and isinstance(p.get("text"), str)
            and not p.get("annotations") and set(p) <= {"type", "text", "annotations"}
            for p in content
        ):
            item["content"] = "".join(p["text"] for p in content)
    return item


def fingerprint(items, seed=None):
    digest = bytes.fromhex(seed) if seed else bytes(32)
    for item in items:
        data = json.dumps(normalized_item(item, True), sort_keys=True,
                          separators=(",", ":"), ensure_ascii=False).encode("utf-8")
        digest = hashlib.sha256(digest + data).digest()
    return digest.hex()


@dataclass
class HistoryContext:
    body: dict
    history: list
    previous: dict
    scope: object
    mode: str
    input_count: int
    replayed: int = 0

    def record_metadata(self, output):
        # Fixed-size fingerprint, not an extra copy of the wire transcript.
        result = {"session_scope": self.scope}
        count = self.previous.get("wire_count", 0 if self.mode == "fresh" else None)
        if count is None:
            return result  # legacy response, no trustworthy full replay fingerprint
        items = request_items(self.body) + list(output)
        result.update(wire_count=count + len(items),
                      wire_digest=fingerprint(items, self.previous.get("wire_digest")))
        return result


def prepare_history(body, record, headers):
    items = request_items(body)
    scope = session_scope(body, headers)
    if record is None:
        return HistoryContext(body, [], {}, scope, "fresh", len(items))

    history, response = record[:2]
    previous = (record[3] or {}) if len(record) > 3 else {}
    owner = previous.get("session_scope")
    if owner and owner != scope:
        raise HistoryError("previous_response_id belongs to another session; "
                           "start without it or explicitly replay the desired input")

    output = response.get("output") or []
    count = previous.get("wire_count")
    dropped = 0
    mode = "delta"
    # Only remove a verified entire prior transcript (including its assistant output).
    # Repeated user messages or repeated tool results are not deduplication candidates.
    if output and isinstance(count, int) and 0 < count <= len(items):
        digest = previous.get("wire_digest")
        if digest and fingerprint(items[:count]) == digest:
            dropped, mode = count, "full_replay"
    # Some clients echo just the immediately preceding response output. Require
    # matching item identities and exact meaningful contents.
    if not dropped and output and len(items) >= len(output) and all(
        isinstance(item.get("id"), str) and item["id"] for item in output
    ) and all(normalized_item(a) == normalized_item(b)
              for a, b in zip(items[:len(output)], output)):
        dropped, mode = len(output), "output_replay"

    output_ids = {item["id"] for item in output if isinstance(item.get("id"), str)}
    if any(isinstance(item.get("id"), str) and item["id"] in output_ids
           for item in items[dropped:]):
        raise HistoryError("input overlaps previous_response_id but is not an exact replay; "
                           "send only new items or replay the full input without previous_response_id")

    if dropped:
        body = dict(body, input=items[dropped:])
    return HistoryContext(body, history, previous, scope or owner, mode, len(items), dropped)


def shared_prefix_hint(system_end, leading_user_starts, minimum=512):
    """Use a real token boundary before the final initial user turn. Never add input."""
    if (len(leading_user_starts) >= 2 and
            leading_user_starts[-1] - leading_user_starts[0] >= minimum):
        return leading_user_starts[-1]
    return system_end


def compaction_owner(ref):
    """Memory-only replicas tag opaque references so replay reaches their owner."""
    if not isinstance(ref, str):
        return None, ref
    tag, _, inner = ref.partition(":")
    if tag.startswith("qe_r") and tag[4:].isascii() and tag[4:].isdigit() and len(tag) <= 10:
        return int(tag[4:]), inner
    return None, ref
