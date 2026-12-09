"""Content-based replica routing hints (not permission or KV validation).

A worker still compares actual token IDs and compatible model/state before reuse.
Session metadata and transport IDs never enter the routing key.
"""
import hashlib
import json


def _canon(x):
    return json.dumps(x, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def _tools(value):
    if not isinstance(value, list):
        return value
    normalized = []
    for tool in value:
        if isinstance(tool, dict) and tool.get("type") == "namespace":
            tool = dict(tool, tools=_tools(tool.get("tools")))
        normalized.append(tool)
    return sorted(normalized, key=_canon)


def prefix_chain(body):
    """[(hash, chars)] for shared instructions/tools and growing message prefixes."""
    head = _canon({"tools": _tools(body.get("tools") or []),
                   "system": body.get("system"), "instructions": body.get("instructions")})
    h = hashlib.blake2b(head.encode(), digest_size=16)
    chars = len(head)
    # Save the stable header independently of session-specific first messages.
    out = [(h.digest(), chars)] if body.get("tools") or body.get("system") or body.get("instructions") else []
    items = body.get("messages") or body.get("input") or []
    if isinstance(items, str):
        items = [{"role": "user", "content": items}]
    if not isinstance(items, list):
        return out
    for m in items:
        if isinstance(m, dict) and m.get("type", "message") == "message":
            # Per-session transport identities do not change the rendered message.
            m = {k: v for k, v in m.items() if k not in ("id", "status")}
        s = _canon(m)
        h.update(b"\x1e" + s.encode())
        chars += len(s)
        out.append((h.digest(), chars))
    return out


def cached_match(chain, keys, alive):
    """Return per-replica prefix lengths and full-prefix holders, even for tiny prompts."""
    match = {r: 0 for r in alive}
    for h, c in chain:
        for r in keys.get(h, ()):
            if r in match:
                match[r] = max(match[r], c)
    full = set(keys.get(chain[-1][0], ())).intersection(alive) if chain else set()
    return match, full
