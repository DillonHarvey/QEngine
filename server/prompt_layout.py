"""Opt-in stable Qwen prompt layout; never rewrite an ordinary conversation.

The client chooses shared and agent-specific instructions and common tools.
The native engine gets a hint measured on actual rendered token IDs, never
on unverified character offsets or a fabricated concatenation of token IDs.
"""
import array
import collections
from dataclasses import dataclass
import hashlib
import json
import threading

from content_cache import ContentError, MAX_EXPANDED_BYTES, MAX_REFERENCES, REF_TYPE, resolve_content_request

FIELD = "qengine_prompt"
SEPARATOR = "\n\n"


class LayoutError(ContentError):
    def __init__(self, message, status=400):
        code = {413: "qengine_prompt_too_large", 503: "qengine_prompt_disabled"}.get(status, "qengine_prompt_invalid")
        super().__init__(message, code, status)


def _parts(value, field):
    if not isinstance(value, list) or len(value) > MAX_REFERENCES:
        raise LayoutError(f"{field} must be an ordered list of text strings or content references")
    parts = []
    for item in value:
        if isinstance(item, str):
            parts.append({"type": "text", "text": item})
        elif isinstance(item, dict) and item.get("type") == REF_TYPE and set(item) == {"type", "id"}:
            parts.append(dict(item))
        else:
            raise LayoutError(f"{field} accepts only strings or explicit content-reference objects")
    return parts


def _tool_name(tool):
    f = tool.get("function", tool) if isinstance(tool, dict) else None
    return f.get("name") if isinstance(f, dict) else None


@dataclass(frozen=True)
class PromptLayout:
    shared_text: str
    has_agent: bool
    shared_tool_names: tuple | None

    def order_tools(self, tools, *, anthropic=False):
        """Partition the already canonicalized list, without adding any tools."""
        if self.shared_tool_names is None:
            return tools, tools
        if tools is not None and not isinstance(tools, list):
            raise LayoutError("tools must be a list when shared_tool_names is used")
        def name_of(tool):
            # Anthropic conversion reads the top-level name, never function.name.
            return (tool.get("name") if isinstance(tool, dict) else None) if anthropic else _tool_name(tool)

        named = {}
        for tool in tools or []:
            name = name_of(tool)
            if not isinstance(name, str) or not name or name in named:
                raise LayoutError("shared_tool_names requires unique, nonempty tool names")
            named[name] = tool
        wanted = set(self.shared_tool_names)
        if not wanted.issubset(named):
            raise LayoutError("shared_tool_names contains a tool not available in this request")
        shared = [t for t in tools or [] if name_of(t) in wanted]
        private = [t for t in tools or [] if name_of(t) not in wanted]
        return shared + private, shared


def prepare_prompt_request(body, cache, anthropic=False, enabled=True):
    """Expand the opt-in layout into ordinary messages, then resolve all refs.

    The same content resolver sees every reference, including the layout, so
    the per-request expansion budget cannot be bypassed by splitting fields.
    The history and task messages are not moved, sorted, or deduplicated.
    """
    if not isinstance(body, dict) or FIELD not in body:
        return resolve_content_request(body, cache, anthropic), None
    if not enabled or cache is None:
        raise LayoutError("cache-aware prompt layout is disabled", 503)
    plan = body[FIELD]
    if not isinstance(plan, dict) or set(plan) - {"shared", "agent", "shared_tool_names"} or "shared" not in plan:
        raise LayoutError("qengine_prompt requires shared and accepts optional agent and shared_tool_names")
    shared = _parts(plan["shared"], "shared")
    agent = _parts(plan.get("agent", []), "agent")
    if not shared or len(shared) + len(agent) > MAX_REFERENCES:
        raise LayoutError("shared must be nonempty; at most 256 total instruction blocks")
    names = plan.get("shared_tool_names")
    if "shared_tool_names" in plan:
        if (not isinstance(names, list) or len(names) > MAX_REFERENCES or
                any(not isinstance(n, str) or not n for n in names) or len(set(names)) != len(names)):
            raise LayoutError("shared_tool_names must be a list of distinct, nonempty tool names")
        names = tuple(names)
    messages = body.get("messages")
    if not isinstance(messages, list) or not messages:
        raise LayoutError("qengine_prompt requires a nonempty messages list")
    if isinstance(messages[0], dict) and messages[0].get("role") in ("system", "developer"):
        raise LayoutError("put leading system/developer instructions in qengine_prompt, not messages")
    if anthropic and body.get("system") is not None:
        raise LayoutError("send either system or qengine_prompt, not both")
    result = dict(body)
    del result[FIELD]
    if anthropic:
        result["system"] = shared + agent
    else:
        result["messages"] = [{"role": "system", "content": shared + agent}] + messages
    result = resolve_content_request(result, cache, anthropic)
    parts = result["system"] if anthropic else result["messages"][0]["content"]
    common = SEPARATOR.join(p["text"] for p in parts[:len(shared)])
    full = SEPARATOR.join(p["text"] for p in parts)
    if not common.strip():
        raise LayoutError("shared instructions must contain non-whitespace text")
    try:
        if len(full.encode("utf-8")) > MAX_EXPANDED_BYTES:
            raise LayoutError("assembled instructions exceed the 16 MiB limit", 413)
    except UnicodeError as ex:
        raise LayoutError("instructions must be valid UTF-8") from ex
    layout = PromptLayout(common, bool(agent), names)
    layout.order_tools(result.get("tools"), anthropic=anthropic)  # validate names before conversion
    if anthropic:
        result["system"] = full
    else:
        result["messages"][0] = {"role": "system", "content": full}
    return result, layout


class PrefixPlanner:
    """Bounded CPU cache of shared-only probe prefixes; native reuse is separate.

    Rendering a probe with the same template/options respects BPE boundaries,
    reasoning configuration and tool formatting. Only the exact token LCP
    with the real prompt can become its checkpoint hint. A stale probe can
    lose a hit, but cannot create an invalid prefix or change prompt IDs.
    """
    def __init__(self, min_hint=512, max_entries=64, max_tokens=2_000_000):
        self.min_hint = max(1, min_hint)
        self.max_entries = max(0, max_entries)
        self.max_tokens = max(0, max_tokens)
        self.lock = threading.RLock()
        self.probes = collections.OrderedDict()
        self.tokens = 0
        self.counters = dict(requests=0, probe_hits=0, probe_misses=0, probe_failures=0,
                             adjusted_hints=0, short_prefixes=0, shared_prefix_tokens=0,
                             system_prefix_tokens=0)

    def _probe(self, messages, tools, kw, render, encode):
        key = hashlib.sha256(json.dumps([messages, tools, kw], ensure_ascii=False,
                                        separators=(",", ":"), allow_nan=False).encode("utf-8")).digest()
        cached = self.probes.get(key)
        if cached is not None:
            self.probes.move_to_end(key)
            self.counters["probe_hits"] += 1
            return cached
        self.counters["probe_misses"] += 1
        ids = encode(render(messages, tools, **kw))
        hint = getattr(ids, "hint", 0)
        if not 0 < hint < len(ids):
            raise ValueError("probe has no usable leading system boundary")
        prefix = array.array("I", ids[:hint])
        if self.max_entries and len(prefix) <= self.max_tokens:
            self.probes[key] = prefix
            self.tokens += len(prefix)
            while len(self.probes) > self.max_entries or self.tokens > self.max_tokens:
                _, old = self.probes.popitem(last=False)
                self.tokens -= len(old)
        return prefix

    def choose(self, ids, probe_messages=None, probe_tools=None, kw=None, render=None, encode=None):
        original = max(0, min(getattr(ids, "hint", 0), len(ids) - 1))
        shared, hint, status = original, original, "full_system"
        with self.lock:
            self.counters["requests"] += 1
            self.counters["system_prefix_tokens"] += original
            if probe_messages is not None and original:
                try:
                    prefix = self._probe(probe_messages, probe_tools, kw or {}, render, encode)
                    shared = 0
                    for i in range(min(original, len(prefix))):
                        if ids[i] != prefix[i]:
                            break
                        shared += 1
                    if shared >= self.min_hint:
                        hint, status = shared, "verified_shared"
                        self.counters["adjusted_hints"] += int(hint != original)
                    else:
                        status = "shared_too_short"
                        self.counters["short_prefixes"] += 1
                except Exception:
                    # This is only a performance hint. A failed probe must
                    # never cause an otherwise valid generation to fail.
                    shared, status = None, "probe_failed"
                    self.counters["probe_failures"] += 1
            elif not original:
                shared, status = None, "no_system_boundary"
            self.counters["shared_prefix_tokens"] += shared or 0
        return {"system_prefix_tokens": original, "shared_prefix_tokens": shared,
                "checkpoint_hint_tokens": hint, "status": status}

    def stats(self):
        with self.lock:
            return dict(self.counters, probe_entries=len(self.probes), probe_tokens=self.tokens,
                        min_hint_tokens=self.min_hint)
