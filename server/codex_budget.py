"""Bounded, content-free request budget telemetry for Codex-owned turns.

The Responses adapter owns retry accounting; Codex owns agent lifecycle and
all side effects. The ledger records observations, not resumable agent state.
"""
from collections import deque
from copy import deepcopy
import hashlib
import json
import os
from threading import Lock
import time

from codex_guard import reasoning_limit, preset_effort, CODEX_THINKING_LIMITS
from codex_reasoning import FAST_ACTIONS, TARGETS
from codex_task_reasoning import TASK_PROFILES
from codex_turn_budget import TurnUsageLedger

RECENT_LIMIT = 128
NATIVE_STOPS = frozenset(("max_output_tokens", "context_limit", "engine_length",
                          "exact_repetition", "prose_repetition", "forced_close_failed",
                          "kv_pool_full", "cancelled", "shutdown", "stop", "tool_calls",
                          "content_filter"))
RETRYABLE_STOPS = frozenset(("engine_length", "exact_repetition", "prose_repetition",
                             "forced_close_failed", "kv_pool_full"))


def native_stop_reason(finish, generated, requested, context_room, guard=None,
                       *, cancelled=False, shutdown=False):
    if cancelled:
        return "cancelled"
    if shutdown:
        return "shutdown"
    if guard in NATIVE_STOPS:
        return guard
    if finish == "length":
        if requested is not None and generated >= requested:
            return "max_output_tokens"
        if generated >= context_room:
            return "context_limit"
        return "engine_length"
    return finish if finish in NATIVE_STOPS else "unknown"


def native_stop(usage, finish):
    details = usage.get("qe_generation") or {}
    stop = details.get("stop_reason") if isinstance(details, dict) else None
    if isinstance(stop, str) and stop in NATIVE_STOPS:
        # The adapter, not the decoder, decides whether a parsed tool is valid.
        return "tool_calls" if stop == "stop" and finish == "tool_calls" else stop
    guard = usage.get("qe_generation_guard")
    if isinstance(guard, str) and guard in RETRYABLE_STOPS:
        return guard
    return "unclassified_length" if finish == "length" else (
        finish if isinstance(finish, str) and finish in NATIVE_STOPS else "unknown")


def _count(value):
    return value if type(value) is int and value >= 0 else None


def _hash(value):
    if not isinstance(value, str) or not value.strip() or len(value) > 1024:
        return None
    return hashlib.sha256(value.encode("utf-8", errors="surrogatepass")).hexdigest()


def correlation(body, headers, scope):
    """Use Codex 0.174.0's documented metadata projections, never prompt guesses."""
    metadata = body.get("client_metadata")
    metadata = metadata if isinstance(metadata, dict) else {}
    raw = metadata.get("x-codex-turn-metadata") or headers.get("x-codex-turn-metadata")
    canonical = {}
    if isinstance(raw, str) and len(raw) <= 8192:
        try:
            parsed = json.loads(raw)
            if isinstance(parsed, dict):
                canonical = parsed
        except (ValueError, RecursionError):
            pass
    def pick(key, header=None):
        return (canonical.get(key) or metadata.get(key) or
                (metadata.get(header) or headers.get(header) if header else None))
    kind = pick("subagent_kind", "x-openai-subagent")
    parent = _hash(pick("parent_thread_id", "x-codex-parent-thread-id"))
    role = "subagent" if kind in ("collab_spawn", "thread_spawn") or parent else (
        "other" if isinstance(kind, str) and kind else "unidentified")
    return {"session_hash": _hash(pick("session_id", "session-id")) or scope,
            "thread_hash": _hash(pick("thread_id", "thread-id")),
            "parent_thread_hash": parent, "turn_hash": _hash(pick("turn_id")),
            "root_turn_hash": _hash(pick("root_turn_id")), "agent_role": role}


def safe_native_details(usage):
    raw = usage.get("qe_generation")
    if not isinstance(raw, dict):
        return {}
    result = {key: _count(raw.get(key)) for key in
              ("output_limit", "context_room", "thinking_budget")}
    source = raw.get("thinking_budget_source")
    if isinstance(source, str):
        result["thinking_budget_source"] = source if source in (
            "request", "default", "none", "codex_default", "codex_ceiling",
            "adaptive", "adaptive_fast", "loop_guard", "disabled", "unavailable") or source in (
                "effort:low", "effort:medium", "effort:high", "effort:xhigh",
                "effort:max", "effort:none", "effort:minimal") else "other"
    # Bounded server-owned classification; never retain raw prompt text.
    profile = raw.get("task_reasoning_profile")
    if isinstance(profile, str) and (profile == "general" or profile in TASK_PROFILES):
        result["task_reasoning_profile"] = profile
    # New adaptive fast paths have no separate request-wide ceiling.
    # Accept only a known action paired with its exact native threshold.
    action = raw.get("adaptive_action")
    if (source == "adaptive_fast" and isinstance(action, str)
            and action in FAST_ACTIONS and result["thinking_budget"] == TARGETS[action][1]):
        result["adaptive_action"] = action
    # Decode older worker telemetry during rolling upgrades only.
    ceiling = _count(raw.get("thinking_ceiling"))
    action = raw.get("adaptive_action")
    cap = result["thinking_budget"]
    if (source == "adaptive" and isinstance(action, str) and action in FAST_ACTIONS
            and cap is not None and ceiling is not None
            and 0 < cap < ceiling <= max(CODEX_THINKING_LIMITS.values())):
        result.update(thinking_ceiling=ceiling, adaptive_action=action)
    forced = raw.get("thinking_close_reason")
    result["thinking_close_reason"] = forced if forced in ("budget", "max_tokens") else None
    return result


def _request_thinking_cap(details):
    # A validated temporary threshold is not a cap on a subsequent attempt.
    if details.get("thinking_budget_source") == "adaptive_fast" and details.get("adaptive_action") in FAST_ACTIONS:
        return None
    return details.get("thinking_ceiling", details.get("thinking_budget"))


def remaining_thinking(previous, usage):
    """Track explicit/legacy caps; adaptive retries share total output only."""
    details = safe_native_details(usage)
    cap = _request_thinking_cap(details)
    if previous is not None:
        cap = previous if cap is None else min(previous, cap)
    if cap is None:
        return None
    if cap == 0:
        return 0
    used = _count((usage.get("completion_tokens_details") or {}).get("reasoning_tokens"))
    # Missing reasoning usage cannot certify spare reasoning capacity.
    return max(0, cap - used) if used is not None else 0


class BudgetLedger:
    def __init__(self):
        self.lock = Lock()
        self.active = {}
        self.recent = deque(maxlen=RECENT_LIMIT)
        self.turns = TurnUsageLedger()

    @staticmethod
    def _log(event, row):
        if os.environ.get("QE_CODEX_BUDGET_TRACE", "1") != "0":
            # Only bounded identifiers, numeric counters and controlled enums.
            try:
                print("[codex-budget] " + json.dumps(dict(row, event=event),
                                                        separators=(",", ":")), flush=True)
            except OSError:
                pass  # diagnostic output must never fail generation

    def begin(self, rid, body, headers, scope, effort, limit, greeting, *, adaptive=False):
        options = body.get("reasoning") or {}
        explicit_think = options.get("max_tokens") if isinstance(options, dict) else None
        row = dict(response_id=rid, started_ns=time.time_ns(), **correlation(body, headers, scope),
                   reasoning_effort=preset_effort(effort),
                   requested_output_tokens=body.get("max_output_tokens"),
                   resolved_output_limit=limit,
                   output_limit_source="client" if body.get("max_output_tokens") is not None
                   else ("greeting_default" if greeting else "preset_default"),
                   requested_thinking_budget=explicit_think if type(explicit_think) is int else None,
                   thinking_policy="disabled" if preset_effort(effort) == "none" else (
                       "adaptive" if adaptive else "legacy"),
                   preset_thinking_budget=(None if adaptive and preset_effort(effort) != "none"
                                           else reasoning_limit(effort, greeting)),
                   remaining_output_tokens=limit, remaining_thinking_tokens=None,
                   remaining_generation_capacity=None,
                   attempts=[], response_status="in_progress", termination_reason=None,
                   complete_tool_calls=0)
        with self.lock:
            self.active[rid] = row
            self._log("begin", row)

    def start_attempt(self, rid, limit, thinking_cap):
        with self.lock:
            row = self.active.get(rid)
            if row is not None:
                row["attempts"].append(dict(index=len(row["attempts"]), requested_output_limit=limit,
                                            retry_thinking_limit=thinking_cap,
                                            generated_tokens=None, validated_calls=0))
                row["remaining_output_tokens"] = limit
                row["remaining_generation_capacity"] = None
                return len(row["attempts"]) - 1
        return None

    def native_progress(self, rid, index, generated, details, reasoning_tokens):
        """Sample scheduler progress, never persist or replay generated text."""
        with self.lock:
            row = self.active.get(rid)
            if row is None or index is None or index != len(row["attempts"]) - 1:
                return
            attempt = row["attempts"][index]
            if attempt["generated_tokens"] is not None:
                return  # authoritative adapter usage was already received
            native = safe_native_details({"qe_generation": details})
            capacity = native.get("output_limit")
            available = max(0, capacity - generated) if capacity is not None else None
            attempt.update(native, native_generated_so_far=generated,
                           native_reasoning_so_far=reasoning_tokens,
                           remaining_generation_capacity=available)
            row["remaining_generation_capacity"] = available
            row["remaining_output_tokens"] = max(0, attempt["requested_output_limit"] - generated)
            cap = _request_thinking_cap(native)
            row["remaining_thinking_tokens"] = (max(0, cap - reasoning_tokens)
                                                if cap is not None and reasoning_tokens is not None else None)

    def observe(self, rid, index, usage, finish, remaining, thinking_remaining, parsed_calls=0):
        with self.lock:
            row = self.active.get(rid)
            if row is None or index >= len(row["attempts"]):
                return
            generated = _count(usage.get("completion_tokens"))
            attempt = row["attempts"][index]
            native = safe_native_details(usage)
            cap = native.get("output_limit")
            capacity = max(0, cap - generated) if cap is not None and generated is not None else None
            attempt.update(native, generated_tokens=generated,
                           remaining_generation_capacity=capacity,
                           prompt_tokens=_count(usage.get("prompt_tokens")),
                           reasoning_tokens=_count((usage.get("completion_tokens_details") or {}).get("reasoning_tokens")),
                           tool_tokens=_count(usage.get("qe_tool_tokens")),
                           native_stop_reason=native_stop(usage, finish),
                           parsed_calls=parsed_calls, remaining_output_tokens=remaining if generated is not None else None,
                           remaining_thinking_tokens=thinking_remaining)
            row["remaining_output_tokens"] = attempt["remaining_output_tokens"]
            row["remaining_thinking_tokens"] = thinking_remaining
            row["remaining_generation_capacity"] = capacity

    def validate(self, rid, index, count=0, error=None):
        with self.lock:
            row = self.active.get(rid)
            if row is not None and index < len(row["attempts"]):
                row["attempts"][index].update(validated_calls=count, validation_error=error)

    def terminal(self, rid, status, reason, calls=0):
        with self.lock:
            row = self.active.get(rid)
            if row is not None:
                row.update(response_status=status, termination_reason=reason, complete_tool_calls=calls)

    def reject(self, rid, status, code=None):
        with self.lock:
            row = self.active.get(rid)
            if row is not None:
                row["backend_http_status"] = status
                if code in ("context_length_exceeded", "model_not_found", "invalid_request_error"):
                    row["backend_error_code"] = code

    def end(self, rid, delivered, http_status=None):
        with self.lock:
            row = self.active.pop(rid, None)
            if row is None:
                return
            row.update(transport_delivered=delivered, http_status=http_status, ended_ns=time.time_ns())
            if row["response_status"] == "in_progress":
                row.update(response_status="failed" if delivered else "cancelled",
                           termination_reason=(row.get("backend_error_code") or "http_rejected")
                           if delivered else "transport_interrupted")
            if row["attempts"] and row["attempts"][-1]["generated_tokens"] is None:
                # A disconnect or setup failure may prevent final native usage.
                row["remaining_output_tokens"] = None
                row["remaining_thinking_tokens"] = None
                row["remaining_generation_capacity"] = None
            self.recent.append(row)
            self.turns.record(row)
            self._log("end", row)

    def snapshot(self):
        with self.lock:
            return {"active_budget_requests": deepcopy(list(self.active.values())),
                    "recent_budget_requests": deepcopy(list(self.recent)),
                    **self.turns.snapshot(self.active.values())}
