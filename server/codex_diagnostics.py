"""Per-server transport counters. Store no tool arguments, schema text or identities."""
from collections import Counter
from codex_budget import BudgetLedger, RECENT_LIMIT
from codex_turn_budget import merge_turn_budgets
import hashlib
import json
from threading import Lock
import time
import uuid


def tool_token_count(ids, start, end, think_open, think_close, thinking):
    """Count verified output IDs in Qwen's actual tool tokens, including incomplete calls."""
    inside = False
    count = 0
    for token in ids:
        if inside:
            count += 1
            if token == end:
                inside = False
        elif token == think_open:
            thinking = True
        elif token == think_close:
            thinking = False
        elif not thinking and token == start:
            inside = True
            count += 1
    return count


def declaration_count(entries):
    return sum(declaration_count(t.get("tools", [])) if t.get("type") == "namespace" else 1
               for t in entries if isinstance(t, dict))


COUNTERS = (
    "requests", "direct_mode_requests", "wire_bytes", "tool_definition_bytes_total", "active_requests",
    "peak_active_requests", "validated_calls", "native_js_calls", "first_attempt_native_calls",
    "first_attempt_tool_call_slots", "first_attempt_valid_native_tool_calls",
    "native_patch_available_requests", "native_patch_alias_requests",
    "native_patch_calls", "first_attempt_patch_calls", "bridge_calls", "invalid_tool_attempts", "unknown_tool_attempts", "tool_retries",
    "retried_tool_turns", "recovered_tool_turns", "stream_failures", "failed_responses",
    "policy_rejection_guidance_requests",
    "nonterminal_response_attempts", "nonterminal_response_retries",
    "generic_terminal_rejected", "generic_commentary_suppressed", "generic_commentary_chars",
    "generic_replay_omitted", "generic_replay_chars", "generic_summary_suppressed",
    "stream_disconnects", "incomplete_responses", "completed_responses", "discovery_calls", "discovered_declarations",
    "logical_input_tokens", "cached_input_tokens", "computed_prefill_tokens", "retry_prefill_tokens",
    "generated_tokens", "retry_generated_tokens", "tool_generation_tokens", "generation_guard_stops",
    "websocket_connections", "websocket_active_connections", "websocket_requests",
    "websocket_continuations", "websocket_warmups", "websocket_wire_bytes", "websocket_errors",
    "summary_jobs_queued", "summary_jobs_completed", "summary_jobs_dropped", "summary_tool_fast_path",
    "websocket_gpu_warmups", "websocket_warmup_rows", "websocket_warmup_cached",
    "websocket_warmup_computed", "websocket_gpu_warmup_errors", "websocket_protocol_only_warmups",
    "kv_retention_grants", "kv_retention_refused",
    "websocket_parsed_requests", "response_prepare_calls", "response_prepare_ns",
    "response_save_calls", "response_save_ns", "ephemeral_record_saves",
    "prompt_build_calls", "prompt_build_ns", "prompt_encode_calls", "prompt_encode_ns",
    "prompt_prefix_hits", "prompt_prefix_tokens", "prompt_ram_segment_tokens",
    "prompt_disk_segment_tokens", "prompt_generated_segment_tokens", "prompt_new_tokenized_tokens",
    "summary_jobs_started", "summary_jobs_preempted", "summary_inference_calls", "summary_inference_ns",
    "summary_inference_input_tokens", "summary_inference_cached_tokens", "summary_inference_output_tokens",
    "summary_blocking_calls", "summary_blocking_ns", "websocket_active_warmups", "active_compactions",
    "repetition_guidance_requests", "repetition_polling_exempt_requests",
    "repetition_command", "repetition_read", "repetition_test", "repetition_failed_edit",
    "repetition_failed_agent", "repetition_resolved_investigation", "repetition_commentary", "repetition_reasoning",
    "host_rejection_guidance_requests", "host_rejection_guard_attempts",
    "host_rejection_guard_retries", "host_rejection_guard_stops",
)


class CodexDiagnostics:
    def __init__(self, *, dflash_loaded=None, grammar_available=None, grammar_enabled=None):
        self.capabilities = dict(dflash_loaded=dflash_loaded, tool_grammar_available=grammar_available,
                                 tool_grammar_enabled=grammar_enabled)
        self.lock = Lock()
        self.instance_id = uuid.uuid4().hex
        self.launched_at = int(time.time())
        self.totals = Counter(dict.fromkeys(COUNTERS, 0))
        self.latest = dict(last_request_ns=0, delivery_mode=None, top_level_tool_entries=0, tool_definition_bytes=0,
                           model_tool_count=0, model_tool_definition_bytes=0)
        self.active_sessions = Counter()
        self.budget = BudgetLedger()

    def begin(self, scope, body, translated, registry, wire_bytes):
        body_tools = body.get("tools") or []
        model_tools = translated.get("tools") or []
        def size(value):
            return len(json.dumps(value, ensure_ascii=False, separators=(",", ":")).encode())
        observed = 0
        if isinstance(body.get("input"), list):
            for item in body["input"]:
                if item.get("type") in ("tool_search_output", "additional_tools"):
                    observed += declaration_count(item.get("tools") or [])
        wire_size = size(body_tools)
        with self.lock:
            self.latest = dict(last_request_ns=time.time_ns(), delivery_mode="code_mode" if registry.code_mode_delivery else "direct",
                               top_level_tool_entries=len(body_tools), tool_definition_bytes=wire_size,
                               model_tool_count=len(model_tools), model_tool_definition_bytes=size(model_tools))
            self.totals.update(requests=1, direct_mode_requests=int(not registry.code_mode_delivery),
                               native_patch_available_requests=int(getattr(registry, "code_mode_patch", False)),
                               native_patch_alias_requests=int(getattr(registry, "code_mode_patch_alias", None) is not None),
                               active_requests=1, wire_bytes=wire_bytes,
                               tool_definition_bytes_total=wire_size, discovered_declarations=observed)
            self.totals["peak_active_requests"] = max(self.totals["peak_active_requests"], self.totals["active_requests"])
            if scope:
                self.active_sessions[scope] += 1

    def end(self, scope):
        with self.lock:
            self.totals["active_requests"] -= 1
            if scope:
                self.active_sessions[scope] -= 1
                if not self.active_sessions[scope]:
                    del self.active_sessions[scope]

    def attempt(self, usage, index):
        prompt = usage.get("prompt_tokens", 0)
        cached = (usage.get("prompt_tokens_details") or {}).get("cached_tokens", 0)
        generated = usage.get("completion_tokens", 0)
        computed = max(0, prompt - cached)
        self.add(logical_input_tokens=prompt if not index else 0, cached_input_tokens=cached if not index else 0,
                 computed_prefill_tokens=computed, retry_prefill_tokens=computed if index else 0,
                 generated_tokens=generated, retry_generated_tokens=generated if index else 0,
                 tool_generation_tokens=usage.get("qe_tool_tokens", 0),
                 generation_guard_stops=int(bool(usage.get("qe_generation_guard"))))

    def add(self, **counts):
        with self.lock:
            self.totals.update(counts)

    def snapshot(self, *, include_budget=True):
        with self.lock:
            retried = self.totals["retried_tool_turns"]
            return dict(self.totals, **self.latest, active_identified_sessions=len(self.active_sessions),
                        tool_recovery_rate=self.totals["recovered_tool_turns"] / retried if retried else None,
                        launched_at=self.launched_at, instance_id=self.instance_id, **self.capabilities,
                        **(self.budget.snapshot() if include_budget else {}))


def merge_snapshots(rows, expected):
    """Report only measurements the router can combine across ready replicas."""
    latest = max(rows, key=lambda row: row["last_request_ns"])
    result = dict(latest)
    for key in COUNTERS:
        result[key] = sum(row.get(key, 0) for row in rows)
    if len(rows) > 1:
        # Two independent historical peaks need not coincide, and one session
        # may be issuing requests to two replicas. Expose per-worker values.
        result["peak_active_requests"] = result["active_identified_sessions"] = None
    result["replica_peaks"] = [row["peak_active_requests"] for row in rows]
    result["active_budget_requests"] = [record for row in rows for record in row.get("active_budget_requests", [])]
    result["recent_budget_requests"] = sorted(
        (record for row in rows for record in row.get("recent_budget_requests", [])),
        key=lambda record: record["ended_ns"])[-RECENT_LIMIT:]
    result.update(merge_turn_budgets(rows))
    for key in ("dflash_loaded", "tool_grammar_available", "tool_grammar_enabled"):
        values = {row[key] for row in rows}
        result[key] = values.pop() if len(values) == 1 else None
    retried = result["retried_tool_turns"]
    result["tool_recovery_rate"] = result["recovered_tool_turns"] / retried if retried else None
    result.update(replicas_reporting=len(rows), replicas_expected=expected,
                  launched_at=min(row["launched_at"] for row in rows),
                  instance_id=hashlib.sha256("|".join(row["instance_id"] for row in rows).encode()).hexdigest())
    return result


class ResponseLifetime:
    """ASGI scope cleanup covers streaming cancellation and failures before the first byte."""
    def __init__(self, app, metrics):
        self.app = app
        self.metrics = metrics

    async def __call__(self, scope, receive, send):
        if scope.get("method") != "POST":
            return await self.app(scope, receive, send)
        streaming = False
        delivered_terminal = False
        delivered_body = False
        http_status = None

        async def observe(message):
            nonlocal streaming, delivered_terminal, delivered_body, http_status
            await send(message)
            if message["type"] == "http.response.start":
                http_status = message.get("status")
                streaming = any(k.lower() == b"content-type" and v.startswith(b"text/event-stream")
                                for k, v in message.get("headers", ()))
            elif message["type"] == "http.response.body":
                delivered_body = not message.get("more_body", False)
                # The adapter yields exactly one SSE frame per chunk.
                if streaming and message.get("body", b"").startswith((b"event: response.completed\n",
                        b"event: response.failed\n", b"event: response.incomplete\n")):
                    delivered_terminal = True

        try:
            await self.app(scope, receive, observe)
        finally:
            rid = scope.pop("qe_codex_budget_id", None)
            if rid is not None:
                self.metrics.budget.end(rid, delivered_terminal if streaming else delivered_body, http_status)
            if "qe_codex_metrics_scope" in scope:
                if streaming and not delivered_terminal:
                    self.metrics.add(stream_disconnects=1)
                self.metrics.end(scope.pop("qe_codex_metrics_scope"))
