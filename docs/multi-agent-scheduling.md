# Multi-agent scheduling optimisation

Status: experimental server scheduler implemented; live acceptance pending. P0 host telemetry, P1 measured admission/service fairness, P2 bounded automatic batching adjustments, P3 disk-refusal observations, P4 continuation scoring on the existing tool-turn lifecycle, P5 controller/dashboard, and P6 mixed-context benchmark tooling are present. Native per-tier restore accounting, measured PCIe/I/O budgets, restore deduplication and physical validation remain pending.

### Try and compare

The legacy scheduler stays the default; it collects host-observed metrics unless
`QE_SCHED_TELEMETRY=0`. Restart with `QE_SCHED_POLICY=adaptive` to exercise the
experimental policy. On PowerShell set `$env:QE_SCHED_POLICY = "adaptive"` before
starting the existing launcher; rollback with `$env:QE_SCHED_POLICY = "legacy"`.
No cache directory changes are required. The Activity dashboard Scheduler card and
`/v1/codex/performance` worker.scheduler expose sampled policy data. Queue/Ready/Gap
columns are retained in finished and recently completed rows.
Request Queue/Ready/Gap metrics are monotonic host-observed durations; Ready is
engine first-token readiness, not a client TTFT, and Gap is a yield gap (may
include parking). Prefill rows are observable position advances; unknown final
or pipelined positions are not fabricated. Native start cost is bucketed by
ready/cached rows; cache source and transfer bytes are not known from this API.
The current active-first KV and Codex tool-turn handling remain unchanged.
Adaptive concurrency is a conservative admission limit, not a forced preemption.
Fairness uses bounded, decaying observed service time for tracked conversations
with explicit client session identity, never a main-agent label or shared
prompt alone. Unknown identities get ordinary cost/age scoring. Native DISK
refusals and successful retry-to-admission time are recorded separately; this
includes backoff/queue delay and is not physical disk-read latency. Automatic
compute-bound chunk reductions recover with hysteresis. Copy-bound prefill
passes retain the existing large-batch path. Native source and API headers
are intentionally unchanged: the native cache fingerprint hashes those files,
so a native edit would change cache compatibility on rebuild.
Use the benchmark commands below with identical settings and preserve the
legacy fallback until the physical acceptance gates pass.
Target: integration/codex-upstream-2.1.0-e316851. Initial hardware: Windows, Qwen4-35B-A3B, dual RTX 3090 24 GiB, TP2/PP1, 128 GiB system RAM, requested 64 GiB KV RAM budget, up to 1M logical context subject to fitted capacity. Keep existing cache directory and native model state.

## Objective and constraints

Maximise validated useful work per wall second (completed Codex turns and correct tool calls), while reducing queue, tool-ready and inter-token latency and avoiding memory thrash. Serve independent sessions and real Codex host subagents; do not implement a second agent orchestrator. Codex owns spawning, tool execution, permissions and parent/child state. All ordinary conversations have equal scheduling rights (existing no-main-thread policy); use measured cost, waiting time and service received, not guessed parent roles. Auxiliary summary/warmup work is lower priority with bounded resource use. Do not alter effort, output limits, prompt templates, tool protocol, RNG semantics or exact-prefix isolation to improve throughput. Never confuse 1M per-request logical context with concurrent resident KV capacity.

## Existing code and risks

- server/app.py: Admission.estimate/pick_next/batch_order/admit_next, QaSplit.window, Generator.idle_budget and Generator._loop already implement cached-row estimates (0.5 s refresh), aged shortest-prefill-first, backfill with starvation guard, shared prefill and fixed/profile time splits, bounded cut-ins, parking and preemption. Admission estimates full prompt minus cached rows; it does not distinguish cache source transfer cost in that score. Admission uses len(ids) + mtp_k + 2 for a native feasibility check; preserve correctness as generation grows. Do not add another engine thread or duplicate queue.
- server/engine.py and server/qe_capi.h: optional native capability paths for prefill_more/prefill_multi/step_batch, can_admit, pause/resume/park and cache probe. Native state changes must stay on the owning scheduler thread; capability/version gate any additions.
- src/engine.cpp, src/engine.h, src/capi.cpp, src/slot_policy.h, src/pool_order.h and model-specific backends: native slot, memory, speculative batch and pause policy. Current pause victims are newest admitted decoders, not prefills. Preserve paused-first room reservation and partial-failure handling. Inspect native costs before changing victim order.
- PROGRESS.md: recently added active-first hybrid KV and SSD cold storage. Successful asynchronous SSD commits release matching RAM owners, restore grace and protection prevent unsafe demotion. Full native build, writer suite and physical GPU/SSD soak still unverified. Do not bypass these safeguards or claim measured speedups.
- server/agents.py is observational; server/cache_routing.py and server/replica.py provide replica routing hints, not token/KV authority. TP2 cards are one engine, not independent replicas.
- docs/codex-performance.md and tests/custom/codex_benchmark_workload.py / codex_benchmark_cli.py already provide concurrency baselines. Reuse them, extend rather than duplicate. Follow AGENTS.md: leave upstream tests untouched; add fork tests under tests/custom and register in run.py.

## P0 — Baseline and observability (first implementation)
- Establish exact commit, model fingerprint, DFlash/MTP mode, native capabilities, per-card usable capacity, PCIe link under load, host/disk bandwidth, existing cache thresholds and fitted slots. Record cold and warm runs independently.
- Instrument monotonic queue arrival, admission, restore, actual computed prefill, first token/tool-ready, decode step intervals, park/pause/resume, completion and cancellation. Measure native step/pass time, batch occupancy, accepted/drafted tokens, exact source-tier hits, actual transfer bytes/time where supported, per-rank headroom and archive backlog. Record unsupported metrics as unknown, not zero; bound samples and avoid GPU synchronization in the hot path.
- Keep numeric counters and stable request/attempt identity; no raw prompt/reasoning content. Extend existing metrics and /v1/codex/performance, not a second telemetry system.
- Run existing direct API and CLI matrix at 1/2/4/8/16 agents; add burst, staggered arrivals, mixed 1K/12K/32K/128K (and capacity-safe long-context), tool waits 0/100/1000 ms, warm shared prefix vs unique prefix, pressure and cancellation. Separate HTTP/SSE and WebSocket delta. Verify correct receipts, tool IDs and completion.
- Gate: current scheduler baseline plus passing existing CPU fixtures; no policy changes yet.

## P1 — Adaptive admission and fairness
- Add a pure policy module (proposed server/scheduling_policy.py) consumed by Admission; legacy path unchanged behind a switch. Use conservative EWMA for observed prefill, per-tier restore and setup time, with cold-start fallback. Rank feasible foreground candidates by estimated service cost minus bounded age/service deficit. Unknown estimates fall back to current row-based order. Keep existing backfill and cut-in starvation constraints; a continuously arriving stream of short/warm jobs must not indefinitely block long/cold jobs. Add bounded per-conversation service accounting to prevent a flood of requests dominating, using validated existing identity or request-local fallback.
- Separate queue limit, admitted slots and active decode seats; dynamic admission limit must obey native can_admit and per-rank KV/scratch/graph capacity. Track incremental decode growth and reserve safe next-step/draft headroom without reserving entire max output. Add bounded overload/timeout handling and no extra retries on nonretryable errors.
- Replace wall-clock intervals in new policy with monotonic time. No parent/subagent preference by default. Do not treat reasoning effort as hard scheduling priority.
- Gate: deterministic fake engine tests for equal rights, starvation, cold vs warm restore cost, cache estimate invalidation, failed admission, partial pause, cancellations and impossible requests.

## P2 — Adaptive prefill/decode and continuous batching
- Refine QaSplit and idle_budget: choose supported prefill chunk sizes and decode windows from observed pass cost, p95 inter-token gap, queued uncached rows, oldest wait, and native pass bounds. Respect engine alignment, maximum pass size, long-prefill credit and decode floor. Avoid excessive tiny PCIe-bound passes. Maintain singleton fast path and bounded burst coalescing only when useful.
- Use existing prefill_multi and step_batch; refill released seats at safe boundaries without waiting for whole batches. Start with existing safe batch composition; experiment with grouping compatible grammar/vision/speculation paths only where backend supports it. Preserve per-slot sampling, logprobs, stop rollback, tool grammar, recurrent state, MTP/DFlash taps and lookahead invalidation.
- Use bounded control changes/hysteresis and periodic sampling, never busy polling. Do not enable unverified constrained DFlash paths by default.
- Gate: no dropped/duplicate tokens or changed per-request output under deterministic settings; valid tool calls; single-agent and mixed-long/short latency regressions checked.

## P3 — KV and PCIe-aware scheduling
- Prefer VRAM for active requests; active overflow RAM, cold idle state persisted to SSD per existing active-first policy. Distinguish logical context, shared physical rows, resident bytes and reserved capacity. Keep shared prefixes reference-counted; never reuse unrelated history. Cache identity includes exact rendered token prefix, model/quantization, template/tokenizer and compatible native state/steering.
- Add a read-only native estimate interface only if required for per-tier cached coverage and predicted bytes. A cache hit is not free: compare measured restore latency to recompute cost and use native-valid path. Deduplicate in-flight restore of identical compatible state only after ownership/race tests. Revalidate before admission; bounded I/O staging, safe asynchronous writes, restore grace and generation-checked completion.
- Coordinate prefill, expert paging, KV transfers and archive I/O with measured per-rank bandwidth and safe copy limits; do not infer topology from idle PCIe link. Prioritise active work over speculative prewarm/idle archive throughput, while guaranteeing cold writer progress. Avoid simultaneous restore/demote thrashing; bound moves and use cooldown, not fixed assumed bandwidth.
- Validate current preemption first; experiment with cost-aware victim choice only after baseline and rollback (bytes moved, near-completion estimate, last service, cooldown). Never pause in-flight prefill, protected state or unsafe speculative step; preserve partial failure, resume-first and fairness. No new parking default without measured benefit.
- Gate: native hybrid/disk/slot/pool and archive-race regressions, restart exact-prefix equivalence, multi-rank capacity invariants, cancellation during restore, failed disk writes, pressure soak. No OOM, stale owner or duplicate physical cache accounting.

## P4 — Codex tool-turn lifecycle
- Treat outstanding host tool waits as non-running: release compute seat at terminal tool-call response, retain only valid reusable prefix subject to active-first policy, promptly re-admit continuation with exact canonical history. Do not execute tools or synthesize continuation on server. No duplicate request work unless existing protocol explicitly allows exact replay.
- Prefer low-cost continuations by ordinary cost/age scoring, without inferring parent status from names, IPs or messages. Keep auxiliary summaries background/preemptible (existing foreground policy); cap optional work when user queue/decode pressure rises.
- Validate HTTP full replay, WebSocket delta, store=false, tool batches, errors, disconnect/reconnect and actual child-agent smoke (host-owned); no cross-session history leakage.
- Gate: real CLI and direct API tests independently verify receipt order, output IDs, exactly-once terminal events and no empty false-success responses.

## P5 — Adaptive controller and dashboard
- Tune low-rate controller with measured rates and pressure: effective admission cap, prefill chunk/window, coalescing delay, and I/O budget within validated bounds; change one policy dimension at a time with hysteresis and rollback. Keep fixed configuration override. Aim for high useful throughput, not max VRAM occupancy or max agent count.
- Expose current policy/version, effective limits, queue reason/wait, TTFT, inter-token gaps, active batch width, useful vs physical tok/s, cache-source rows, transfers, prefill/decode split, queue depth, preemption/restore counts, per-card capacity and PCIe counters where available. Freeze final request telemetry in completed/history; slot reuse must not rewrite historic rows. Extend existing dashboard/metrics, no raw reasoning content.
- Proposed switches: QE_SCHED_POLICY=legacy|adaptive (legacy until gates pass), QE_SCHED_TELEMETRY=0|1; reuse existing native/CLI knobs. Validate disabled path, missing capability, mixed replica versions.

## P6 — Acceptance and rollout

Baseline commands (same model/configuration on idle Windows server):
    python tests/custom/codex_benchmark_workload.py --mode matrix --agents 1,2,4,8,16 --turns 10 --transports ws-delta --report scheduler-baseline.json
    python tests/custom/codex_benchmark_cli.py --mode matrix --agents 1,4,8,16 --turns 10
    python tests/custom/run.py --list

For mixed-context, staggered arrivals on the legacy baseline (restart the
existing server launcher with `$env:QE_SCHED_POLICY = "legacy"` first):

    python tests/custom/codex_benchmark_workload.py --mode matrix --agents 1,2,4,8,16 --turns 10 --transports ws-delta --context-pattern 256,3072,8192,32768 --arrival-stagger-ms 25 --tool-delay-ms 100 --require-scheduler-policy legacy --report scheduler-legacy.json

Restart the same launcher with `$env:QE_SCHED_POLICY = "adaptive"`, keeping
model, settings, and native cache directory unchanged, then run:

    python tests/custom/codex_benchmark_workload.py --mode matrix --agents 1,2,4,8,16 --turns 10 --transports ws-delta --context-pattern 256,3072,8192,32768 --arrival-stagger-ms 25 --tool-delay-ms 100 --require-scheduler-policy adaptive --report scheduler-adaptive.json

Context pattern values count repeated four-word phrases, not exact tokens;
the benchmark reports actual prompt token counts. Add `--unique-prefix` for
distinct synthetic context identities (some common template/tool tokens can
still be shared). Reports retain before/after per-worker scheduler snapshots
without combining percentiles or claiming exact transfer timings.

Run the same matrix with each policy, repeat at least three times with controlled warm/cold states and identical seeds/inputs where applicable; extend workloads as needed. Report p50/p95 queue, TTFT/tool-ready, terminal and inter-token latency; validated tool calls/s, useful output tok/s and physical tokens including retries; computed prefill; GPU memory/power, per-tier bytes, transfer latency, disk writes, fairness and faults. Report per-concurrency, not just peak aggregate. Distinguish cache/CPU gains from GPU compute gains. Include 30–60 minute pressure soak and restart with persistent cache, explicit failure/skip results.

Initial engineering targets (proposals, not measured): singleton throughput/latency within 5% of baseline; 8–16-agent validated throughput +20% where compute or I/O headroom exists; p95 tool-ready latency -25% on mixed workload; p95 inter-token gap no worse than baseline by >10%; zero attributable OOM, cache identity errors, duplicate/missing terminal events and starvation of feasible jobs. If targets conflict, correctness and bounded responsiveness win. Measure fairness under sustained arrivals and admission feasibility; do not claim an absolute latency bound for an impossible-to-fit request. Preserve legacy rollback and existing cache files. Only switch default after CPU, native build, live dual-GPU regression and benchmark gates pass; update PROGRESS.md and tests/custom/README.md with actual results.

## Execution order

P0 instrumentation and baseline → P1 admission → P2 adaptive batches → P3 tier/PCIe integration → P4 Codex lifecycle → P5 controller/dashboard → P6 live rollout. Ship small independently verifiable commits. Rebase on current branch head and preserve unrelated changes. The implemented server policy remains experimental until the live acceptance gates pass. No native scheduler, cache format, or protocol change has been made in this implementation pass.
