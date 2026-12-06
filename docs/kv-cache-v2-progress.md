# Smart persistent KV cache V2 — progress

Baseline: 3ba6a1027d3e26a070849ed24a027735aba50bf6; target branch: codex-chatgpt; Qwen4/Flash-Next.
This is a staged implementation, not a completed production rollout.

## Native storage foundation
- Added CPU-only src/flash/kv_disk_v2.h: immutable SHA-256-addressed objects, checksummed manifests, atomic publication, exclusive private directory lock, reference-aware GC, physical-budget preflight, and explicit read leases.
- Added CTest target kv_disk_v2_unit. Standalone local command: `g++ -std=c++20 -O2 -DNDEBUG -Wall -Wextra -Werror -pthread -Isrc tests/kv_disk_v2_unit.cpp -o /tmp/kv_disk_v2_unit && /tmp/kv_disk_v2_unit`. Result: PASS on Linux CPU, including incremental suffix writes, unchanged no-op, shared objects, restart, budget refusal, corruption repair, SIGKILL before and after manifest publication.
- Scope: generic object/manifest backend only. The existing engine still uses its legacy whole-file archive. No GPU or CUDA toolkit was available; native inference, DFlash2, TP2, WSL filesystem and throughput parity are not yet validated. The full baseline suite was not run.

## Next gates
1. Connect native archive segments and recurrent-state references to the V2 writer/reader, preserving existing shape and fingerprint checks; add mode selection and physical capacity accounting.
2. Add explicit completion-triggered capture and a scheduler-owned monotonic 60-second checkpoint request. Active-generation capture must use verified safe accepted boundaries; never call GPU work from the disk thread.
3. Add migration, corruption/refusal and physical-write metrics, dashboard, more exhaustive failure injection and GPU parity/latency tests. Only then make V2 the default.
4. The initial backend rehashes and verifies existing payloads and scans manifests on commit. Optimize stable sealed-object IDs, indexing and bounded I/O before enabling by default. The reader lease currently serializes a restore with a writer transaction. Recovery fails closed on unreadable manifests, rather than risking deletion of reachable data.
