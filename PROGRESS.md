# Qwen4 DFlash2 progress

## Baseline
- Original branch parent: e836bdde4a01b9ba957234b451ad4d9ba0a3a237 (QEngine 1.7.1).
- Existing 27B DFlash2 is compiled into libqengine; Qwen4 uses libqflash_q35 (QE_Q35).
- Reference: https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2 (config commit shown as cb9d9b2).
- Reference SGLang drafter: https://github.com/sgl-project/sglang/blob/c19e9c7d19a873498c4fee1d789596c1a2b6e6f0/python/sglang/srt/models/dflash.py
- Qwen4: H=2048, intermediate=6144, 16 Q/2 KV heads, head dim 128, 5 layers, block=8, 7 proposals, causal sliding window=2048, RoPE theta=1e7, rank=256/top-k=16, mask=248077. Config taps [19,23,27,31,35]. Actual mixed-feature layer indexing must be checked against reference.

## Milestone 1 — isolated CUDA primitives (implemented, not GPU-validated)
- Shared DFlash declarations and source, compiled in a separate q35_dflash namespace for the Q35 library/CLI. No change to 27B dimensions or intended non-causal semantics.
- Q35 generic GQA attention uses eight Q heads per KV head and a causal in-block mask. 27B's specialized four-head MMA kernel is intentionally excluded from Q35; this is a correctness-first fallback, not a speed claim.
- BF16 feature capture primitive accepts already mixed H-wide input. No capture hook is connected yet.
- Added opt-in CUDA smoke test for mask/window/GQA grouping, BF16 tap offsets, token mask and ring invalidation.
- Structural source edits checked with exact anchors; CUDA compiler and GPU unavailable in chat environment. No CMake/CUDA tests executed. No user-visible runtime DFlash2 support yet; MTP is unchanged.

## Milestone 2a — checkpoint metadata preflight (implemented, CPU-tested)
- tools/check_q35_dflash.py verifies the published config and 81 expected BF16 tensors (395,158,784 parameters; 790,317,568 raw weight bytes), contiguous bounds, shape, dtype, names and optional trusted SHA-256 before any GPU allocation. The sliding ring is 5,120 bytes per token plus tags.
- Ran `python -m unittest discover -s tests -p test_q35_dflash_checkpoint.py -v` in the chat CPU runtime: 12 tests passed using sparse synthetic fixtures. Git blob IDs checked against the exact locally tested files.
- Actual RadixArk weight bytes were not downloaded or checked; the schema is derived from its published config and the reference modules and matches the published total. Run the checker against the real download.
- Next: implement the BF16 device loader/isolated forward with safe allocation ownership and then reference tap capture. No live integration yet.

## Milestone 2b — standalone replicated BF16 model (implemented, awaiting CUDA tests)
- Added src/flash/dflash_q35_model.h and .cu: RAII allocation, all 81 BF16 tensors checked and uploaded, existing W16 fragment-packed projections, committed-only feature projection and 2K KV ring, five-layer causal block forward, and greedy full-vocabulary selector given externally computed logits.
- The module takes externally provided target embedding/features/head logits; it is deliberately NOT connected to Worker or the server. No live DFlash2 flag yet.
- Separate device code in Q35 only; no changes to the 27B execution path. Model allocation failure throws and owned buffers are freed; exact runtime OOM and failure handling remain untested.
- Added q35_dflash_forward_probe: runs the real BF16 checkpoint on synthetic embeddings and context, tests finite output, valid proposals, and reset/replay. This is not a reference-parity test.
- Reference caveat: BF16 rounding in RMSNorm, RoPE, convolutions, candidate-selector numerics and tap indexing must be compared to the reference implementation; SGLang reference uses a greedy path through its candidate lattice for greedy requests. Only greedy proposal selection is implemented here.
- No nvcc or GPU in chat environment; no CUDA compilation or forward probe performed. First hardware gate: build and run both probes; then compare actual intermediate features/hidden states to reference.

## Next milestones (in order)
1. Run metadata preflight against actual downloaded checkpoint; compile/test the BF16 loader and isolated forward probe, including reference parity.
2. Compare exact layer tap tensor and indexing with reference (Q35 four-stream HC mix, including deferred writes, D3 and prefill). Hook a bounded BF16 capture buffer into supported path only.
3. Build isolated BF16 forward using target embedding/output head and all 81 tensors. Compare reference intermediate outputs, causal mask, selector semantics (greedy vs lattice), RoPE and full-vocab IDs. Do not assume 27B math identical.
4. Add opt-in single-sequence greedy integration to flash Worker/spec_body and C API; maintain accepted-only draft ring and exact target KV/recurrent rollback. Test zero/partial/full acceptance, EOS, limits, cancellation, cache hits, slot reuse, MTP fallback. Restrict unsupported paths explicitly.
5. TP2 agreement, graphs, normal sampling correctness, prefix/archive/D3 integration and long-context tests; then measured INT8/INT4 and adaptive policy. Preserve existing models.
6. Benchmarks on user's two 3090s; 1,000 t/s is a stretch objective, not a promised outcome.

## Hardware validation commands (Linux with CUDA)
```sh
cmake -B build -G Ninja -DCMAKE_CUDA_ARCHITECTURES=86 -DQE_BUILD_Q35_DFLASH_TESTS=ON
cmake --build build --target q35_dflash_kernels_unit flash_run_q35 qengine
ctest --test-dir build -R '^q35_dflash_kernels_unit$' --output-on-failure
```
Run on the actual GPU and record stdout, CUDA version and device identity. If build fails, fix Milestone 1 before integrating runtime code.

## Checkpoint preflight commands (CPU, Windows or Linux)
```sh
python -m unittest discover -s tests -p test_q35_dflash_checkpoint.py -v
python tools/check_q35_dflash.py /path/to/Qwen4-35B-A3B-Dflash2
```

## Standalone forward probe (Linux with CUDA, real checkpoint required)
```sh
cmake --build build --target q35_dflash_forward_probe
./build/q35_dflash_forward_probe /path/to/Qwen4-35B-A3B-Dflash2/model.safetensors
```
Run CPU checkpoint preflight first. Preserve exact stderr/stdout in PROGRESS.md. Synthetic forward success is necessary but does not establish reference accuracy.
