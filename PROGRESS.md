# Qwen4 DFlash2 progress

## Workstation hardware validation — 2026-12-06

- Started from clean Windows branch `feature/qwen4-dflash2` at `5638634f250907c4e21ed2371789a9a3d62f4b08`. The same commit was exported with `git -C /mnt/c/Server/Qwen/QEngine archive 5638634f250907c4e21ed2371789a9a3d62f4b08 | tar -xf - -C baseline` into `/root/qengine-dflash2-validation` in WSL.
- `../dashboard/.venv/Scripts/python.exe -B tools/check_q35_dflash.py model/Qwen4-35B-A3B-Dflash2` exited 0 on the downloaded file. The checker verified config, names, shapes, contiguous BF16 tensor ranges, and total file length. It reported 81 tensors, 395,158,784 parameters, 790,317,568 weight bytes, 790,326,352 file bytes, and 10,821,888 ring bytes. This invocation used metadata and length checks without the optional trusted digest.
- `wsl -l -v`, `cat /etc/os-release`, `findmnt -t 9p,drvfs`, `wslpath -u Z:/Qwen/QEngine`, and `wslpath -u C:/Server/Qwen/QEngine` identified Ubuntu 24.04.5 LTS on WSL2 and the working path `/mnt/c/Server/Qwen/QEngine`. `/mnt/z/Qwen/QEngine` was absent. Windows `fsutil file queryfileid` reported the same drafter file ID (`0x000000000000000000030000001ac180`) through both Windows paths. Both checkpoint directories were readable in WSL.
- `nvidia-smi --query-gpu=index,name,driver_version,memory.used,memory.total --format=csv` in WSL saw both RTX 3090s with driver 621.47 and 24,576 MiB each. The initial use was 1,441 MiB on GPU 0 and 0 MiB on GPU 1. `nvidia-smi --query-gpu=compute_cap --format=csv` confirmed 8.6 on both. `python3 -B /mnt/c/Server/Qwen/dashboard/qengine_control.py status` returned `stopped` during environment inspection.
- WSL had GCC 13.3.0 but no CUDA toolkit, CMake or Ninja on PATH. Under the isolated validation directory, installed CMake 3.31.10 and Ninja wheel 1.11.1.4 in `tools` with pip and extracted SHA-256-verified NVIDIA CUDA 13.1.2 redistributables to `cuda`. NVCC reports 13.1.115 and CUDA runtime is 13.1.80. The first compiler identification failed for missing `crt/host_config.h`. Adding the CUDA CRT and NVVM redistributables and local `cuda/lib64 -> lib` link fixed compiler identification. The build also required the separate CUDA profiler API package for `cuda_profiler_api.h`.
- `../dashboard/.venv/Scripts/python.exe -B -m unittest discover -s tests -p 'test_q35_dflash_*.py' -v` passed 25 tests in 32.319 s. For each `check` in `verify candidates precision window`, ran `g++ -std=c++20 -O2 -Wall -Wextra -Werror -pedantic -Ibaseline/src "baseline/tests/q35_dflash_${check}_unit.cpp" -o "cpu/$check"` then `"cpu/$check"` in WSL. All passed with 302, 211, 20 and 118 cases respectively.
- With only the local tools, local CUDA, Linux system and WSL GPU directories on PATH, ran `cmake -S baseline -B build-sm86 -G Ninja -DCMAKE_CUDA_ARCHITECTURES=86 -DQE_BUILD_Q35_DFLASH_TESTS=ON -DQE_GIT_HASH=5638634 -DCMAKE_LIBRARY_PATH=/usr/lib/wsl/lib -DCUDA_cublas_LIBRARY=/opt/qengine-1.6.2/vision-venv/lib/python3.12/site-packages/nvidia/cu13/lib/libcublas.so.13`. Configure and generation passed. The first build reported the missing profiler header when compiling `flash_main.cpp`. Installed the verified profiler redistributable in the isolated CUDA tree and retried. The cuBLAS path is for CMake's unrelated GLM target declaration. The Q35 targets do not link it.
- Tokenized three prompt fixtures with `tools/bin/python`, `tokenizers==0.23.3` and the actual target `tokenizer.json`. The resulting `count.ids`, `code.ids` and `eos.ids` in the isolated WSL validation directory contain 20, 28 and 13 vocabulary IDs respectively. The target generation config lists EOS IDs 248046 and 248044, matching the diagnostic stop predicate.
- `cmake --build build-sm86 --parallel 8 --target qflash_q35 flash_run_q35 q35_dflash_kernels_unit q35_dflash_forward_probe q35_dflash_verify_unit q35_dflash_candidates_unit q35_dflash_precision_unit q35_dflash_window_unit` completed successfully after adding the profiler header. Logs are under `/root/qengine-dflash2-validation` (`build-sm86.log`, `rebuild-sm86.log`).
- Before GPU runs, `python3 -B /mnt/c/Server/Qwen/dashboard/qengine_control.py status` reported `stopped`. The initial `ctest --test-dir build-sm86 -R '^q35_dflash_.*_unit$' --output-on-failure -V` passed four CPU suites but failed to load `libcudart.so.13` for the GPU suite. With `LD_LIBRARY_PATH="$PWD/cuda/lib:/usr/lib/wsl/lib"`, the GPU test still faulted. A debug build with a signal backtrace localized the fault to a CPU write to managed memory after launching the tap kernel. Moved the seed initialization before the launch and ran `cmake --build build-sm86 --target q35_dflash_kernels_unit` and the same CTest command. All 5 suites passed in 0.61 s, including the CUDA causal GQA, window, tap offsets, mask tokens and ring invalidation assertions.
- `build-sm86/q35_dflash_forward_probe /mnt/c/Server/Qwen/QEngine/model/Qwen4-35B-A3B-Dflash2/model.safetensors bf16` passed on GPU 0. Reported 790,317,568 weight bytes and 804,545,496 total drafter allocation bytes, finite final outputs (energy 55,403.265625), valid proposal IDs `42 1010 1199 479 1072 1059 541 932`, and byte-identical hidden rows and tokens on reset/replay. Samples from `nvidia-smi --query-gpu=timestamp,index,memory.used --format=csv,noheader --loop-ms=50` in `bf16-vram.csv` showed GPU 0 at 1,292 MiB initially and 2,451 MiB sampled peak for the whole probe, including load scratch and runtime overhead.
- Built a temporary instrumented copy with `cuda/bin/nvcc -std=c++20 -arch=sm_86 -Ibaseline/src -Lbuild-sm86 -lqflash_q35 -Xlinker -rpath -Xlinker "$PWD/build-sm86" probe-hidden.cu -o probe-hidden`. The first version faulted because its host writes followed an asynchronous reset of managed fixture state. Added synchronization after reset. `./probe-hidden /mnt/c/Server/Qwen/QEngine/model/Qwen4-35B-A3B-Dflash2/model.safetensors bf16` confirmed byte-identical final hidden rows for a 2,067-row incremental wrap versus direct construction of the last 2,048 rows. `/opt/qengine-1.7.1/vision-venv/bin/python reference-probe.py` compared 7×2,048 BF16 outputs against a local PyTorch CPU oracle derived from the pinned SGLang architecture. Relative L2 was 0.02875, max absolute difference 0.75 and per-row cosine 0.99957–0.99984. This measures approximate standalone agreement with synthetic inputs. Intermediate activations, fused SGLang runtime outputs and real target taps were not yet compared.
- With `target=/mnt/c/Server/Qwen/QEngine/model/Qwen4-35B-A3B-INT4-DenseINT8-QEngine` and `draft=/mnt/c/Server/Qwen/QEngine/model/Qwen4-35B-A3B-Dflash2/model.safetensors`, ran `FLASH_PAR=tp FLASH_CP=0 FLASH_GRAPH=0 stdbuf -oL -eL build-sm86/flash_run_q35 --model "$target" --dev 0,1 --ctx 8192 --ids @count.ids --gen 64 --k 0 --dflash2-probe "$draft" --dflash2-taps count.taps --dflash2-head bf16 --dflash2-precision bf16`. Exit 0, identical 64/64 greedy tokens and per-forward rank agreement. Accepted 50 of 84 proposals (13 steps, 4.846 emitted tokens/step after the first token; 59.52% acceptance). Decode was 1.830 s baseline and 0.548 s DFlash2 (0.042 s draft, 0.501 s verify, 0.005 s context), about 34.4 versus 115.0 committed tokens/s for the 63 timed output tokens. This is one eager diagnostic against target-only, with no prompt prefill in the timing. The diagnostic allocated 1.829 GB for drafter, scratch and BF16 head before target load. Both ranks loaded all expert groups on-device. WSL had no GPU peer access and used host-staged collectives. Logs and raw prompt taps with their JSON manifest remain in the validation directory.
- Repeated the same TP2 command without tap export for `--ids @eos.ids --gen 128` and `--ids @code.ids --gen 10`. EOS matched 21/21 tokens on both paths with final ID 248046 (15/42 drafts accepted, 0.739 s target and 0.341 s DFlash2). The code prompt matched 10/10 and stopped at the requested cap (7/14 drafts accepted, 0.293 s target and 0.133 s DFlash2).
- Checked the real `count.taps` export with local PyTorch. All 204,800 BF16 values were finite. The 409,600 bytes and IDs matched the manifest, including capture layers [20,24,28,32,36]. Per-tap RMS was [0.55832, 0.45995, 0.62141, 0.60709, 0.77215]. The model card identifies the separate `radixark/sglang-day0-qwen4` serving fork at `e5465283` for target capture. The GitHub commit API returned HTTP 404 from this environment, so exact comparison with that target runtime remains open.

## Qwen4 workstation launcher

- Added `model/Stop-QwenServer.bat` using the existing controller's managed stop action. The controller verifies process ownership and waits for QEngine to exit. Windows controller status initially reported `running`. QEngine went offline before the batch test. Running `QEngine\model\Stop-QwenServer.bat` then reported `stopped` and exited 0, verifying the already-stopped case. Live shutdown remains untested.
- Added `model/Start-QwenServer.bat` and its PowerShell companion. They use the installed QEngine 1.7.1 controller with one slot and a 262,144-token context. On first startup the launcher links the checkpoint's old location to its directory under `QEngine/model`.
- Ran `QEngine\model\Start-QwenServer.bat` from the workstation root for a cold start and a warm rerun. Both returned 0. Windows verified the Qwen API on port 18080, Observatory on 18761, and the Responses adapter on 18486. QEngine's monitoring page on port 9393 returned HTTP 200.
- Posted a low-effort prompt via `Invoke-RestMethod` to `http://127.0.0.1:18486/v1/responses`. It returned status `completed` and exact text `QWEN_READY`. QEngine logged accepted MTP draft tokens.
- Codex CLI 0.173.0 smoke test: `codex exec --ephemeral -C C:/Server/Qwen/QEngine -m qwen4-35b-a3b-qengine -c model_provider=qwen_local -c 'model_providers.qwen_local={name="Qwen Local",base_url="http://127.0.0.1:18486/v1",wire_api="responses"}' -c model_reasoning_effort=low 'Reply with exactly CODEX_QWEN_READY. Do not use tools.'` returned `CODEX_QWEN_READY` and exit 0. The adapter responded 404 to the CLI model-catalog discovery request, so the CLI used fallback model metadata.
- Qwen4 DFlash2 serving is pending. The branch exposes the isolated `--dflash2-probe`; QEngine 1.7.1 serves DFlash2 through its Qwen3.8-27B engine.

- Observatory and the WSL controller support 1–32 sequence slots. The batch launcher delegates to its PowerShell companion, which invokes the sibling dashboard's Python environment and `dashboard/qengine_startup.py` to load saved Observatory settings for the next start.
- Previously recorded validation, recovered from the backup patch. `dashboard/.venv/Scripts/python.exe -B -m unittest discover -s dashboard/tests` passed 38 tests. The WSL controller rejected `start 32768 33` with exit 2, and the reloaded dashboard's `GET /api/qwen/settings` advertised a maximum of 32. A test instance started with temporary settings of two slots and a 32,768-token context. QEngine 1.7.1 logged `FLASH_MAX_SEQS=2` and `GET /props` returned `total_slots: 2`. The stop batch stopped that instance, and the live dashboard still reported the original saved settings.

## Repository recovery validation

- `git apply --reverse --check --include=model/Start-QwenServer.ps1 C:/Users/Dillon/AppData/Local/Temp/qengine-rebase-20261206-013120.patch` and `git diff --exit-code 'stash@{0}' -- model/Start-QwenServer.ps1` both exited 0. The saved-settings launcher matches both backups. The PowerShell AST parser (`[System.Management.Automation.Language.Parser]::ParseFile`) reported zero syntax errors.
- From the repository root, `../dashboard/.venv/Scripts/python.exe -B -m unittest discover -s ../dashboard/tests` passed 38 tests in 0.873 s, including a mocked check that the startup helper forwards saved settings. `../dashboard/.venv/Scripts/python.exe -B -m unittest discover -s tests -p 'test_q35_dflash_*.py' -v` passed 25 tests in 31.561 s using CPU fixtures and mocks.
- The dashboard lives beside this checkout. Reading `dashboard/qengine_startup.py` under the repository root failed. The launcher resolves the sibling copy, which exists along with its virtual environment. Source review confirmed that the startup helper, status check and stop batch use the same managed WSL controller. Live startup, shutdown and GPU inference were outside this recovery and were not run.
- `git diff --check` and `git diff --cached --check` passed. Both downloaded model directories remained untouched. Root-anchored Git ignore rules now cover both directory trees, including temporary and partial files. Only `.gitignore`, `PROGRESS.md` and `model/Start-QwenServer.ps1` were staged for recovery. The stash, backup branch and patch were retained.
- Recovery commit `d5c7777df29ee231acfd084e12ba4731f6a03fce` was pushed to `origin/feature/qwen4-dflash2` without force. `git ls-remote --exit-code origin refs/heads/feature/qwen4-dflash2` matched local `HEAD` immediately after the push, and the working tree was clean. This documentation follow-up records that verification.
- Next development step, after the drafter download completes: run `../dashboard/.venv/Scripts/python.exe -B tools/check_q35_dflash.py model/Qwen4-35B-A3B-Dflash2` against the real checkpoint. Then build and validate the BF16 loader and isolated forward probe on Linux/CUDA 13.1 before testing reference parity.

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

## Milestone 3a — target capture and greedy commit rule (implemented; CPU rule tested)
- Q35 Worker can arm a caller-owned bounded device buffer, capture five BF16 mixed attention inputs in the eager trunk immediately after hc_read(L.hca, ...), and disarm with a completeness check. No allocation or tap runs in ordinary inference. Capture forces an eager forward; the diagnostic caller must keep all participating TP ranks eager.
- Default offset=1 follows the independent vLLM Qwen4 DFlash2 tap patch: checkpoint IDs [19,23,27,31,35] map to pre-attention layers [20,24,28,32,36]. Explicit offset=0 supports reference comparison. Exact QEngine-vs-reference activation parity remains untested.
- Added a standalone CPU acceptance rule: anchor is already emitted; accept only matching prefix; emit first mismatch/bonus; commit exactly the consumed input rows; stop at EOS or output budget. Rejected input features cannot enter the committed draft ring if the caller uses this rule.
- Actually compiled and ran `g++ -std=c++20 -Wall -Wextra -Werror -pedantic -Isrc tests/q35_dflash_verify_unit.cpp -o /tmp/q35_dflash_verify_unit && /tmp/q35_dflash_verify_unit` in chat runtime: 302 cases passed. Exact uploaded blob hashes verified against tested local files. CUDA capture is not compiled or hardware-tested.
- Next: wire this to a deliberately isolated greedy CLI probe with real target embedding and head, host-side acceptance, baseline comparison and optional activation export. No normal serving changes.

## Milestone 3b — real-target greedy DFlash2 diagnostic (implemented; awaiting hardware)
- Added TargetProbe (src/flash/dflash_q35_probe.h/.cu). Uses actual BF16 embedding and full BF16 lm_head from the Q35 checkpoint in vocabulary order, eight anchor/mask embeddings, existing standalone BF16 drafter, and target-verified proposals. Head packing is tiled to bound load scratch. Persistent allocations precede target workers' memory planning. The extra full head is diagnostic, not the optimized production path.
- flash_run_q35 --dflash2-probe FILE runs an ordinary eager greedy baseline and a second DFlash2 greedy sequence using the same target/weights/prompt chunks. Supports one card or two distinct cards in plain TP, prompt <=8192, output 2..512; no D3, MTP, sampling, steering, other debug paths or CUDA graphs. The drafter lives on rank 0, while both target workers verify identical input rows.
- Applies tested greedy_commit rule, defers target recurrent-state commit to next forward, appends only consumed target input features to draft KV ring, maintains exact host n-gram history, emits correction/bonus and stops at EOS or budget. Compares complete generated token sequence and reports first mismatch; nonzero exit on failure. Logs proposals, accepted tokens, timing by stage. No performance claim.
- Added per-forward TP rank agreement check in the diagnostic only. Every rank's target predictions must match rank 0 before the host accepts or commits any draft rows. This check is implemented but not GPU-tested.
- Optional --dflash2-taps FILE exports prompt BF16 [tokens,5,2048] plus JSON manifest (token IDs and zero-based tap layers), enabling numerical comparison with the reference. Default offset 1, explicit offset 0 for A/B. No user data is sent or committed.
- Review gates: CUDA build and actual checkpoint preflight/standalone probe; verify actual Qwen4 prompt capture vs reference, run TP1/TP2 probe, inspect EOS/partial acceptance and compare outputs. The strict token parity gate can fail for shape-dependent target numerics even when the accept logic is sound; investigate rather than relaxing it silently. The full-vocab BF16 head/replicated draft precision is deliberately expensive.
- No CUDA toolkit/GPU available here. CPU acceptance rule previously passed 302 cases, but neither CUDA adapter nor target-probe runtime compiled or executed. Normal server remains unchanged.

## Milestone 4a — distributed draft-head candidate merge (CPU tested)
- Added a CUDA-independent vocabulary partition validator and top-k merge of rank-local candidate buffers. Correctly remaps local row IDs, handles sentinel scores, rejects duplicate/invalid candidates, and sorts ties by global ID.
- Actual chat CPU run: g++ -std=c++20 -Wall -Wextra -Werror -pedantic -Isrc tests/q35_dflash_candidates_unit.cpp -o /tmp/q35_dflash_candidates_unit && /tmp/q35_dflash_candidates_unit. 211 cases passed, including 200 randomized TP1/TP2 merges against full-vocabulary CPU oracle and invalid-input cases. Exact tested blob hashes verified on upload.
- This oracle is groundwork for reusing existing Q35 output head shards, avoiding a duplicate full BF16 head. It does not yet change GPU execution. Production GPU-native candidate gather remains a later optimization.

## Milestone 4b — reuse target vocabulary shards (implemented; CUDA pending)
- Added --dflash2-head reuse (default bf16 preserves reference diagnostic). Rank 0 still drafts the hidden block, but each target GPU scores those rows with its existing full-vocabulary slice: INT4 screen + BF16 rescore when loaded, otherwise INT8. No duplicate full BF16 head or full-logits buffer in reuse mode; theoretical allocation avoided is 1,017,118,720 bytes of packed head + 6,952,960 bytes of full logits minus 896 bytes of merged-pair scratch. No new persistent per-worker head weights. Compare allocation logs on hardware.
- Rank-local top-64 pairs use the actual vocabulary maps (validated once). Host merges global top-16; the new selector interface accepts premerged candidate pairs on device. The CPU bridge still transfers hidden rows and candidate lists through host RAM and synchronizes. It is not the final GPU-native TP gather and it does not guarantee the same proposals as the full BF16 head (screening, quantization and rounding can change candidate sets). Target verification remains unchanged.
- Candidate merge CPU oracle: 211 passing cases in milestone 4a. Reused-head CUDA wiring not compiled or run. Run the exact same prompt with --dflash2-head bf16 and --dflash2-head reuse; both must pass independent greedy parity and record acceptance/latency, allocations and any numerical differences. Default and serving paths remain unchanged.

## Milestone 4c — mixed INT8 drafter projections (implemented; CUDA pending)
- Added --dflash2-precision int8 (default bf16) and optional precision argument to q35_dflash_forward_probe. Reuses the existing QEngine W8 group-128 quantizer and packed GEMV implementation, converting the downloaded BF16 checkpoint at load without producing or redistributing a new checkpoint.
- Quantizes context FC, Q/K/V/O and MLP gate/up/down. Keeps dynamic-convolution projections, base kernels, norms, selector projection and both codebooks in BF16. Activations and draft KV are unchanged. Target-model weights, head verifier, acceptance and rollback semantics are unchanged.
- Raw persistent drafter weights: BF16 790,317,568 bytes; mixed INT8/BF16 537,430,528 bytes including BF16 group scales, saving 252,887,040 bytes (32.0%). Separate allocation, scratch and KV costs remain; the constructor checks actual weight allocations against this accounting.
- Compiled/ran CPU precision unit test: g++ -std=c++20 -Wall -Wextra -Werror -pedantic -Isrc tests/q35_dflash_precision_unit.cpp -o /tmp/q35_dflash_precision_unit && /tmp/q35_dflash_precision_unit. 20 cases passed; exact local-tested blob hashes verified. The quantization kernel, CUDA forward and actual acceptance impact have not been run.
- Hardware A/B: first BF16 exact-head probe, then reused-head BF16, then reused-head INT8; all compare against target greedy baseline. Check accepted draft ratio, time per stage, actual allocated bytes and total verified output throughput. Do not assume 32% less weight memory translates to 32% speedup; INT8 may reduce acceptance.

## Milestone 4d — bounded prompt-tail context projection (implemented; CUDA pending)
- Target still consumes every prompt token with identical target chunking. Initial draft ring now materializes only the last 2048 committed prompt rows, preserving absolute target positions and handling a partial first overlapping capture chunk. Early chunks skip activation capture unless a complete reference dump is requested; reference dumps still retain every prompt row.
- Independent CPU window tests compiled and run: g++ -std=c++20 -O2 -Wall -Wextra -Werror -pedantic -Isrc tests/q35_dflash_window_unit.cpp -o /tmp/q35_dflash_window_unit && /tmp/q35_dflash_window_unit. 118 cases passed, covering 1..1,048,576 positions, multiple chunk sizes, continuity and invalid inputs. Exact tested blobs verified.
- Actual diagnostic prompt cap remains 8192; 1M is a CPU geometry test, not a GPU support claim. At an 8192-token prompt, draft context projection skips 6144/8192 rows (75%); target prefill is unchanged, and CUDA speedup and ring equivalence still require testing. Test prompts around 2048 and a non-aligned tail boundary, with and without full tap export.

## Milestone 5a — experimental native single-sequence serving (implemented, CUDA pending)
- libqflash_q35 now links the existing Q35 adapter. Explicit QE_DRAFTER=dflash2 loads it before target KV/expert planning, with QE_DFLASH pointing at the local model.safetensors, QE_DF_PRECISION=bf16|int8, QE_DF_HEAD=bf16|reuse, QE_DF_K=1..7. MTP remains the normal default. A requested drafter that cannot initialize refuses startup.
- Native guards require one/two distinct GPUs, plain TP, one slot, no graphs or host/disk archive. Native MTP depth is zero in DFlash2 mode; the independent draft depth is df_k. Startup exports qe_q35_dflash_active and separate two-counter qe_q35_dflash_stats.
- Plain target prefill now supports mixed hidden-state captures with bounded PFM-sized buffers. Draft context captures and projects the final 2048 rows; target sees every token. Starts never reuse old target/draft prefixes. Single and batch-of-one decode dispatch to a dedicated host-driven DFlash2 verifier, preserving target deferred recurrence and accepted-only draft history. Rank agreement, length/EOS limits, request faults, release, and trim are explicit.
- Initial support is greedy text. Sampling, penalties, image input, steering, grammar/forced-close and token bans turn speculation off for the affected reply, using the original target-only head, not fake DFlash2 or MTP. No cache/parking/graph support yet. Existing model paths guarded by QE_Q35 and explicit selection.
- No CUDA build or GPU validation has been done. Native interface is not yet a complete launcher: Python profile/env validation, preflight, stale-library refusal and metrics display follow. Verify source/compile and runtime before relying on this path.

## Milestone 5b — Python/API and launcher configuration (CPU config tests passed; CUDA pending)
- Added server/q35_dflash_serving.py. On an explicit Q35 DFlash2 start, validates local RadixArk config and safetensors metadata, rejects missing/invalid checkpoint or replica settings, sets one plain TP slot, disables graphs/lookahead-by-path and conversation cache/archive, and separates QE_DF_K from the existing Python MTP/grammar draft count. Defaults to greedy only when the launcher has not specified temperature. Existing MTP and other models remain unchanged.
- Engine wrapper requires the native activation and statistics symbols before creating the requested engine, then checks the active mode. A stale libqflash_q35.so cannot silently run MTP. Dockerfile includes the checkpoint validator; Compose passes through explicit model/drafter settings. Stats report DFlash2 counts separately from MTP and lookup, preserving the original native five-counter ABI.
- Actual CPU run: python -m unittest discover -s tests -p test_q35_dflash_serving.py -v: 13 tests passed with mocked checkpoint preflight. Exact tested file blob hashes verified. Real checkpoint metadata, CUDA compile, HTTP generation and TP2 GPU parity remain pending.
- Native proposal path now uses the nested driver gate and terminates like the ordinary batch path when even one target row cannot fit.
- Launchers must rebuild this branch's library/container; merely pulling Python files is not sufficient. Both launchers can share target model files; stop one before launching the other on the same GPUs.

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

## Real-target probe commands (Linux / CUDA 13.1)
```sh
cmake -B build -G Ninja -DCMAKE_CUDA_ARCHITECTURES=86 -DQE_BUILD_Q35_DFLASH_TESTS=ON
cmake --build build --target q35_dflash_verify_unit q35_dflash_kernels_unit q35_dflash_forward_probe flash_run_q35
ctest --test-dir build -R '^q35_dflash_(verify|kernels)_unit$' --output-on-failure
python tools/check_q35_dflash.py /path/to/drafter
./build/q35_dflash_forward_probe /path/to/drafter/model.safetensors
FLASH_PAR=tp FLASH_CP=0 ./build/flash_run_q35 --model /path/to/qengine-q35 --dev 0,1 --ctx 8192 --ids @/path/to/prompt-ids.txt --gen 64 --k 0 --dflash2-probe /path/to/drafter/model.safetensors --dflash2-taps /tmp/q35-taps.bin
```
The IDs file contains comma-separated token IDs from the actual target tokenizer. Repeat with --dev 0 and --dflash2-tap-offset 0 where useful. Stop the existing inference process before launching a separate GPU probe. Do not enable in normal serving until reference and hardware gates pass.

## Additional Stage 4 tests (after baseline CUDA gates)
```sh
cmake --build build --target q35_dflash_precision_unit q35_dflash_candidates_unit q35_dflash_forward_probe flash_run_q35
ctest --test-dir build -R '^q35_dflash_(precision|candidates)_unit$' --output-on-failure
./build/q35_dflash_forward_probe /path/to/drafter/model.safetensors int8
# Append these flags to the same real-target probe command, independently:
# --dflash2-head reuse --dflash2-precision bf16
# --dflash2-head reuse --dflash2-precision int8
```
