# Qwen4 DFlash2 hardware validation handoff

## Work split

ChatGPT owns diagnosis and implementation. Codex runs checkpoint, build, GPU and API checks on the workstation and appends the exact commands, results and failures to this file. Keep work on `feature/qwen4-dflash2`. Read `AGENTS.md`, `PROGRESS.md` and `docs/qwen4-dflash2-serving.md` before proposing changes.

## Current gate

**BF16 DFlash2 has served real requests on both RTX 3090s. Reproducible greedy target prefill is still open.** The test servers were shut down. Keep optimisation benchmarking and the managed DFlash2 launcher gated on the remaining correctness check.

- The committed implementation under test is `5e7cc720b197416b6f1b94756f920be0857a1b12`, pushed to `origin/feature/qwen4-dflash2`. It opts DFlash2 into existing deterministic target reductions, checks TP rank agreement on prefill, and gives the CLI probe the same single-sequence prefill entry point as serving. MTP and the other model paths retain their existing defaults.
- Native BF16 API tests confirmed `parallel.drafter=dflash2`, depth 7 and 234 accepted of 381 proposed tokens across nine requests. The code request accepted 75/123 on each retry. EOS, a 7-token output cap, repeated multi-turn requests, temperature 0.7 fallback with no draft proposals, and streaming cancellation with a 60 ms slot release all passed. These results describe the tested configuration and run.
- In one loaded BF16 DFlash2 engine with the normal auto-sized KV pool, using a one-token step budget to suppress proposals and a full remaining budget to enable them matched **96/96 code tokens** (75/140 proposals accepted) and **25/25 tokens through EOS** (20/35 accepted).
- A separate `QE_DRAFTER=none` load differed on the same raw prompts, including with `FLASH_PFB=0` and deterministic reductions. A 1,870,000,000-byte GPU 0 reservation moved its KV pool from 1,500 to 1,199 periods, close to DFlash2's 1,198. The reserved target matched the DFlash2 engine through EOS and for the first 86 of 96 code tokens. This experiment also changed CUDA module initialisation timing, so it does not establish memory pressure as the cause.
- With `FLASH_KV_AUTO=0`, the same loaded DFlash2 engine returned token **15893** on the first code prefill and **760** on the next prefill of the identical 42 IDs after release. Both tokens were returned before any draft proposal. The independently loaded ordinary target also returned 760. EOS matched 17/17. This localises the earliest observed discrepancy to target prefill or its initial state and leaves the cause open.
- The standalone BF16 drafter loaded all 81 verified tensors, produced finite checked intermediates and valid IDs, replayed byte-identically after reset, and matched incremental wrapped-ring construction to a direct window tail. A local PyTorch oracle derived from pinned SGLang source differed by 2.88% relative L2 on the synthetic fixture. Varying BF16 rounding placement reduced this to 1.12%. Exact upstream target tap parity remains unmeasured.
- The initial TP2 CLI corpus matched 118/118 greedy tokens, including EOS, output limits and a 2,105-token prompt that used the final 2,048 draft-context rows. The later 42-token near-tie repro failed at output index 45 under the original reductions. It matched 96/96 BF16 tokens with the committed deterministic path. The failure across separately loaded or repeated prefills is still open.
- The INT8 standalone smoke test passed. BF16 and INT8 with head reuse each matched 64/64 tokens on the TP2 count CLI prompt and accepted 50/84. Native API head reuse differed from BF16/full-head under the original reductions. Optimised serving parity and the matched MTP benchmark are incomplete.

## Workstation and test commands

- Windows checkout `Z:\Qwen\QEngine`. The same files are visible inside Ubuntu 24.04 WSL2 at `/mnt/c/Server/Qwen/QEngine`. There is no `/mnt/z/Qwen/QEngine` mount. Both RTX 3090s are SM86 and visible in WSL with NVIDIA driver 621.47. TP2 uses pinned-host collectives because peer access is unavailable.
- Isolated toolchain and artifacts live in `/root/qengine-dflash2-validation`. CMake 3.31.10, Ninja and NVCC 13.1.115 are local to this directory. `baseline` is the source snapshot with changes copied from the checkout. `build-sm86` contains the tested binaries. Sync the files under test or export the intended commit into a fresh source directory before rebuilding. The installed QEngine 1.7.1 remains separate.
- From the Windows checkout, `../dashboard/.venv/Scripts/python.exe -B tools/check_q35_dflash.py model/Qwen4-35B-A3B-Dflash2 --sha256 50dd263ecee4e8e8ec26c1a7c3d3b9630450305483c35cad2f4b60cb7ad3dc9d` passed. The downloaded BF16 checkpoint is 790,326,352 bytes and matches the publisher's digest. The target directory is `model/Qwen4-35B-A3B-INT4-DenseINT8-QEngine`.
- From the isolated WSL directory, the following environment and commands reproduce the build and native unit checks. Before any GPU test, run `python3 -B /mnt/c/Server/Qwen/dashboard/qengine_control.py status` and `nvidia-smi --query-compute-apps=pid,process_name --format=csv`. Run one engine at a time.

```bash
export PATH="$PWD/tools/bin:$PWD/cuda/bin:/usr/bin:/bin:/usr/lib/wsl/lib"
export LD_LIBRARY_PATH="$PWD/cuda/lib:/usr/lib/wsl/lib"
cmake -S baseline -B build-sm86 -G Ninja -DCMAKE_CUDA_ARCHITECTURES=86 \
  -DQE_BUILD_Q35_DFLASH_TESTS=ON -DQE_GIT_HASH=5e7cc72 \
  -DCMAKE_LIBRARY_PATH=/usr/lib/wsl/lib \
  -DCUDA_cublas_LIBRARY=/opt/qengine-1.6.2/vision-venv/lib/python3.12/site-packages/nvidia/cu13/lib/libcublas.so.13
cmake --build build-sm86 --parallel 6 --target qflash_q35 flash_run_q35 \
  q35_dflash_kernels_unit q35_dflash_forward_probe q35_dflash_verify_unit \
  q35_dflash_candidates_unit q35_dflash_precision_unit q35_dflash_window_unit
ctest --test-dir build-sm86 -R '^q35_dflash_.*_unit$' --output-on-failure
```

All eight targets built. All five CTest suites passed and the Windows Python discovery command `../dashboard/.venv/Scripts/python.exe -B -m unittest discover -s tests -p 'test_q35_dflash_*.py' -v` passed 25 tests.

## Reproducer and artifacts

- `native-code-parity.py` in the WSL validation directory renders the code and EOS requests using the actual server template and target tokenizer. Run it against a single loaded engine on TP2. `api-code.ids` is the exact 42-token code input.
- The raw harness uses `FLASH_PAR=tp FLASH_MAX_SEQS=1 FLASH_GRAPH=0 FLASH_KV_ARCHIVE_GB=0 FLASH_PREFIX_GB=0 FLASH_LOOKUP=0 FLASH_NGRAM_PIN=0 FLASH_ATTN_CHUNK=1 FLASH_DETERMINISTIC=1 FLASH_PFB=0 FLASH_MOE_DN_FX=1 FLASH_ATTN_DEC=1 QE_P2P=0`. Set `QE_DRAFTER=dflash2 QE_DF_HEAD=bf16 QE_DF_PRECISION=bf16 QE_DF_K=7` and `QE_DFLASH` to the real `model.safetensors` for the DFlash2 case. Use `QE_DRAFTER=none` for the ordinary case. `FLASH_KV_AUTO=0` reproduces the fixed-pool trial. Set `PYTHONPATH="$PWD/baseline/server:/opt/qengine-1.7.1/opt/venv/lib/python3.12/site-packages"`, then run `/opt/qengine-1.7.1/vision-venv/bin/python3 -B -u native-code-parity.py dflash2` or the same command with `none`.
- `native-code-parity.log`, `native-none-parity.log`, `native-reserve-parity.log`, `native-fixed-dflash2.log` and `native-fixed-none.log` carry the exact raw results. `auto-pool-fixtures/` preserves the original ID files. `run-api-probe.sh` and `api-probe.py` are local API fixtures. Use a distinct `VALIDATION_SUFFIX` to preserve earlier logs and JSON results. API fixtures listen on ports 18180/19393 and shut down their own server afterward.
- An **unvalidated launcher draft** is copied to `/root/qengine-dflash2-validation/launcher-draft`. It is outside Git and outside the active launcher path. The existing MTP launcher, managed stop script and Observatory settings remain available.

## Next implementation gate

Reproduce the first-token mismatch with identical prompt IDs after release and reset, before drafting. Compare per-layer prefill residuals across the first diverging pair, then trace the first differing stage through target slot state, prefill scratch, and TP communication. Confirm a fix with repeated prefills, exact ordinary-versus-speculative IDs in one loaded engine and an independently loaded ordinary target with the same arithmetic. Then rerun the real-target corpus and API checks before native reuse/INT8 testing, the matched MTP benchmark and launcher validation.

## Codex test reports

Append one entry per test round. Record the source commit and any local diff, exact invocation and environment, output or log path, and which gate passed or remains open.

### 2026-12-06 — instrumented repeat-prefill trace

- Tested `5e7cc72` with the raw BF16 environment above, `FLASH_KV_AUTO=0`, and `FLASH_BDUMP="$PWD/dump-study/trace"`. Ran `/opt/qengine-1.7.1/vision-venv/bin/python3 -B -u native-prefill-trace.py dflash2 2>&1 | tee prefill-trace.log` from the validation directory. The fixture prefilled the same 42 IDs four times. It generated 96 one-row tokens after the first prefill before releasing the slot. Each later trial released the slot immediately after prefill.
- All four prefills returned token 760 with zero reused tokens. For each rank, compared SHA-256 hashes of the 80 consecutive residual segments in `trace.r{rank}.s0`, `s96`, `s97` and `s98`. Each segment covers 42 × 8,192 FP32 values. Every corresponding segment matched byte for byte within its rank.
- This trace did not reproduce the earlier first-token mismatch. `FLASH_BDUMP` synchronises the work stream and flushes pending state at each dump site, so it can perturb the behaviour under investigation. A lower-overhead trace that preserves the launch schedule is the next distinguishing test. The independent-load parity and uninstrumented repeat-prefill gates are still open.
- After the trace, the managed controller reported `stopped` and `nvidia-smi --query-compute-apps=pid,process_name --format=csv` listed no compute processes.


### ChatGPT implementation — read-only target prefill fingerprints

The latest successful BDUMP trace does not resolve the gate: BDUMP calls flush_y and synchronizes the work stream twice per layer. The 42-row failing prompt uses the host-staged tensor-parallel path. In particular, the current LL16 code documents an assumption that aligned 16-byte PCIe loads/stores are single transactions. This is a concrete transport hypothesis to test on WSL, **not a demonstrated root cause**. Neither the drafter acceptance loop nor BF16 versus INT8 precision can explain an incorrect token before any draft proposal.

New opt-in Q35 trace: FLASH_Q35_PFTRACE=<file prefix>. For fresh plain greedy prefills of 1..64 rows, enqueue read-only indexed fingerprints on the existing worker stream. Never flush a residual or synchronize at a layer boundary. A single bounded D2H transfer is queued before the prefill's existing final synchronization. Host combines block digests and writes prefix.r<rank>.s<sample>.tsv. Scratch is 65,536 bytes per rank on device and the same in pinned host memory, allocated at startup; no weight, target-state, or math changes. The trace still adds GPU kernels and can perturb a race. Matching fingerprints are evidence, not a bitwise equality proof.

- Default FLASH_Q35_PFTRACE_LAYER=-1: prompt IDs, position/commit, PLE inputs, embedding, logical residuals after every attention and MoE, final residual/head input, local/global head-pair and output-token fingerprints. A logical residual includes the pending HC update computed read-only, rather than applying it to the real buffer.
- FLASH_Q35_PFTRACE_LAYER=0..39: restrict per-layer capture to that layer and include its initial recurrence/conv/PLE/index-tail state (when present), mixed inputs, injection weights, local mixer/MoE partials, reduced values and routing. Global input/head records remain.
- FLASH_Q35_PFTRACE_ROWS=42: filter to the exact short reproducer. Default 0 means every fresh prefill up to 64 rows.
- FLASH_Q35_PFTRACE_SITE=head_input (or another exact site name): optional one-site filter, for minimal perturbation if the full trace suppresses the mismatch.
- Requires plain TP and FLASH_GRAPH=0; do not combine with BDUMP, DBGHASH or NF_LAYERS. Set FLASH_PFB=0 for comparable ordinary-target prefills. Sampling, grammar, active bans and steering are outside this trace. It is not used in decode, batched prefill or long-context prefill.

CPU trace-format/digest tests: compiled with g++ -std=c++20 -O2 -Wall -Wextra -Werror -pedantic, 95 checks passed. Exact tested CPU source blob IDs verified. The existing Q35 CUDA primitive test now includes a GPU digest/oracle and nonmutation check; CUDA compilation and execution of the new code remain untested here.

### Next Codex test round (preserve this handoff; append results)

1. Pull this commit and export the exact new HEAD into the isolated WSL source snapshot. Rebuild the existing eight targets plus q35_prefill_trace_unit. Run ctest with regex '^q35_(dflash_.*_unit|prefill_trace_unit)$'. Record the full commit, compiler version, build/test output. Stop/verify absence of other GPU engines first; do not replace the installed server.
2. Uninstrumented baseline: use the fixed-pool BF16 environment above, no FLASH_BDUMP, FLASH_DBGHASH or FLASH_Q35_PFTRACE. Repeat the exact 42 IDs in one loaded engine at least 30 times, recording the first token, whether release alone or qe_reset precedes each attempt, and no reused tokens. Preserve the original fixture's 96 one-row decode tokens after the first prefill. Repeat with release/reset and both drafter=dflash2 and none in separate processes. Compare the ordinary first token (760 previously) rather than assuming a hardcoded token must always be correct. Do not enable speculation for this first-token isolation.
3. Under the identical fixed-pool settings, run native-prefill-trace.py with a unique existing directory and FLASH_Q35_PFTRACE="$PWD/dump-study/pftrace-run1/trace" FLASH_Q35_PFTRACE_ROWS=42. No BDUMP. Preserve per-rank TSVs and the first-token sequence. Compare the first differing record within each rank between a differing-token pair. If all runs match again, report that instrumentation suppressed or failed to reproduce the issue, not that it passed. Repeat with a single-site filter (start head_input), then select the earliest differing layer if one is found.
4. Isolate communication without changing other settings: first try QE_LL16=0 (the existing 8-byte LL protocol); separately try FLASH_LL=0 (existing non-LL fenced collectives). Keep the arithmetic settings otherwise fixed. These are experiments, not fixes; protocols may have different numerical reduction/rounding, especially across widths. Measure repeated-prefill stability within each process and compare output IDs separately. Also try QE_HOST_XPULL=0 independently if a QSA stage first differs. Never use timing probes that skip communication.
5. If first divergence is before the layer's collective, inspect the detailed local-state/partial/route records; if local inputs agree but reduced values diverge, investigate TP transport. If target head input and local pairs agree but gathered pairs or emitted IDs differ, isolate head allgather. Report differences in per-rank local values separately from replicated residuals. If no mismatch recurs, record sample counts and leave the gate open; do not add unconditional synchronizations or tune performance yet.
6. Only after a root-cause fix is validated: repeat same-engine exact target-only vs speculative output, independent-load parity, corpus/API checks, then optimized head/INT8. No managed launcher changes or performance claims before correctness.


### 2026-12-06 — selective prefill tracing and transport isolation

Tested source `ed8247e9b0fd2e86370204cb839d0070e661bb13` with no engine source changes. The Windows checkout fast-forwarded from `8cb5de4` with `git pull --ff-only origin feature/qwen4-dflash2`. Exported it using `git archive -o C:/Users/Dillon/AppData/Local/Temp/qengine-ed8247e.tar HEAD`.

The commands below run as root in Ubuntu 24.04 WSL2. The validation root is `/root/qengine-dflash2-validation`. Extracted the archive with `mkdir -p round-ed8247e/source && tar -xf /mnt/c/Users/Dillon/AppData/Local/Temp/qengine-ed8247e.tar -C round-ed8247e/source`. WSL reported a translation warning for the Windows `Z:` current directory. The commands use an explicit Linux working directory. The first inline shell invocation reported `nvcc: command not found`. Passing the script over stdin preserved the intended shell quoting and resolved tool lookup.

```bash
set -euo pipefail
cd /root/qengine-dflash2-validation
export PATH="$PWD/tools/bin:$PWD/cuda/bin:/usr/bin:/bin:/usr/lib/wsl/lib"
export LD_LIBRARY_PATH="$PWD/cuda/lib:/usr/lib/wsl/lib"
{
nvcc --version
gcc --version
cmake --version
nvidia-smi --query-gpu=name,driver_version,compute_cap --format=csv
cmake -S round-ed8247e/source -B round-ed8247e/build -G Ninja -DCMAKE_CUDA_ARCHITECTURES=86 -DQE_BUILD_Q35_DFLASH_TESTS=ON -DQE_GIT_HASH=ed8247e -DCMAKE_LIBRARY_PATH=/usr/lib/wsl/lib -DCUDA_cublas_LIBRARY=/opt/qengine-1.6.2/vision-venv/lib/python3.12/site-packages/nvidia/cu13/lib/libcublas.so.13
cmake --build round-ed8247e/build --parallel 6 --target qflash_q35 flash_run_q35 q35_dflash_kernels_unit q35_dflash_forward_probe q35_dflash_verify_unit q35_dflash_candidates_unit q35_dflash_precision_unit q35_dflash_window_unit q35_prefill_trace_unit
ctest --test-dir round-ed8247e/build -R '^q35_(dflash_.*_unit|prefill_trace_unit)$' --output-on-failure
} 2>&1 | tee round-ed8247e/build-test.log
```

The build script is `round-ed8247e/build.sh`. Toolchain and device output are in `round-ed8247e/build-test.log`. NVCC 13.1.115, GCC 13.3.0, CMake 3.31.10 and both RTX 3090s (SM86, driver 621.47) were observed. Before GPU work, the controller reported `stopped` and the compute-app query returned no entries.

The run scripts and fixtures are under `round-ed8247e/`. The 42-ID `api-code.ids` fixture SHA-256 is `1995f9bfed174c440431a6735fbef9d33fc658f95dbcdbb65e9fda35dd6e2e94`. The repeat harness uses devices `0,1`, context 8192, greedy sampling, `start(ids,k=0)` and a one-token step budget for the initial continuation. It follows the original fixture's 96 output-token cap including the prefill token. Trial 0 starts fresh. Subsequent odd trials follow release alone, and even trials follow release plus `qe_reset`. The original four-trial trace fixture was copied locally, with its library path pointed at this build.

```bash
export PATH="$PWD/tools/bin:$PWD/cuda/bin:/usr/bin:/bin:/usr/lib/wsl/lib"
export LD_LIBRARY_PATH="$PWD/cuda/lib:/usr/lib/wsl/lib"
export PYTHONPATH="$PWD/round-ed8247e/source/server:/opt/qengine-1.7.1/opt/venv/lib/python3.12/site-packages"
unset FLASH_BDUMP FLASH_DBGHASH FLASH_Q35_PFTRACE FLASH_Q35_PFTRACE_LAYER FLASH_Q35_PFTRACE_ROWS FLASH_Q35_PFTRACE_SITE NF_LAYERS QE_LL16 FLASH_LL QE_HOST_XPULL
export FLASH_PAR=tp FLASH_MAX_SEQS=1 FLASH_GRAPH=0 FLASH_KV_ARCHIVE_GB=0 FLASH_PREFIX_GB=0 FLASH_LOOKUP=0 FLASH_NGRAM_PIN=0 FLASH_ATTN_CHUNK=1 FLASH_DETERMINISTIC=1 FLASH_PFB=0 FLASH_MOE_DN_FX=1 FLASH_ATTN_DEC=1 QE_P2P=0 FLASH_KV_AUTO=0
export QE_DF_HEAD=bf16 QE_DF_PRECISION=bf16 QE_DF_K=7
export QE_DFLASH=/mnt/c/Server/Qwen/QEngine/model/Qwen4-35B-A3B-Dflash2/model.safetensors
```

Invoked each phase from Windows with `wsl -d Ubuntu-24.04 -u root -- bash /root/qengine-dflash2-validation/round-ed8247e/run.sh <phase>`. The runner changes to the validation root. Before each process it runs `python3 -B /mnt/c/Server/Qwen/dashboard/qengine_control.py status` and `nvidia-smi --query-compute-apps=pid,process_name --format=csv,noheader`, requiring `stopped` and an empty compute list. Its exact commands and per-trial output are logged by case.

```bash
# baseline
timeout --kill-after=20s 10m env QE_DRAFTER=dflash2 /opt/qengine-1.7.1/vision-venv/bin/python3 -B -u round-ed8247e/repeat-prefill.py dflash2
timeout --kill-after=20s 10m env QE_DRAFTER=none /opt/qengine-1.7.1/vision-venv/bin/python3 -B -u round-ed8247e/repeat-prefill.py none

# trace (directories created before each invocation)
timeout --kill-after=20s 10m env QE_DRAFTER=dflash2 FLASH_Q35_PFTRACE="$PWD/dump-study/pftrace-run1-ed8247e/trace" FLASH_Q35_PFTRACE_ROWS=42 /opt/qengine-1.7.1/vision-venv/bin/python3 -B -u round-ed8247e/native-prefill-trace.py dflash2
timeout --kill-after=20s 10m env QE_DRAFTER=dflash2 FLASH_Q35_PFTRACE="$PWD/dump-study/pftrace-head-input-ed8247e/trace" FLASH_Q35_PFTRACE_ROWS=42 FLASH_Q35_PFTRACE_SITE=head_input /opt/qengine-1.7.1/vision-venv/bin/python3 -B -u round-ed8247e/native-prefill-trace.py dflash2

# comm (both transports tested independently in fresh processes per mode)
for mode in dflash2 none; do
  timeout --kill-after=20s 10m env QE_DRAFTER="$mode" QE_LL16=0 /opt/qengine-1.7.1/vision-venv/bin/python3 -B -u round-ed8247e/repeat-prefill.py "$mode"
  timeout --kill-after=20s 10m env QE_DRAFTER="$mode" FLASH_LL=0 /opt/qengine-1.7.1/vision-venv/bin/python3 -B -u round-ed8247e/repeat-prefill.py "$mode"
done
```

**Build result:** all nine targets built. CTest passed 6/6 in 0.57 s, including `q35_dflash_kernels_unit` (0.54 s) and `q35_prefill_trace_unit`. Full compiler output and warnings are preserved in `round-ed8247e/build-test.log`. The forward probe and CLI were built as requested.

**Uninstrumented baseline:** both `baseline-dflash2.log` and `baseline-none.log` recorded token 15893 in 61/61 prefills (one initial, 30 release-only, 30 release-plus-reset), with zero reused tokens and zero draft proposals. Both loads used eight KV periods and all expert groups resident. This baseline did not reproduce the earlier first-token split. The initial non-speculative continuations each reached 96 output tokens and shared a 73-token prefix. The first difference was at zero-based index 73, DFlash2 271 versus ordinary 561. The full output arrays and counters are in each log.

**Fingerprint runs:** see `round-ed8247e/pftrace-{run1,head-input,layer1}.log` and `dump-study/pftrace-{run1,head-input,layer1}-ed8247e/trace.r{0,1}.s{0,1,2,3}.tsv`. Each run completed the initial 96-output-token one-row fixture. Every traced prefill reused zero tokens.

- Full trace returned `[15893, 15893, 15893, 15893]`. All 91 record rows matched across the four samples **within each rank**. Across ranks, the embedding and layer 0 residual fingerprints matched. The first different record was index 7, layer 1 `ple_output`. The layer 1 attention/MoE residuals and final residual/head input differed across ranks. The rank-local head pairs differed, while the gathered head pairs and emitted token fingerprints matched. This full trace did not reproduce a token flip.
- `head_input`-only returned `[15893, 15893, 15893, 760]`. For both ranks, samples 0–2 shared sum/xor `0f407166080a1895 / f3b6ff67a48ffc73`. Sample 3 was `634d96b22e2fb8de / 108bbbdad2f23b80` on both ranks. Thus the observed differing-token pair already differs at the captured head input. This run has one record per rank per sample.
- Selected layer 1 because its PLE output was the earliest cross-rank difference in the full trace. Ran `bash round-ed8247e/run.sh layer`, which invoked `timeout --kill-after=20s 10m env QE_DRAFTER=dflash2 FLASH_Q35_PFTRACE="$PWD/dump-study/pftrace-layer1-ed8247e/trace" FLASH_Q35_PFTRACE_ROWS=42 FLASH_Q35_PFTRACE_LAYER=1 /opt/qengine-1.7.1/vision-venv/bin/python3 -B -u round-ed8247e/native-prefill-trace.py dflash2`. Returned `[15893, 15893, 15893, 15893]`, with all 27 record rows matching across samples within each rank. Across ranks, initial recurrence/conv/PLE history and PLE input fingerprints matched. PLE output, attention input/injection, rank-local attention/MoE partials, route weights, shared route weight and attention/MoE residuals differed. Attention and MoE reduced values, route IDs, gathered head pairs and output token fingerprints matched. These cross-rank observations were made in the steady-token run, so they do not locate the earliest differing layer in the differing-token pair. The first observed cross-rank residual difference preceded the attention stage, so the conditional QSA-only `QE_HOST_XPULL=0` probe was not triggered.

**Communication isolation:** all four uninstrumented processes completed 61 prefills and the initial 96-output-token one-row sequence. Every trial reported zero reuse and zero draft proposals. The first-token distributions were:

| Setting | Drafter | Initial | Release-only (30) | Release + reset (30) |
| --- | --- | --- | --- | --- |
| `QE_LL16=0` | `dflash2` | 15893 | 29 × 15893, 1 × 760 (trial 59) | 30 × 15893 |
| `QE_LL16=0` | `none` | 760 | 29 × 760, 1 × 15893 (trial 45) | 30 × 760 |
| `FLASH_LL=0` | `dflash2` | 15893 | 30 × 15893 | 30 × 15893 |
| `FLASH_LL=0` | `none` | 760 | 27 × 760, 3 × 15893 | 29 × 760, 1 × 15893 (trial 26) |

For both alternate transports, DFlash2 versus ordinary differed at output index 0 (15893 vs 760) in the initial continuation. Each alternate DFlash2 continuation first differed from the default DFlash2 continuation at index 45 (864 vs 748). Full IDs are in `round-ed8247e/{ll8,fenced}-{dflash2,none}.log`. Generated `summary.log` and `continuation-comparison.log` with `python3 -B round-ed8247e/summarize.py > round-ed8247e/summary.log` and `python3 -B round-ed8247e/compare-continuations.py > round-ed8247e/continuation-comparison.log`. The flip recurred with alternate transports and with head-input tracing. Initial-token parity remains open. No root-cause fix, speculative parity recheck, corpus/API DFlash2 rerun, INT8 test, or throughput benchmark was performed in this round.

### 2026-12-06 — local MTP launcher

The user requested the existing Windows batch start use this working checkout in MTP mode and keep the full `model/` directory local. The original batch pointed to a separate 1.7.1 application directory that was absent. Exported `e836bdde4a01b9ba957234b451ad4d9ba0a3a237` with `git archive -o C:/Users/Dillon/AppData/Local/Temp/qengine-mtp-e836bdd.tar e836bdd` and extracted it to `C:/Server/Qwen/QEngine - 1.7.1` before the user specified the current checkout. The active launcher was then pointed at this checkout. The separate installation's existing native library and `serve.sh` remain in place.

- Updated the ignored local `model/Start-QwenServer.ps1` to start/check the managed checkout and use the current checkpoint directory directly. Local `model/serve-qwen4-mtp.sh` selects `QE_DRAFTER=mtp` and uses the same installed runtime and existing Observatory settings. The batch Start and Stop files remain under `model/`.
- Local dashboard controller `C:/Server/Qwen/dashboard/qengine_control.py` now uses `ENGINE = Path("/mnt/c/Server/Qwen/QEngine")`, `launcher = ENGINE / "model/serve-qwen4-mtp.sh"` and checks `ENGINE / "build/libqflash_q35.so"`. Its pre-change copy is `C:/Users/Dillon/AppData/Local/Temp/qengine_control-before-ed8247e.py`. No saved server settings changed.
- From `/mnt/c/Server/Qwen/QEngine` in WSL, ran `mkdir -p build` and `install -m 0755 /root/qengine-dflash2-validation/round-ed8247e/build/libqflash_q35.so build/libqflash_q35.so`. Both libraries had SHA-256 `dd7e501977574199a3cd6ff248bed9d58ce30deb3c43c134747d478674c1a752`. `bash -n model/serve-qwen4-mtp.sh` and the PowerShell AST parse passed.
- The launcher uses the target from `model/`, `CUDA_VISIBLE_DEVICES=0,1 QE_P2P=0 QE_FETCH_ASSETS=0 QE_DRAFTER=mtp FLASH_NGRAM_PIN=0`, and the saved sequence count via `FLASH_MAX_SEQS`. This startup used eight slots and a 1,048,576-token context. No fixed-pool or trace-isolation flags were set for this smoke test.
- Ran `& 'C:/Users/Dillon/AppData/Local/Temp/qengine-ed8247e-mtp-smoke.ps1' *>&1 | Tee-Object -FilePath 'C:/Users/Dillon/AppData/Local/Temp/qengine-ed8247e-mtp-smoke.log'`. The first run started via `C:/Server/Qwen/QEngine/model/Start-QwenServer.bat`, passed readiness and the model-list check, and stopped via the Stop batch in a finally block. Its chat request using `reasoning_effort=off` got HTTP 400 for conflicting thinking settings. The client retry uses the API's `reasoning_effort=none`. Preserved first results as `C:/Users/Dillon/AppData/Local/Temp/qengine-ed8247e-mtp-smoke-1.log` and `round-ed8247e/mtp-launch-smoke-1.log`.
- Commit `632c829` removed the launchers from the branch tip and added `/model/` to the existing `models/` ignore rule. Verified exclusions with `git check-ignore -v` and an empty `git ls-tree -r --name-only HEAD -- model/ models/ scripts/`. Both checkpoint directories and all four local launcher files were retained. The temporary `scripts/` directory was removed after moving its files back.

- Retry with `POST http://127.0.0.1:18080/v1/chat/completions`, JSON `{"model":"qwen4-35b-a3b-qengine","messages":[{"role":"user","content":"Reply with exactly OK."}],"reasoning_effort":"none","temperature":0,"max_tokens":8}`, completed with `OK` and finish reason `stop` (28 prompt tokens, 2 completion tokens). Health, model list, Observatory and Responses adapter readiness passed. The server process working directory was `/mnt/c/Server/Qwen/QEngine` with `QE_DRAFTER=mtp`. Its log reported two MTP proposals. The successful smoke log is `C:/Users/Dillon/AppData/Local/Temp/qengine-ed8247e-mtp-smoke.log` and the server log is copied to `round-ed8247e/mtp-launch-smoke-2.log`.
- The Stop batch exited 0 after both smoke attempts. The controller reported `stopped`, and `nvidia-smi --query-compute-apps=pid,process_name --format=csv` listed no compute processes. No validation HTTP server was used during the native experiments. Both model directories remain available for the next session.
