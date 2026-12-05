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
