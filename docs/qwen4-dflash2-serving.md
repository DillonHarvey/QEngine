# Experimental Qwen4 DFlash2 serving

**Status: code integrated; CUDA build, numerical reference parity and GPU/API tests pending.**
This is the initial correctness-first host-driven serving mode, not an optimized release.

## Build
Linux/CUDA (SM86 for RTX 3090):

    cmake -B build -G Ninja -DCMAKE_CUDA_ARCHITECTURES=86 -DQE_BUILD_Q35_DFLASH_TESTS=ON
    cmake --build build --target qflash_q35 flash_run_q35 q35_dflash_forward_probe q35_dflash_kernels_unit

For Docker, rebuild the image from this branch rather than running a published upstream 1.7.1 binary. The Python server explicitly checks that the new native DFlash2 mode is active.

## Start the normal MTP server
Replace the paths with your actual QEngine target checkpoint.

    QE_DRAFTER=mtp QE_DEVICES=0,1 server/run.sh 8080 --model /path/to/Qwen4-QEngine --mtp-k 2

## Start the experimental DFlash2 server
Download RadixArk/Qwen4-35B-A3B-Dflash2 separately (do not put the drafter's safetensors in the target's root directory).

    python tools/check_q35_dflash.py /path/to/Qwen4-35B-A3B-Dflash2
    QE_DRAFTER=dflash2 QE_DFLASH=/path/to/Qwen4-35B-A3B-Dflash2 QE_DF_PRECISION=bf16 QE_DF_HEAD=bf16 QE_DF_K=7 QE_DEVICES=0,1 server/run.sh 8080 --model /path/to/Qwen4-QEngine --temperature 0

Only after BF16 passes the GPU correctness gate, A/B test the same requests with QE_DF_HEAD=reuse and then QE_DF_PRECISION=int8. Target weights/precision are unchanged. Do not run both engines simultaneously on the same GPUs.

The same environment variables can be passed to the rebuilt Docker container. QE_DFLASH must be the **container-visible path**, for example /app/models/Qwen4-35B-A3B-Dflash2. Compose exposes QE_MODEL, QE_DRAFTER, QE_DFLASH, QE_DF_HEAD, QE_DF_PRECISION and QE_DF_K.

The startup log must show "drafter=Qwen4 DFlash2" and the depth. /api/stats parallel info reports drafter=dflash2. Per-request SpecDecoding lines show DFlash2 accepted/proposed counts, separately from MTP. A positive request temperature, grammar/forced thinking close, penalties, steering, image input or token bans switches that reply to target-only; no silent MTP fallback. Start the MTP launcher for sampled/speculative workloads until sampling support is added.

## Restrictions and validation gates
- Single active sequence; TP1/TP2 only; eager, no D3/PP, CUDA graphs, prefix reuse, conversation archive or disk conversation cache.
- The adapter still owns one bounded 2048-position draft KV ring. It processes only the prompt tail but the target reads the entire prompt. Fresh prompts are currently required on every request, including continuations.
- Native serving depth (QE_DF_K=1..7) is separate from --mtp-k; Python sets the latter to zero in DFlash2 mode. The original MTP path stays unchanged when QE_DRAFTER=mtp or unset.
- Validate the existing standalone and real-target probes before starting the API server. Check identical greedy output against the MTP-off target baseline, both with BF16 and optimized modes, including 0/partial/full acceptance, output limits, EOS, repeated requests, cancellation, stop trimming, grammar fallback and TP agreement.
- Test missing weights, incompatible checkpoint, old library, multiple requests, invalid settings and actual active drafter counters. No performance claim until measured on the target GPUs.

See PROGRESS.md for exact implementation and outstanding validation.
