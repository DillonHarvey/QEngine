# Dependency refresh (2026-12-09)

The runtime, developer and reference manifests target stable releases. CMake and Ninja have a separate optional pinned build manifest. PyTorch 2.15.0 and torchvision 0.29.2 are paired; use the CUDA 13.2 wheel index on Windows/Linux for the GPU build. For CPU-only reference work use the CPU index instead. A newer CUDA toolkit does not automatically upgrade the NVIDIA driver or the installed Python interpreter.

- Python 3.12 remains the baseline. Windows Python 3.14 can be evaluated with the same manifests; do not require 3.15 until all dependencies and CI have been checked.
- Docker uses the published Ubuntu 24.04 CUDA 13.5.0 images; the native toolkit archive lists 13.5.1. Set QE_CUDA_VERSION and QE_TORCH_INDEX to override Compose build arguments.
- Keep C++20, existing SM86 targets and numerical behavior. CUDA 13.4+ permits GCC 16; with CUDA 13.1 select a compatible GCC explicitly.
- Transformers 5 returns a BatchEncoding from apply_chat_template by default. Tests that consume token IDs now explicitly ask for a list. Reference vision explicitly renders a string.
- Historical generation source text from Transformers 4.57.6 is kept as a SHA-256-verified, cached wheel fixture, never installed or executed. Prefetch with python tests/prompt_fixture.py or set QE_TEST_FIXTURE_WHEEL to the downloaded, verified wheel.
- vLLM is intentionally isolated from QEngine's PyTorch dependency resolver; historical performance reports remain unchanged.

## Verification checklist (not executed by this change)

1. Fresh Python environment on Windows and Linux: install the paired CUDA wheels, then requirements-dev.txt and requirements-build.txt; run python -m pip check.
2. Run python -m compileall -q server tests tools bench, python tests/prompt_fixture.py, python tests/test_responses_api.py, and CPU-only server/tool tests (some require model fixtures).
3. Clean native CMake build for sm_86 on both Windows and Linux; use cmake -S . -B build -G Ninja -DCMAKE_CUDA_ARCHITECTURES=86 followed by the appropriate target build and CTest.
4. Verify real model generation parity, cache replay across restart, Codex Responses streaming/tool calls, dashboard/NVML, and vision preprocessing/encoder output. Compare performance and GPU allocations against the previous dependency set.
5. Build Docker with VISION=0 and VISION=1, run the server and verify startup, health, and model inference.

Release references: https://pypi.org/ (individual package pages), https://developer.nvidia.com/cuda-toolkit-archive, https://hub.docker.com/r/nvidia/cuda/, https://download.pytorch.org/whl/cu132/, https://github.com/huggingface/transformers/blob/main/MIGRATION_GUIDE_V5.md.
