#!/usr/bin/env bash
# Desktop-only CUDA build of libllmvoice.so for running models on an NVIDIA GPU
# (the CPU build is build-linux.sh).
# Output: native/bin/linux-x64-cuda/libllmvoice.so   (needs CUDA's lib64 on LD_LIBRARY_PATH at run time)
#   CUDA_HOME=~/cuda-13.2 CUDA_ARCH=120 ./build-linux-cuda.sh
set -euo pipefail
cd "$(dirname "$0")"
CUDA_HOME="${CUDA_HOME:-$HOME/cuda-13.2}"
CUDA_ARCH="${CUDA_ARCH:-120}"   # RTX 50-series (Blackwell); 89 for RTX 40, 86 for RTX 30
./fetch-llama.sh
export PATH="$CUDA_HOME/bin:$PATH"
cmake -S . -B build/linux-cuda -DCMAKE_BUILD_TYPE=Release -DGGML_NATIVE=ON \
	-DGGML_CUDA=ON -DCMAKE_CUDA_COMPILER="$CUDA_HOME/bin/nvcc" -DCUDAToolkit_ROOT="$CUDA_HOME" \
	-DCMAKE_CUDA_ARCHITECTURES="$CUDA_ARCH" >/dev/null
cmake --build build/linux-cuda --target llmvoice -j"$(nproc)"
mkdir -p bin/linux-x64-cuda
cp build/linux-cuda/libllmvoice.so bin/linux-x64-cuda/
ls -lh bin/linux-x64-cuda/libllmvoice.so
