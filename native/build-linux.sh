#!/usr/bin/env bash
# Build libllmvoice.so for linux-x64 into native/bin/linux-x64/.
set -euo pipefail
cd "$(dirname "$0")"
./fetch-llama.sh
cmake -S . -B build/linux -DCMAKE_BUILD_TYPE=Release -DGGML_NATIVE=ON >/dev/null
cmake --build build/linux --target llmvoice -j"$(nproc)"
mkdir -p bin/linux-x64
cp build/linux/libllmvoice.so bin/linux-x64/
ls -lh bin/linux-x64/libllmvoice.so
