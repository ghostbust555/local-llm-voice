#!/usr/bin/env bash
# Check out llama.cpp at the pinned commit (third_party/ is gitignored; this file is the pin), then apply
# patches/raon-1-nano.patch: KRAFTON's raon-1-nano branch (github.com/krafton-ai/llama.cpp) merged onto the pin —
# the raon1nano architecture, ggml core and CPU backend only (CUDA stays at the pin). patches/zonos3.patch: a
# cloned voice's clip is encoded once, not per utterance, and per-part frame timings for the voice benchmark.
set -euo pipefail
cd "$(dirname "$0")"
PIN=af5c58347fdbc2cd19e65b278e81c8f528f8a175
if [ ! -d third_party/llama.cpp/.git ]; then
	git clone -q https://github.com/ggml-org/llama.cpp third_party/llama.cpp
fi
if [ "$(git -C third_party/llama.cpp rev-parse HEAD)" != "$PIN" ]; then
	git -C third_party/llama.cpp fetch -q --depth 1 origin "$PIN"
	git -C third_party/llama.cpp checkout -q "$PIN"
fi
for PATCH in "$PWD"/patches/*.patch; do
	if ! git -C third_party/llama.cpp apply --reverse --check "$PATCH" 2>/dev/null; then
		git -C third_party/llama.cpp apply --whitespace=nowarn "$PATCH"
	fi
done
# Khronos Vulkan headers (C and vulkan.hpp) for the Android Vulkan build: the NDK's are too old and have no vulkan.hpp.
VK_TAG=v1.4.369
if [ "$(git -C third_party/Vulkan-Headers describe --tags 2>/dev/null)" != "$VK_TAG" ]; then
	rm -rf third_party/Vulkan-Headers
	git clone -q --depth 1 --branch "$VK_TAG" https://github.com/KhronosGroup/Vulkan-Headers third_party/Vulkan-Headers
fi
SPIRV_TAG=vulkan-sdk-1.4.363.0
if [ "$(git -C third_party/SPIRV-Headers describe --tags 2>/dev/null)" != "$SPIRV_TAG" ]; then
	rm -rf third_party/SPIRV-Headers
	git clone -q --depth 1 --branch "$SPIRV_TAG" https://github.com/KhronosGroup/SPIRV-Headers third_party/SPIRV-Headers
fi
