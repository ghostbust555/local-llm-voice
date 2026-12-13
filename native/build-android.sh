#!/usr/bin/env bash
# Build libllmvoice.so for android-arm64 inside the builder image (android-builder.Dockerfile). The NDK and CMake are
# installed once into a docker volume (llmvoice-ndk), not baked into the image.
# Output: native/bin/android-arm64/libllmvoice.so (with i8mm) and libllmvoice_v82.so (without). With the Vulkan backend (GGML_VULKAN), for the voice on the
# phone's GPU; chat never uses it (sllm_load pins the CPU). VULKAN=0 builds CPU-only.
set -euo pipefail
cd "$(dirname "$0")"
./fetch-llama.sh
VULKAN="${VULKAN:-1}"
EXTRA_TARGETS="${EXTRA_TARGETS:-}"   # e.g. ttsbench (the voice benchmark app's library)
# Variants for the voice benchmark: their own build dir and CMake flags, never copied over the shipped library.
BUILD_DIR="${BUILD_DIR:-build/android}"
CMAKE_EXTRA="${CMAKE_EXTRA:-}"
IMAGE="${IMAGE:-llmvoice-android-builder}"
docker image inspect "$IMAGE" >/dev/null 2>&1 || docker build -q -t "$IMAGE" -f android-builder.Dockerfile . >/dev/null
NDK_VER=27.2.12479018
docker run --rm -v "$(pwd):/native" -v llmvoice-ndk:/opt/android-sdk/ndk -v llmvoice-sdk-cmake:/opt/android-sdk/cmake \
	-w /native "$IMAGE" bash -c "
	set -e
	[ -d /opt/android-sdk/ndk/$NDK_VER ] || yes | sdkmanager 'ndk;$NDK_VER' >/dev/null
	[ -d /opt/android-sdk/cmake/3.22.1 ] || yes | sdkmanager 'cmake;3.22.1' >/dev/null
	export PATH=/opt/android-sdk/cmake/3.22.1/bin:\$PATH
	N=/opt/android-sdk/ndk/$NDK_VER
	VKARGS='-DGGML_VULKAN=OFF'
	if [ $VULKAN = 1 ]; then
		[ -f build/spirv-headers/share/cmake/SPIRV-Headers/SPIRV-HeadersConfig.cmake ] || {
			cmake -S third_party/SPIRV-Headers -B build/spirv-headers-build -G Ninja -DSPIRV_HEADERS_ENABLE_TESTS=OFF >/dev/null
			cmake --install build/spirv-headers-build --prefix /native/build/spirv-headers >/dev/null
		}
		VKARGS=\"-DGGML_VULKAN=ON -DSPIRV-Headers_DIR=/native/build/spirv-headers/share/cmake/SPIRV-Headers -DVulkan_INCLUDE_DIR=/native/third_party/Vulkan-Headers/include
			-DVulkan_LIBRARY=\$N/toolchains/llvm/prebuilt/linux-x86_64/sysroot/usr/lib/aarch64-linux-android/28/libvulkan.so
			-DVulkan_GLSLC_EXECUTABLE=\$N/shader-tools/linux-x86_64/glslc\"
	fi
	# Two builds, the C# side picks at run time (csharp/NativeLib.cs): Pixel-class phones (ARMv8.2+ with i8mm): dotprod and
	# i8mm make the Q4_0 kernels fast. Cores without i8mm (Cortex-A78/A55, e.g. a Galaxy Tab Active4 Pro) crash on
	# those (SIGILL), so the _v82 library leaves it out (dotprod only).
	build_one() {   # build dir, arch, output name
		cmake -S . -B \$1 -G Ninja -DCMAKE_BUILD_TYPE=Release \
			-DCMAKE_TOOLCHAIN_FILE=/opt/android-sdk/ndk/$NDK_VER/build/cmake/android.toolchain.cmake \
			-DANDROID_ABI=arm64-v8a -DANDROID_PLATFORM=android-28 \
			-DGGML_NATIVE=OFF -DGGML_CPU_ARM_ARCH=\$2 \$VKARGS $CMAKE_EXTRA >/dev/null
		cmake --build \$1 --target llmvoice $EXTRA_TARGETS -j\$(nproc)
		if [ -n \"\$3\" ]; then
			mkdir -p bin/android-arm64
			cp \$1/libllmvoice.so bin/android-arm64/\$3
			/opt/android-sdk/ndk/$NDK_VER/toolchains/llvm/prebuilt/linux-x86_64/bin/llvm-strip bin/android-arm64/\$3
		fi
	}
	if [ $BUILD_DIR = build/android ]; then
		build_one build/android armv8.2-a+fp16+dotprod+i8mm libllmvoice.so
		build_one build/android-v82 armv8.2-a+fp16+dotprod libllmvoice_v82.so
	else
		build_one $BUILD_DIR armv8.2-a+fp16+dotprod+i8mm ''
	fi
	chown -R $(id -u):$(id -g) build bin
"
ls -lh bin/android-arm64/libllmvoice*.so
