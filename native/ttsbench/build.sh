#!/usr/bin/env bash
# Build the voice benchmark app (dev only): native/build-android.sh builds libllmvoice and
# libttsbench, then this compiles the one-screen Java UI and packages them with the manifest into build/ttsbench/ttsbench.apk (debug-signed).
#   native/ttsbench/build.sh            (KLEIDI=1: with Arm's KleidiAI kernels, in its own build dir)
set -euo pipefail
cd "$(dirname "$0")/.."
B=build/android; OUT=build/ttsbench
if [ "${KLEIDI:-0}" = 1 ]; then B=build/android-kleidi; OUT=build/ttsbench-kleidi; export CMAKE_EXTRA=-DGGML_CPU_KLEIDIAI=ON; fi
EXTRA_TARGETS=ttsbench BUILD_DIR=$B ./build-android.sh >/dev/null
rm -rf "$OUT"; mkdir -p "$OUT/lib/arm64-v8a"
cp $B/libllmvoice.so $B/libttsbench.so "$OUT/lib/arm64-v8a/"
KS="${KEYSTORE_DIR:-$(pwd)/build/keystore}"
mkdir -p "$KS"
docker run --rm -v "$(pwd):/native" -v "$KS:/keystore" -v llmvoice-ndk:/opt/android-sdk/ndk -w /native/$OUT llmvoice-android-builder bash -c '
	set -e
	[ -f /keystore/debug.keystore ] || keytool -genkeypair -keystore /keystore/debug.keystore -storepass android -keypass android \
		-alias androiddebugkey -keyalg RSA -validity 10000 -dname "CN=Android Debug,O=Android,C=US" >/dev/null 2>&1
	BT=/opt/android-sdk/build-tools/36.0.0; N=/opt/android-sdk/ndk/27.2.12479018
	$N/toolchains/llvm/prebuilt/linux-x86_64/bin/llvm-strip lib/arm64-v8a/*.so
	AJ=/opt/android-sdk/platforms/android-36/android.jar
	mkdir -p classes
	javac -encoding UTF-8 -source 8 -target 8 -cp $AJ -d classes $(find /native/ttsbench/java -name "*.java") 2>&1 | grep -v "warning: \[options\]" || true
	$BT/d8 --release --lib $AJ --output . $(find classes -name "*.class")
	$BT/aapt2 link -o unsigned.apk --manifest /native/ttsbench/AndroidManifest.xml -I $AJ
	jar uf unsigned.apk lib classes.dex
	rm -rf classes classes.dex
	$BT/zipalign -f -p 4 unsigned.apk aligned.apk
	$BT/apksigner sign --ks /keystore/debug.keystore --ks-pass pass:android --key-pass pass:android --out ttsbench.apk aligned.apk
	rm -f unsigned.apk aligned.apk
	chown -R '"$(id -u):$(id -g)"' .
'
ls -lh "$OUT/ttsbench.apk"
