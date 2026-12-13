#!/usr/bin/env bash
# Run the voice benchmark app on the phone (dev only): install, make sure its files/ has the model (pushed once from
# MODEL_DIR on this machine: ZONOS3-Mini-Q8_0.gguf and mmproj-ZONOS3-Mini-F32.gguf from ggml-org/ZONOS3-Mini-GGUF) and any
# extra mmproj variants (MMPROJ_DIR, pushed once), write the configs, launch, wait for DONE, print the results. Lines as in bench_core.h.
#   MODEL_DIR=... [APK=...] [MMPROJ_DIR=...] [ADB=...] native/ttsbench/run.sh [-s SERIAL] [--wavs DIR] line...
set -euo pipefail
cd "$(dirname "$0")/.."
ADB="${ADB:-adb}"
SERIAL=""; WAVS=""
while [ $# -gt 0 ]; do case "$1" in -s) SERIAL="$2"; shift 2 ;; --wavs) WAVS="$2"; shift 2 ;; *) break ;; esac; done
[ -n "$SERIAL" ] || SERIAL="$("$ADB" devices | awk '$2 == "device" && $1 !~ /^emulator/ { print $1; exit }')"
[ -n "$SERIAL" ] || { echo "error: no phone connected" >&2; exit 1; }
A() { "$ADB" -s "$SERIAL" "$@"; }
PKG=com.ghostbust555.ttsbench
A install -r "${APK:-build/ttsbench/ttsbench.apk}" >/dev/null   # APK=build/ttsbench-kleidi/ttsbench.apk for that variant
A shell run-as $PKG mkdir -p files
for f in ZONOS3-Mini-Q8_0.gguf mmproj-ZONOS3-Mini-F32.gguf; do
	A shell run-as $PKG ls files/$f >/dev/null 2>&1 && continue
	[ -f "${MODEL_DIR:-/nonexistent}/$f" ] || { echo "error: $f isn't on the phone yet: set MODEL_DIR to a folder with it" >&2; exit 1; }
	echo "==> Pushing $f"
	A push "$MODEL_DIR/$f" /data/local/tmp/ttsbench.tmp >/dev/null
	A shell "run-as $PKG sh -c 'cat /data/local/tmp/ttsbench.tmp > files/$f'"
	A shell rm -f /data/local/tmp/ttsbench.tmp
done
for f in "${MMPROJ_DIR:-/nonexistent}"/mmproj-*.gguf; do
	[ -f "$f" ] || continue
	n="$(basename "$f")"
	A shell run-as $PKG ls "files/$n" >/dev/null 2>&1 && continue
	echo "==> Pushing $n"
	A push "$f" /data/local/tmp/ttsbench.tmp >/dev/null
	A shell "run-as $PKG sh -c 'cat /data/local/tmp/ttsbench.tmp > files/$n'"
	A shell rm -f /data/local/tmp/ttsbench.tmp
done
A shell "run-as $PKG sh -c 'rm -f files/bench.txt files/bench-*.wav; : > files/bench.cfg'"
for l in "$@"; do A shell "run-as $PKG sh -c 'echo \"$l\" >> files/bench.cfg'"; done
A shell am force-stop $PKG
A shell am start -n $PKG/.Main >/dev/null
echo "==> Running on $SERIAL"
shown=0
while :; do
	out="$(A shell run-as $PKG cat files/bench.txt 2>/dev/null || true)"
	n=$(printf '%s\n' "$out" | grep -c . || true)
	if [ "$n" -gt "$shown" ]; then printf '%s\n' "$out" | tail -n +$((shown + 1)); shown=$n; fi
	printf '%s\n' "$out" | grep -q '^DONE' && break
	sleep 5
done
if [ -n "$WAVS" ]; then
	mkdir -p "$WAVS"
	for w in $(A shell run-as $PKG ls files | grep '^bench-.*\.wav$' | tr -d '\r'); do A exec-out run-as $PKG cat "files/$w" > "$WAVS/$w"; done
fi
