#!/bin/bash
cd "$(dirname "$0")" && source "${ENVF:-./env.sh}"
OUT="$REVIEW_TMP/../${LOGS:-logs}/b7"; mkdir -p "$OUT"
run() { name="$1"; shift; TMO="${TMO:-150}" py "$@" > "$OUT/$name.log" 2>&1; echo "$name rc=$? $(date +%H:%M:%S)" >> "$OUT/_progress.txt"; }
run misc t16_misc.py dry off sweep forced
run band t06_stop.py band
run dbg t17_dbg.py
run fuzz6 t11_fuzz.py 6 1 -v
run fuzz7 t11_fuzz.py 7 1 -v
echo "DONE7 $(date +%H:%M:%S)" >> "$OUT/_progress.txt"
