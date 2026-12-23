#!/bin/bash
cd "$(dirname "$0")" && source "${ENVF:-./env.sh}"
OUT="$REVIEW_TMP/../${LOGS:-logs}/b3b"; mkdir -p "$OUT"
run() { name="$1"; shift; TMO="${TMO:-150}" py "$@" > "$OUT/$name.log" 2>&1; echo "$name rc=$? $(date +%H:%M:%S)" >> "$OUT/_progress.txt"; }
for c in risk trigger soft swap; do run stop_$c t06_stop.py $c; done
run timing_miss t14_timing.py miss
run acct_botks t09_acct.py botks
run normal_real t02_normal.py
echo "DONE3b $(date +%H:%M:%S)" >> "$OUT/_progress.txt"
