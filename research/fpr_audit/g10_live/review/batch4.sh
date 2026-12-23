#!/bin/bash
cd "$(dirname "$0")" && source "${ENVF:-./env.sh}"
ROOT="$REVIEW_TMP/.."
OUT="$ROOT/${LOGS:-logs}/b4"; mkdir -p "$OUT"
for t in t22_off t1_basic; do
  for c in orig180 ${HEADDIR:-head}; do
    (cd "$ROOT/b1tools" && memwait; PT_DIR="$ROOT/$c/paper_trade" timeout 170 nice -n 19 python -X utf8 $t.py > "$OUT/A_${t}_$c.log" 2>&1)
    echo "A $t $c rc=$? $(date +%H:%M:%S)" >> "$OUT/_progress.txt"
  done
done
for a in 0 8 16 24 32 40 48 56 64 72 80 88 96 104 112 120 128 136 144 152; do
  TMO=170 py t11_fuzz.py $a 8 > "$OUT/fuzz_$a.log" 2>&1
  echo "fuzz $a rc=$? bad=$(grep -c '^!!' "$OUT/fuzz_$a.log") $(date +%H:%M:%S)" >> "$OUT/_progress.txt"
done
echo "DONE4 $(date +%H:%M:%S)" >> "$OUT/_progress.txt"
