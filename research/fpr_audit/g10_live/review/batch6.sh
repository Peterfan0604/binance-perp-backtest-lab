#!/bin/bash
cd "$(dirname "$0")" && source "${ENVF:-./env.sh}"
ROOT="$REVIEW_TMP/.."
OUT="$ROOT/${LOGS:-logs}/b6"; mkdir -p "$OUT" "$ROOT/mut"
BOT="$ROOT/${HEADDIR:-head}/paper_trade"
for lo in 0 3 6 9 12 15 18 21 24 27; do
  memwait; timeout 400 nice -n 19 python -X utf8 my_mutants.py "$BOT" "$ROOT/mut" $lo 3 > "$OUT/mine_$lo.log" 2>&1
  echo "mine $lo rc=$? $(date +%H:%M:%S)" >> "$OUT/_progress.txt"
done
for k in 0 3 7 10 14 16 17 21 26 31 35 36 38 41 44 48 50 54 57 59 60 63 66 68 70 73 78 80 81 83 85 87 89 93 95 99 101 102 105 109 112 114 115 119 122 123 127 130 132 134 138 139 144 155; do
  memwait; timeout 400 nice -n 19 python -X utf8 ../mutants.py "$BOT" "$ROOT/mut" $k 1 > "$OUT/theirs_$k.log" 2>&1
  echo "theirs $k rc=$? $(head -1 "$OUT/theirs_$k.log" | cut -c1-120)" >> "$OUT/_progress.txt"
done
cd "$QR_RESEARCH_DIR"
for seg in "5598 5758" "5758 5918" "5918 6078" "6078 6238" "6238 6398"; do
  memwait; timeout 170 nice -n 19 python -X utf8 fpr_audit/g10_live/replay.py "$BOT" "$ROOT/replay" a $seg > "$OUT/replay_a_${seg% *}.log" 2>&1
  echo "replay a $seg rc=$? $(date +%H:%M:%S)" >> "$OUT/_progress.txt"
done
for p in report b "c" "c r" "c p"; do
  memwait; timeout 170 nice -n 19 python -X utf8 fpr_audit/g10_live/replay.py "$BOT" "$ROOT/replay" $p > "$OUT/replay_$(echo $p | tr -d ' ').log" 2>&1
  echo "replay $p rc=$? $(date +%H:%M:%S)" >> "$OUT/_progress.txt"
done
echo "DONE6 $(date +%H:%M:%S)" >> "$OUT/_progress.txt"
