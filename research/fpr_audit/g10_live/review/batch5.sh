#!/bin/bash
cd "$(dirname "$0")" && source "${ENVF:-./env.sh}"
OUT="$REVIEW_TMP/../${LOGS:-logs}/b5"; mkdir -p "$OUT"
seg() { sc="$1"; lo="$2"; hi=$((lo + 79))
  TMO=170 py t10_crash.py $sc $lo $hi > "$OUT/crash_${sc}_$lo.log" 2>&1
  echo "crash $sc $lo rc=$? $(tail -1 "$OUT/crash_${sc}_$lo.log" | cut -c1-150) $(date +%H:%M:%S)" >> "$OUT/_progress.txt"; }
for sc in rev open cut add close swap; do
  for lo in 1 81 161 241 321 401 481 561 641; do
    seg $sc $lo
    if grep -q "實際當機 0 次" "$OUT/crash_${sc}_$lo.log"; then break; fi
  done
done
for lo in 561 641 721 801 881 961 1041 1121; do
  seg stopfill $lo
  if grep -q "實際當機 0 次" "$OUT/crash_stopfill_$lo.log"; then break; fi
done
seg real 81; seg real 161
echo "DONE5 $(date +%H:%M:%S)" >> "$OUT/_progress.txt"
