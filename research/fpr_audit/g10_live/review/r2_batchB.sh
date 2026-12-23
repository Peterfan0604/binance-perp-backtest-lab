#!/bin/bash
cd "$(dirname "$0")" && source ./r2_env.sh
RV="$(pwd)"
ROOT="$REVIEW_TMP/.."
OUT="$ROOT/$LOGS/rb"; mkdir -p "$OUT" "$ROOT/mut"
BOT="$ROOT/head2/paper_trade"
done_ok() { [ -f "$1" ] && grep -q "$2" "$1"; }
for part in "$@"; do
./r2_drain.sh
case "$part" in
tests)
  done_ok "$OUT/their_fuzz.log" "selftest" || (cd "$BOT" && memwait; AVG_ONLY=隨機 AVG_FUZZ=40 timeout 170 nice -n 19 python -X utf8 test_soxl_avg.py > "$OUT/their_fuzz.log" 2>&1)
  echo "their_fuzz $(tail -1 "$OUT/their_fuzz.log" | cut -c1-60) $(date +%H:%M:%S)" >> "$OUT/_progress.txt"
  cd "$BOT"
  for t in test_*.py; do
    [ "$t" = "test_soxl_avg.py" ] && continue
    done_ok "$OUT/exist.$t.log" "" && [ -s "$OUT/exist.$t.rc" ] && continue
    memwait; timeout 240 nice -n 19 python -X utf8 "$t" > "$OUT/exist.$t.log" 2>&1; echo "$?" > "$OUT/exist.$t.rc"
    echo "exist $t rc=$(cat "$OUT/exist.$t.rc") last=$(tail -1 "$OUT/exist.$t.log" | cut -c1-70)" >> "$OUT/_progress.txt"
  done
  cd - > /dev/null ;;
fp)
  for t in t22_off t1_basic; do
    for c in orig180 head2; do
      done_ok "$OUT/A_${t}_$c.log" "" && [ -s "$OUT/A_${t}_$c.log" ] && continue
      (cd "$ROOT/b1tools" && memwait; PT_DIR="$ROOT/$c/paper_trade" timeout 170 nice -n 19 python -X utf8 $t.py > "$OUT/A_${t}_$c.log" 2>&1)
      echo "A $t $c rc=$? $(date +%H:%M:%S)" >> "$OUT/_progress.txt"
    done
  done ;;
fuzz)
  for a in 0 8 16 24 32 40 48 56 64 72 80 88 96 104 112 120 128 136 144 152 200 208 216 224 232 240; do
    done_ok "$OUT/fuzz_$a.log" "^種子" && continue
    "$RV/r2_drain.sh"
    TMO=170 py t11_fuzz.py $a 8 > "$OUT/fuzz_$a.log" 2>&1
    echo "fuzz $a rc=$? bad=$(grep -c '^!!' "$OUT/fuzz_$a.log") $(date +%H:%M:%S)" >> "$OUT/_progress.txt"
  done ;;
crash)
  seg() { sc="$1"; lo="$2"; hi=$((lo + 79))
    done_ok "$OUT/crash_${sc}_$lo.log" "實際當機" && return
    "$RV/r2_drain.sh"
    TMO=170 py t10_crash.py $sc $lo $hi > "$OUT/crash_${sc}_$lo.log" 2>&1
    echo "crash $sc $lo rc=$? $(tail -1 "$OUT/crash_${sc}_$lo.log" | cut -c1-150) $(date +%H:%M:%S)" >> "$OUT/_progress.txt"; }
  for sc in rev open cut add close swap; do
    for lo in 1 81 161 241 321 401 481 561 641 721; do
      seg $sc $lo
      if grep -q "實際當機 0 次" "$OUT/crash_${sc}_$lo.log"; then break; fi
    done
  done
  for lo in 481 561 641 721 801 881 961 1041 1121 1201 1281; do
    seg stopfill $lo
    if grep -q "實際當機 0 次" "$OUT/crash_stopfill_$lo.log"; then break; fi
  done
  seg real 81; seg real 161 ;;
mine)
  for lo in 0 2 4 6 8 10 12 14 16 18 20; do
    done_ok "$OUT/mine_$lo.log" "^第" && continue
    memwait; timeout 900 nice -n 19 python -X utf8 r2_mutants.py "$BOT" "$ROOT/mut" $lo 2 > "$OUT/mine_$lo.log" 2>&1
    echo "mine $lo rc=$? $(date +%H:%M:%S)" >> "$OUT/_progress.txt"
  done ;;
theirs)
  for k in 162 164 166 168 170 172 174 176 178 180 182 184 186 188 190 192 194 196 198 200 202 204 206 208 210 212 214 216 218 220 222 224 226 228 230 232 234 236 238 \
           163 171 181 187 199 205 217 223 229 235 240 243 246 249 252 255 258 261 264 266 65 109 129 130 131 16 54 87 112 147; do
    done_ok "$OUT/theirs_$k.log" "^第" && continue
    "$RV/r2_drain.sh"
    memwait; timeout 900 nice -n 19 python -X utf8 ../mutants.py "$BOT" "$ROOT/mut" $k 1 > "$OUT/theirs_$k.log" 2>&1
    echo "theirs $k rc=$? $(head -1 "$OUT/theirs_$k.log" | cut -c1-120)" >> "$OUT/_progress.txt"
  done ;;
replay)
  cd "$QR_RESEARCH_DIR"
  for seg in "5598 5758" "5758 5918" "5918 6078" "6078 6238" "6238 6398"; do
    done_ok "$OUT/replay_a_${seg% *}.log" "(a)" && continue
    "$RV/r2_drain.sh"
    memwait; timeout 170 nice -n 19 python -X utf8 fpr_audit/g10_live/replay.py "$BOT" "$ROOT/replay2" a $seg > "$OUT/replay_a_${seg% *}.log" 2>&1
    echo "replay a $seg rc=$? $(date +%H:%M:%S)" >> "$OUT/_progress.txt"
  done
  for p in report b "c" "c r"; do
    lf="$OUT/replay_$(echo $p | tr -d ' ').log"                     # 不能叫 f:memwait 裡也用 f(第一次跑時輸出因此寫到以數字命名的檔案,已搬回紀錄資料夾)
    done_ok "$lf" "(" && continue
    memwait; timeout 170 nice -n 19 python -X utf8 fpr_audit/g10_live/replay.py "$BOT" "$ROOT/replay2" $p > "$lf" 2>&1
    echo "replay $p rc=$? $(date +%H:%M:%S)" >> "$OUT/_progress.txt"
  done
  cd - > /dev/null ;;
fuzzvar)
  for spec in "asis 0 40" "always 0 40" "always 40 40" "always 80 40" "always 120 40" "always 160 40" "never 0 6" "never 6 6" "never 12 6" "never 18 6" "never 1020 6" "never 148 6"; do
    set -- $spec
    lf="$OUT/fuzzvar_$1_$2.log"
    done_ok "$lf" "種子" && continue
    "$RV/r2_drain.sh"
    memwait; timeout 320 nice -n 19 python -X utf8 r2_fuzzvar.py "$BOT" "$ROOT/mut" $1 $2 $3 > "$lf" 2>&1
    echo "fuzzvar $spec rc=$? $(tail -2 "$lf" | head -1 | cut -c1-100) $(date +%H:%M:%S)" >> "$OUT/_progress.txt"
  done ;;
esac
echo "DONE_B $part $(date +%H:%M:%S)" >> "$OUT/_progress.txt"
done
