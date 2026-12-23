#!/bin/bash
cd "$(dirname "$0")" && source ./r3_env.sh
RV="$(pwd)"; ROOT="$REVIEW_TMP/.."; OUT="$ROOT/$LOGS/rb"; SG="$ROOT/$LOGS/single"; RA="$ROOT/$LOGS/ra"
mkdir -p "$OUT" "$SG" "$RA" "$ROOT/mut"
BOT="$ROOT/head3/paper_trade"
ok() { [ -f "$1" ] && grep -q "$2" "$1"; }
note() { echo "$* $(date +%H:%M:%S)" >> "$OUT/_progress.txt"; }
run() { nm="$1"; shift; ok "$RA/$nm.log" "" && [ -s "$RA/$nm.done" ] && return; "$RV/r3_drain.sh"; TMO="${TMO:-170}" py "$@" > "$RA/$nm.log" 2>&1; echo "$?" > "$RA/$nm.done"; echo "$nm rc=$(cat "$RA/$nm.done") $(date +%H:%M:%S)" >> "$RA/_progress.txt"; }
GETK="timeout_pre,503_pre,429,418,m1021,m2015,empty_list,empty_dict,null,html,scramble,nulls,delay20,stale60,stale600,zeros,double,half,onerow,wrongsym"
POSTK="timeout_pre,timeout_post,reset_post,503_pre,503_post,500_unknown,429,418,m1021,m2015,m2019,m4164,m4131,m2021,m4045,m1102,empty_dict,null,html,delay20"
cell() { ep="$1"; w="$2"; case "$ep" in P_*|D_*) K="$POSTK";; *) K="$GETK";; esac
  lg="$SG/$ep.$w.log"
  if [ -f "$lg" ] && tail -1 "$lg" | grep -q "^secs"; then return; fi
  "$RV/r3_drain.sh"
  TMO=170 py t03_single.py "$ep" "$w" -k "$K" > "$lg" 2>&1
  echo "$ep $w rc=$? bad=$(grep -c '^!!' "$lg") $(date +%H:%M:%S)" >> "$SG/_progress.txt"; }
for part in "$@"; do
case "$part" in
tests)
  if ! ok "$OUT/their_nofuzz.log" "selftest"; then
    (cd "$BOT" && memwait; AVG_FUZZ=0 timeout 280 nice -n 19 python -X utf8 test_soxl_avg.py > "$OUT/their_nofuzz.log" 2>&1)
    note "their_nofuzz $(tail -1 "$OUT/their_nofuzz.log" | cut -c1-60)"
  fi ;;
repro)
  for c in A B B0 C E P B2; do run flat_$c r2_t28_flat.py $c; done
  for c in ext wrong stale more misc; do run recon_$c r2_t20_recon.py $c; done
  run combo r2_t26_combo.py
  for c in real fake; do run ks_$c r2_t24_ks.py $c; done
  run ksflat r2_t29_ksflat.py
  run f2_cut t04_cut_reject.py
  for c in 反向 歸零 減倉 加碼; do TMO=300 run f2_win_$c r2_t25_f2win.py $c; done
  for c in a b c d; do run auth_$c r2_t21_auth.py $c; done
  run f6_dup t05_dup.py
  run f3_posread t15_posread.py
  run f4_dbg t17_dbg.py
  for c in risk trigger soft 2021 cap band swap; do run stop_$c t06_stop.py $c; done
  for c in seq close4164 flat4164 open4164; do run small_$c t07_small.py $c; done
  for c in both switch_to_avg b1_pending switch_to_b1 both_hold; do run b1_$c t08_b1.py $c; done
  for c in ks pause reconcile botks; do run acct_$c t09_acct.py $c; done
  run misc t16_misc.py dry off sweep forced
  run normal_real t02_normal.py
  for c in hold dec ext; do run rate_$c r2_t23_rate.py $c; done ;;
tfuzz)
  for a in 0 120 240 360 480 600 720 840 960 1080 1200 1320; do
    lg="$OUT/their_fuzz_$a.log"; ok "$lg" "selftest" && continue
    n=120; [ "$a" = 1320 ] && n=60
    "$RV/r3_drain.sh"
    (cd "$BOT" && memwait; AVG_ONLY=隨機 AVG_FUZZ=$n AVG_FUZZ_FROM=$a timeout 280 nice -n 19 python -X utf8 test_soxl_avg.py > "$lg" 2>&1)
    note "their_fuzz $a $(tail -1 "$lg" | cut -c1-50)"
  done ;;
matrix)
  for ep in P_ORDER P_ALGO G_POS G_ORDER G_ACCOUNT G_ALGO D_ALGO G_TRADES; do
    for w in W1 W5 W2 W3 W4 W6 W7 W8 W9; do cell $ep $w; done
  done ;;
dyn)
  for ep in G_POS G_ORDER G_ALGO G_ACCOUNT G_TRADES; do for w in A1 A2c A2; do cell $ep $w; done; done
  for ep in G_OPENALGOS G_PRICE; do for w in W1 W5 W2 W3 W4 W6 A1; do cell $ep $w; done; done ;;
fuzz)
  for a in 0 8 16 24 32 40 48 56 64 72 80 88 96 104 112 120 200 208 216 224; do
    lg="$OUT/fuzz_$a.log"; ok "$lg" "^種子" && continue
    "$RV/r3_drain.sh"
    TMO=170 py t11_fuzz.py $a 8 > "$lg" 2>&1
    note "fuzz $a rc=$? bad=$(grep -c '^!!' "$lg")"
  done ;;
crash)
  seg() { sc="$1"; lo="$2"; hi=$((lo + 79)); lg="$OUT/crash_${sc}_$lo.log"
    ok "$lg" "實際當機" && return
    "$RV/r3_drain.sh"
    TMO=170 py t10_crash.py $sc $lo $hi > "$lg" 2>&1
    note "crash $sc $lo rc=$? $(tail -1 "$lg" | cut -c1-150)"; }
  for sc in cut rev swap close; do
    for lo in 1 81 161 241 321 401 481 561 641 721 801; do
      seg $sc $lo
      if grep -q "實際當機 0 次" "$OUT/crash_${sc}_$lo.log"; then break; fi
    done
  done
  for lo in 481 561 641 721 801 881 961 1041 1121 1201 1281 1361 1441; do
    seg stopfill $lo
    if grep -q "實際當機 0 次" "$OUT/crash_stopfill_$lo.log"; then break; fi
  done
  for sc in open add; do
    for lo in 1 81 161 241 321 401 481 561 641 721 801; do
      seg $sc $lo
      if grep -q "實際當機 0 次" "$OUT/crash_${sc}_$lo.log"; then break; fi
    done
  done
  seg real 81; seg real 161 ;;
theirs)
  for k in 240 243 246 249 252 255 258 261 264 266 267 268 270 273 276 279 282 285 288 291 294 297 300 303 306 309 312 315 318 321 323 324 325 326; do
    lg="$OUT/theirs_$k.log"; ok "$lg" "^第" && continue
    "$RV/r3_drain.sh"
    memwait; timeout 900 nice -n 19 python -X utf8 ../mutants.py "$BOT" "$ROOT/mut" $k 1 > "$lg" 2>&1
    note "theirs $k rc=$? $(head -1 "$lg" | cut -c1-120)"
  done ;;
esac
"$RV/r3_drain.sh"
note "DONE $part"
done
