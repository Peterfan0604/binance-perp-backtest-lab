#!/bin/bash
cd "$(dirname "$0")" && source ./r2_env.sh
OUT="$REVIEW_TMP/../$LOGS/ra"; mkdir -p "$OUT"
run() { name="$1"; shift; TMO="${TMO:-170}" py "$@" > "$OUT/$name.log" 2>&1; echo "$name rc=$? $(date +%H:%M:%S)" >> "$OUT/_progress.txt"; }
for c in ext wrong stale more misc; do run recon_$c r2_t20_recon.py $c; done
run combo r2_t26_combo.py
run data2 r2_t27_data.py
for c in a b c d; do run auth_$c r2_t21_auth.py $c; done
for c in same restart offline keepalive direct; do run us_$c r2_t22_userstream.py $c; done
for c in hold dec ext; do run rate_$c r2_t23_rate.py $c; done
for c in real fake; do run ks_$c r2_t24_ks.py $c; done
run f2_cut t04_cut_reject.py
for c in 反向 歸零 減倉 加碼; do TMO=300 run f2_win_$c r2_t25_f2win.py $c; done
run f6_dup t05_dup.py
run f3_posread t15_posread.py
run f4_dbg t17_dbg.py
for c in risk trigger soft 2021 cap band swap; do run stop_$c t06_stop.py $c; done
for c in seq close4164 flat4164 open4164; do run small_$c t07_small.py $c; done
run data t12_data.py
for c in late miss dst closure y2028; do run timing_$c t14_timing.py $c; done
for c in both switch_to_avg b1_pending switch_to_b1 both_hold; do run b1_$c t08_b1.py $c; done
for c in ks pause reconcile botks; do run acct_$c t09_acct.py $c; done
run misc t16_misc.py dry off sweep forced
run sig_real1 t13_signal.py real 70 11
run sig_real2 t13_signal.py real 70 12
run sig_real3 t13_signal.py real 70 13
run sig_full t13_signal.py full 60 14
run sig_synth1 t13_signal.py synth 40 11
run sig_synth2 t13_signal.py synth 40 12
run normal_real t02_normal.py
run yf_look t12_live.py look
echo "DONE_A $(date +%H:%M:%S)" >> "$OUT/_progress.txt"
