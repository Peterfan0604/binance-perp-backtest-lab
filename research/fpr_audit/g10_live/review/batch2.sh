#!/bin/bash
cd "$(dirname "$0")" && source "${ENVF:-./env.sh}"
OUT="$REVIEW_TMP/../${LOGS:-logs}/b2"; mkdir -p "$OUT"
run() { name="$1"; shift; TMO="${TMO:-150}" py "$@" > "$OUT/$name.log" 2>&1; echo "$name rc=$? $(date +%H:%M:%S)" >> "$OUT/_progress.txt"; }
run yf_fetch t12_live.py fetch
run yf_look t12_live.py look
run sig_real1 t13_signal.py real 70 1
run sig_real2 t13_signal.py real 70 2
run sig_real3 t13_signal.py real 70 3
run sig_full t13_signal.py full 60 4
run sig_synth1 t13_signal.py synth 40 1
run sig_synth2 t13_signal.py synth 40 2
run data t12_data.py
run cut t04_cut_reject.py
run dup t05_dup.py
for c in risk trigger soft 2021 cap band swap; do run stop_$c t06_stop.py $c; done
for c in seq close4164 flat4164 open4164; do run small_$c t07_small.py $c; done
for c in late miss dst closure y2028; do run timing_$c t14_timing.py $c; done
for c in both switch_to_avg b1_pending switch_to_b1 both_hold; do run b1_$c t08_b1.py $c; done
for c in ks pause reconcile botks; do run acct_$c t09_acct.py $c; done
echo "DONE $(date +%H:%M:%S)" >> "$OUT/_progress.txt"
