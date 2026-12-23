#!/bin/bash
cd "$(dirname "$0")" && source "${ENVF:-./env.sh}"
OUT="$REVIEW_TMP/../${LOGS:-logs}/single"; mkdir -p "$OUT"
GETK="timeout_pre,503_pre,429,418,m1021,m2015,empty_list,empty_dict,null,html,scramble,nulls,delay20,stale60,stale600${EXTRA_GETK:+,$EXTRA_GETK}"
POSTK="timeout_pre,timeout_post,reset_post,503_pre,503_post,500_unknown,429,418,m1021,m2015,m2019,m4164,m4131,m2021,m4045,m1102,empty_dict,null,html,delay20"
for ep in "$@"; do
  case "$ep" in P_*|D_*) K="$POSTK";; *) K="$GETK";; esac
  for w in W1 W5 W2 W3 W4 W6 $EXTRA_W; do
    if [ -f "$OUT/$ep.$w.log" ] && tail -1 "$OUT/$ep.$w.log" | grep -q "^secs"; then continue; fi
    [ "$LOGS" = "logs2" ] && [ -x ./r2_drain.sh ] && ./r2_drain.sh
    TMO=170 py t03_single.py "$ep" "$w" -k "$K" > "$OUT/$ep.$w.log" 2>&1
    echo "$ep $w rc=$? bad=$(grep -c '^!!' "$OUT/$ep.$w.log")" >> "$OUT/_progress.txt"
  done
done
echo "DONE $*" >> "$OUT/_progress.txt"
