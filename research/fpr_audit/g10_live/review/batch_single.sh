#!/bin/bash
cd "$(dirname "$0")" && source ./env.sh
OUT="$REVIEW_TMP/../logs/single"; mkdir -p "$OUT"
GETK="timeout_pre,503_pre,429,418,m1021,m2015,empty_list,empty_dict,null,html,scramble,nulls,delay20,stale60,stale600"
POSTK="timeout_pre,timeout_post,reset_post,503_pre,503_post,500_unknown,429,418,m1021,m2015,m2019,m4164,m4131,m2021,m4045,m1102,empty_dict,null,html,delay20"
for ep in "$@"; do
  case "$ep" in P_*|D_*) K="$POSTK";; *) K="$GETK";; esac
  for w in W1 W5 W2 W3 W4 W6; do
    TMO=170 py t03_single.py "$ep" "$w" -k "$K" > "$OUT/$ep.$w.log" 2>&1
    echo "$ep $w rc=$? bad=$(grep -c '^!!' "$OUT/$ep.$w.log")" >> "$OUT/_progress.txt"
  done
done
echo "DONE $*" >> "$OUT/_progress.txt"
