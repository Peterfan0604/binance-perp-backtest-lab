#!/bin/bash
cd "$(dirname "$0")" && source ./r2_env.sh
Q="$REVIEW_TMP/../$LOGS/rq"; mkdir -p "$Q"; touch "$Q/queue.txt"
n=$(cat "$Q/queue.n" 2>/dev/null || echo 0)
while :; do
  line=$(sed -n "$((n+1))p" "$Q/queue.txt")
  [ -z "$line" ] && break
  n=$((n+1)); echo "$n" > "$Q/queue.n"
  set -- $line; name="$1"; tmo="$2"; shift 2
  TMO="$tmo" py "$@" > "$Q/$name.log" 2>&1
  echo "$name rc=$? $(date +%H:%M:%S)" >> "$Q/_progress.txt"
done
