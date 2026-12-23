export QR_RESEARCH_DIR="C:/Users/peter/Documents/Claude/Projects/Financial Analysis/binanceTradeGUI/backtst"
export PT_DIR="C:/Users/peter/.claude/jobs/4cc411d4/tmp/review_g10/head/paper_trade"
export REVIEW_TMP="C:/Users/peter/.claude/jobs/4cc411d4/tmp/review_g10/run"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
memwait() { while :; do f=$(powershell -NoProfile -Command "(Get-CimInstance Win32_OperatingSystem).FreePhysicalMemory" 2>/dev/null | tr -d '\r '); case "$f" in ''|*[!0-9]*) break;; esac; [ "$f" -ge 1572864 ] && break; echo "$(date +%H:%M:%S) 可用記憶體 ${f} KB < 1.5 GB,等 30 秒" >> "$REVIEW_TMP/../memwait.log"; sleep 30; done; }
py() { memwait; timeout "${TMO:-100}" nice -n 19 python -X utf8 "$@"; }
