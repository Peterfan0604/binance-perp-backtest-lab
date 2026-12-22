export QR_RESEARCH_DIR="C:/Users/peter/Documents/Claude/Projects/Financial Analysis/binanceTradeGUI/backtst"
export PT_DIR="C:/Users/peter/.claude/jobs/4cc411d4/tmp/review_g10/head/paper_trade"
export REVIEW_TMP="C:/Users/peter/.claude/jobs/4cc411d4/tmp/review_g10/run"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
py() { timeout "${TMO:-100}" nice -n 19 python -X utf8 "$@"; }
