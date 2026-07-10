@echo off
chcp 65001 >nul
set PYTHONIOENCODING=utf-8
cd /d "C:\Users\peter\Documents\Claude\Projects\Financial Analysis\binanceTradeGUI\backtst"
echo ===START=== > run_opts_log.txt
python --version >> run_opts_log.txt 2>&1
echo --- run_options.py (US-stock perps, options angle) --- >> run_opts_log.txt
python -u run_options.py --symbols TSLAUSDT NVDAUSDT METAUSDT AAPLUSDT MSFTUSDT AVGOUSDT --intervals 15m 1h --days 720 >> run_opts_log.txt 2>&1
echo ===DONE=== >> run_opts_log.txt
