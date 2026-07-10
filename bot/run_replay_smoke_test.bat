@echo off
cd /d %~dp0
python paper_trade\paper_trade_executor.py --mode replay --max-bars 5000 --replay-sleep 0
pause
