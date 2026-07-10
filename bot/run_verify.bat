@echo off
cd /d %~dp0
python paper_trade\paper_trade_executor.py --config config.ini --mode verify
pause
