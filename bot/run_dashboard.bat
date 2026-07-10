@echo off
cd /d %~dp0
python paper_trade\live_dashboard.py --port 8765
pause
