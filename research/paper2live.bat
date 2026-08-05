@echo off
cd /d "%~dp0"
python gen_research_lanes.py --to live --risk-pct 0.01 %*
pause
