@echo off
chcp 65001 >nul
set PYTHONIOENCODING=utf-8
cd /d "%~dp0"
echo === backtest_v3_optimizer.py (param optimizer; symbol hardcoded at top of .py) ===
python -u backtest_v3_optimizer.py
echo.
echo ===== done =====
pause
