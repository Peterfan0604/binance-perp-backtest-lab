@echo off
chcp 65001 >nul
set PYTHONIOENCODING=utf-8
cd /d "%~dp0"
echo === backtest.py (legacy single-strategy backtest; symbol hardcoded at top of .py) ===
python -u backtest.py
echo.
echo ===== done =====
pause
