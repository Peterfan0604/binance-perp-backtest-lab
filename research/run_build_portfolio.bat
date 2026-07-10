@echo off
chcp 65001 >nul
set PYTHONIOENCODING=utf-8
cd /d "%~dp0"
echo === build_portfolio.py (low-correlation multi-strategy portfolio) ===
python -u build_portfolio.py
echo.
echo ===== done. portfolio in research_out\ =====
pause
