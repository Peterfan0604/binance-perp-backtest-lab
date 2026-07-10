@echo off
chcp 65001 >nul
set PYTHONIOENCODING=utf-8
cd /d "%~dp0"
echo === research.py (multi-strategy EV research, symbols from qr_data CONFIG) ===
python -u research.py
echo.
echo ===== done. results in research_out\ =====
pause
