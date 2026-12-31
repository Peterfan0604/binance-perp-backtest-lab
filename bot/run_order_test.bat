@echo off
chcp 65001 >nul
set PYTHONIOENCODING=utf-8
cd /d "%~dp0"
python -u order_test.py
echo.
echo ===== done. result also in logs\order_test_out.txt =====
pause
