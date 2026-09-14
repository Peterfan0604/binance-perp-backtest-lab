@echo off
chcp 65001 >nul
cd /d "%~dp0"
python pnl_web.py
pause
