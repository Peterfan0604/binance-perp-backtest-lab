@echo off
chcp 65001 >nul
set PYTHONIOENCODING=utf-8
cd /d "%~dp0paper_trade"
title paper_live_stock (US-stock trend/momentum)
python -u paper_live_stock.py
pause
