@echo off
chcp 65001 >nul
set PYTHONIOENCODING=utf-8
cd /d "C:\Users\peter\source\repos\CryptoTrade\CryptoTrade_papertrade\paper_trade"
echo ============================================================
echo   REAL ORDER MODE - sends LIVE orders using config.ini API key
echo   Confirm before continuing:
echo     1) API key rotated, WITHDRAWAL DISABLED, IP whitelisted
echo     2) config.ini [discord] webhook is set
echo     3) Account funded - START WITH MINIMUM SIZE
echo   Press Ctrl+C now to abort, or
echo ============================================================
pause
title live_trader REAL
python -u live_trader.py --mode real --interval 60
pause
