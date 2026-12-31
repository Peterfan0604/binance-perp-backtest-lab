@echo off
chcp 65001 >nul
set PYTHONIOENCODING=utf-8
cd /d "%~dp0paper_trade"
echo ============================================================
echo   REAL ORDER MODE - sends LIVE orders using config.ini API key
echo   Confirm before continuing:
echo     1) API key rotated, WITHDRAWAL DISABLED, IP whitelisted
echo     2) config.ini [discord] webhook is set
echo     3) Account funded - START WITH MINIMUM SIZE
echo   Portfolio: listing_short_only.json = G4 listing short ONLY (no Champion lanes)
echo   Press Ctrl+C now to abort, or
echo ============================================================
pause
title live_trader REAL (listing short only)
python -u live_trader.py --mode real --interval 60 --portfolio listing_short_only.json
pause
