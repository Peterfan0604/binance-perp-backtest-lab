@echo off
chcp 65001 >nul
set PYTHONIOENCODING=utf-8
cd /d "%~dp0"
echo === qr_collect.py (Binance perp RAW market-data collector) ===
echo === PUBLIC READ-ONLY ^| store-only ^| never trades ^| no API key ===
echo.
echo Examples:
echo   run_collect.bat --selftest                    offline self-check (no network)
echo   run_collect.bat                               one snapshot pass, default 5 symbols
echo   run_collect.bat --interval 60 --duration 3600  poll every 60s for 1 hour
echo   run_collect.bat --backfill-days 30 --tf 1h     backfill mark/index klines
echo   run_collect.bat --qa                          health-check collected raw\ files
echo.
python -u qr_collect.py %*
echo.
echo ===== done. raw data in data_cache\raw\ =====
pause
