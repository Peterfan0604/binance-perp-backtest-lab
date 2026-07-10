@echo off
chcp 65001 >nul
set PYTHONIOENCODING=utf-8
cd /d "%~dp0"
echo === list_stock_contracts.py (dump US-stock perps on Binance) ===
python -u list_stock_contracts.py
echo.
echo ===== done =====
pause
