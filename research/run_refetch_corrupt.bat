@echo off
chcp 65001 >nul
set PYTHONIOENCODING=utf-8
cd /d "%~dp0"
echo === refetch_corrupt.py (re-fetch 5 corrupt K-line caches + verify) ===
python -u refetch_corrupt.py
echo.
echo ===== done. see refetch_result.json =====
pause
