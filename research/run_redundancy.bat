@echo off
chcp 65001 >nul
set PYTHONIOENCODING=utf-8
cd /d "%~dp0"
python -u redundancy_report.py --iter-tag "manual" --md "research_out\champion_redundancy_latest.md"
echo.
pause
