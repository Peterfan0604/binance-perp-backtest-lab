@echo off
chcp 65001 >nul
set PYTHONIOENCODING=utf-8
cd /d "%~dp0"
echo === monitor_lanes.py (Champion 各 lane 退化偵測 + 過擬合稽核;只告警、不下單、不連網) ===
python -u monitor_lanes.py
echo.
echo ===== done. 輸出寫入 research_out\lane_monitor_latest.json(視窗保持開啟,按任意鍵關閉) =====
pause
