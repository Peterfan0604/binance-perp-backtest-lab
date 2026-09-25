@echo off
chcp 65001 >nul
set PYTHONIOENCODING=utf-8
cd /d "%~dp0paper_trade"
echo ============================================================
echo   feedback_loop - degradation / TCA / CI-2 monitor auto-refresh
echo   ALERT-ONLY: no orders, never touches champion or guards.
echo   Discord push via config.ini [discord] webhook (or env DISCORD_WEBHOOK).
echo   Every 6h: live_degradation + tca_slippage (offline; does NOT
echo     rewrite research_out/tca_cost_table.json unless --export-table);
echo   every 24h: research monitor_lanes (it writes its own
echo     research_out/lane_monitor_latest.json + ledger/*.csv).
echo   Liveness = the 24h Discord push. No watchdog reads
echo     logs/feedback_heartbeat.json; no auto-restart here, so put
echo     this .bat in the startup list. Ctrl+C to stop.
echo ============================================================
title feedback_loop
python -u feedback_loop.py --mode real --interval-h 6
pause
