@echo off
setlocal
pushd "%~dp0paper_trade"

echo(
echo === [1/4] CI-1#1 parity gate: WS closed bar vs REST  (must PASS) ===
python pt_wsklines.py --parity
if errorlevel 1 goto fail

echo(
echo === [2/4] WS-1 unit tests  (test_pt_wsklines.py) ===
python test_pt_wsklines.py
if errorlevel 1 goto fail

echo(
echo === [3/4] RL-1 rate-gate tests  (test_pt_rategate.py) ===
python test_pt_rategate.py
if errorlevel 1 goto fail

echo(
echo === [4/4] RL-1 wiring tests  (test_rl1_wiring.py) ===
python test_rl1_wiring.py
if errorlevel 1 goto fail

echo(
echo *******************************************************************
echo   OFFLINE GATES ALL GREEN.
echo   Next steps (MANUAL, PAPER mode only - this .bat does NOT run the bot):
echo(
echo    1) guards.json : set  "kline_source": "ws"
echo    2) run ONE paper session; confirm log shows  wsk_seeded  and NO  wsk_unavailable
echo    3) A/B: run the SAME portfolio again with  "kline_source":"rest" ;
echo       require  signal_latest  identical per bar (any divergence -> stay on rest)
echo    4) watch reconnect:  wsk_reconnect -> re-seed, no gap in closed bars
echo(
echo    All of 1-4 clean -> go real.   Rollback = set kline_source back to "rest".
echo    NOTE: RL-1 is already the default-on safe baseline; no flag change needed.
echo *******************************************************************
goto done

:fail
echo(
echo   !!! A GATE FAILED (see above).  Do NOT switch kline_source to "ws".  !!!

:done
popd
echo(
pause
endlocal
