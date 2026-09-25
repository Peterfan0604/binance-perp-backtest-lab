@echo off
chcp 65001 >nul
set PYTHONIOENCODING=utf-8
cd /d "C:\Users\peter\source\repos\CryptoTrade\CryptoTrade_papertrade\paper_trade"
title live_trader PAPER (Challenger)
python -u live_trader.py --mode paper --portfolio "C:\Users\peter\Documents\Claude\Projects\Financial Analysis\binanceTradeGUI\backtst\research_out\stock_portfolio.json" --interval 60
pause
