# -*- coding: utf-8 -*-
import os
import sys
import time

import paper_live as pl

pl.PORTFOLIO = os.path.join(
    r"C:\Users\peter\Documents\Claude\Projects\Financial Analysis\binanceTradeGUI\backtst",
    "research_out", "stock_portfolio.json")
pl.STATE_PATH = os.path.join(pl.LOG_DIR, "paper_stock_state.json")
pl.LOG_PATH = os.path.join(pl.LOG_DIR, "paper_stock_log.jsonl")
pl.HEARTBEAT_PATH = os.path.join(pl.LOG_DIR, "paper_stock_heartbeat.json")


def main():
    if not os.path.exists(pl.PORTFOLIO):
        print(f"找不到 {pl.PORTFOLIO}"); sys.exit(1)
    specs = pl.load_specs()
    print(f"paper_live_stock: {len(specs)} 條美股趨勢/動能 lane")
    for s in specs:
        print(f"  - {s['id']} ({s['symbol']} {s['timeframe']} {s['strategy']} side={s.get('side')})")
    st = pl.load_state()
    while True:
        hb = pl.tick_all(specs, st)
        print(f"[{hb['ts']}] tick; " +
              " | ".join(f"{l['lane']}:eq{l['equity']}{'*' if l['in_position'] else ''}"
                         for l in hb["lanes"]))
        time.sleep(60)


if __name__ == "__main__":
    main()
