# -*- coding: utf-8 -*-
import sys
import pnl_reconcile as R

CASES = []
def ck(name, cond):
    CASES.append(bool(cond)); print(("  [PASS] " if cond else "  [FAIL] ") + name)

trades = [
    dict(positionSide="SHORT", realizedPnl="0",     commission="0.04", commissionAsset="USDT", time=1000),
    dict(positionSide="LONG",  realizedPnl="0",     commission="0.03", commissionAsset="USDT", time=1100),
    dict(positionSide="SHORT", realizedPnl="-2.07", commission="0.04", commissionAsset="USDT", time=2000),
    dict(positionSide="LONG",  realizedPnl="0.02",  commission="0.03", commissionAsset="USDT", time=2100),
]
short = R.aggregate_realized_by_side(trades, "SHORT")
lng   = R.aggregate_realized_by_side(trades, "LONG")
ck("SHORT realized == -2.07 (未併帳)", abs(short["realized_pnl"] - (-2.07)) < 1e-9)
ck("LONG realized == +0.02 (未併帳)",  abs(lng["realized_pnl"] - 0.02) < 1e-9)
ck("兩側相加守恆 == -2.05",             abs((short["realized_pnl"] + lng["realized_pnl"]) - (-2.05)) < 1e-9)
ck("SHORT reconciled True",             short["reconciled"] is True)
ck("SHORT commission 進+出=0.08",       abs(short["commission"] - 0.08) < 1e-9)

lag = [dict(positionSide="SHORT", realizedPnl="0", commission="0.04", commissionAsset="USDT", time=1000)]
ck("lag: 只有進場成交 -> reconciled False", R.aggregate_realized_by_side(lag, "SHORT")["reconciled"] is False)

bnb = [dict(positionSide="SHORT", realizedPnl="-2.07", commission="0.001", commissionAsset="BNB", time=2000)]
rb = R.aggregate_realized_by_side(bnb, "SHORT")
ck("BNB 手續費不混入 USDT + 標記", rb["commission"] == 0.0 and rb["n_nonusdt_commission"] == 1 and rb["reconciled"] is True)

ow = [dict(positionSide="BOTH", realizedPnl="-1.0", commission="0.02", commissionAsset="USDT", time=2000)]
ck("one-way BOTH 全計", abs(R.aggregate_realized_by_side(ow, None)["realized_pnl"] - (-1.0)) < 1e-9)

ck("非 list 輸入 -> reconciled False", R.aggregate_realized_by_side(None, "SHORT")["reconciled"] is False)

npass = sum(CASES)
print("realized_attribution: %d/%d 通過" % (npass, len(CASES)))
sys.exit(0 if npass == len(CASES) else 1)
