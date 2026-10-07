# -*- coding: utf-8 -*-
import json
import math
from pathlib import Path

import numpy as np

ROOT = Path(r"C:\Users\peter\Documents\Claude\Projects\Financial Analysis")
BT = ROOT / "binanceTradeGUI" / "backtst"
PANEL = BT / "spot_cache" / "equity_ev" / "panel.npz"
FUND = BT / "spot_cache" / "equity_ev" / "perp_funding.json"
HYPO = BT / "spot_cache" / "hypo"
OUT = BT / "research_out" / "hypo_lab"
COV = ROOT / "research_kit" / "coverage_history.jsonl"

COST = 0.0007


def load_results():
    return json.loads((OUT / "results.json").read_text(encoding="utf-8"))


def load_panel():
    z = np.load(PANEL, allow_pickle=False)
    return {k: z[k] for k in z.files}


def funding_ann():
    d = json.loads(FUND.read_text(encoding="utf-8"))["funding"]
    out = {}
    for sym, rows in d.items():
        rows = sorted(rows)
        if len(rows) < 2:
            continue
        span = (rows[-1][0] - rows[0][0]) / 86400000.0
        if span < 7:
            continue
        out[sym[:-4] if sym.endswith("USDT") else sym] = sum(r[1] for r in rows) / span * 365.0
    med = float(np.median(list(out.values())))
    return out, med


def load_yahoo(name):
    d = json.loads((HYPO / (name + "_1d.json")).read_text(encoding="utf-8"))
    dates = np.array([r[0] for r in d["rows"]], dtype="datetime64[D]")
    adj = np.array([r[1] for r in d["rows"]], float)
    cl = np.array([r[2] for r in d["rows"]], float)
    return dates, adj, cl, d


def rel(a, b):
    if a is None or b is None:
        return float("nan")
    if a == b:
        return 0.0
    return abs(a - b) / max(abs(a), abs(b), 1e-300)


def drop_top(x, frac=0.05):
    x = np.sort(np.asarray(x, float))
    k = int(math.floor(len(x) * frac))
    return float(x[: len(x) - k].mean())
