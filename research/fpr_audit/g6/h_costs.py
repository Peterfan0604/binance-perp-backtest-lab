# -*- coding: utf-8 -*-
import json
import math

import numpy as np
import pandas as pd

from g6common import GL, HERE

res = {}
L = lambda n: 100.0 * math.exp(n * 0.01)
EPS, MK, TK, SL = 0.0002, 0.0002, 0.0005, 0.0002


def mk(t, o, h, l, c):
    b, _ = GL.sanitize_bars(np.asarray(t), np.asarray(o, float), np.asarray(h, float), np.asarray(l, float),
                            np.asarray(c, float))
    return b


t = np.arange(5) * 60_000
o = [100.0, 100.0, L(1) * 1.0003, L(2) * 1.0003, L(3) * 1.0003]
c = o[1:] + [o[-1]]
b = mk(t, o, [max(x, y) for x, y in zip(o, c)], [min(x, y) for x, y in zip(o, c)], c)
sk = GL.skeleton(b, 100.0, 0.01)
ep = GL.walk(sk, 3, b, 100.0, 0.01)
u = 1.0 / (2 * 100.0)
cash = u * L(1) + u * L(2) - 2 * u * L(3) * (1 + EPS)
adv = EPS * u * (L(1) + L(2))
fee = MK * u * (L(1) + L(2))
stop = (TK + SL) * 2 * u * L(3) * (1 + EPS)
res["ex1_stop"] = dict(steps=list(zip(sk["sdir"], sk["slev"])), G_walk=float(ep["G"][0]), G_hand=cash + adv,
                       adv_walk=float(ep["adv"][0]), adv_hand=adv, fee_walk=float(ep["fee"][0]), fee_hand=fee,
                       stop_walk=float(ep["stop"][0]), stop_hand=stop,
                       net_walk=float(ep["G"][0] - ep["adv"][0] - ep["fee"][0] - ep["stop"][0]),
                       net_hand=cash - fee - stop, kind=int(ep["kind"][0]))

t = np.arange(7) * 60_000
o = [100.0, 100.0, L(1) * 1.0003, L(1) * 1.001, L(1) * 1.001, L(1) * 1.001, L(1) * 1.001]
c = o[1:] + [o[-1]]
b = mk(t, o, [max(x, y) for x, y in zip(o, c)], [min(x, y) for x, y in zip(o, c)], c)
sk = GL.skeleton(b, 100.0, 0.01)
ep = GL.walk(sk, 4, b, 100.0, 0.01, windows=[(3, 5)])
u = 1.0 / (3 * 100.0)
px = b["c"][2]
res["ex2_roll"] = dict(steps=list(zip(sk["sdir"], sk["slev"], sk["sbar"])), kinds=ep["kind"].tolist(),
                       G_walk=float(ep["G"][0]), G_hand=u * L(1) - u * px + EPS * u * L(1),
                       stop_walk=float(ep["stop"][0]), stop_hand=(TK + SL) * u * px, end_bar=int(ep["end_bar"][0]))

t = np.array([0, 60_000, 60_000 + 3_600_000])
o = [100.0, 100.0, L(2) * 1.004]
b = mk(t, o, o, o, o)
sk = GL.skeleton(b, 100.0, 0.01)
ep = GL.walk(sk, 8, b, 100.0, 0.01)
u = 1.0 / (7 * 100.0)
res["ex3_gap"] = dict(steps=list(zip(sk["sdir"], sk["slev"], sk["sgap"])), G_walk=float(ep["G"][0]),
                      G_hand=2 * u * o[2] - 2 * u * o[2], adv_walk=float(ep["adv"][0]), fee_walk=float(ep["fee"][0]),
                      fee_hand=MK * 2 * u * o[2])

bars = dict(t=np.arange(5) * 60_000, c=np.array([100.0] * 5), fund_t=np.array([180_000, 180_000 + 60_000]),
            fund_rate=np.array([0.001, 0.001]), fund_mark=np.array([np.nan, np.nan]))
epp = dict(pos_bar=np.array([1, 2, 3]), pos=np.array([0.5, 1.0, -2.0]))
ft, fp = GL.funding_pnl(epp, bars)
res["ex4_funding"] = dict(pnl=fp.tolist(), hand=[-1.0 * 100 * 0.001, -(-2.0) * 100 * 0.001],
                          note="第 1 筆:ft=3 分 → 取第 2 根(t=2 分)後持倉 +1、費率 > 0 多單付 → −0.1;第 2 筆:ft=4 分 → 第 3 根後持倉 −2 → 空單收 +0.2")

for sym in ("CLUSDT", "BZUSDT"):
    f = pd.read_csv(GL.GRID_DIR / ("%s_funding_monthly.csv" % sym))
    ms = f.calc_time.astype("int64")
    off = ms % (4 * 3_600_000)
    g = pd.read_csv(GL.GRID_DIR / ("%s_funding_oct.csv" % sym))
    off2 = g.fundingTime.astype("int64") % (4 * 3_600_000)
    hrs = pd.to_datetime(ms, unit="ms", utc=True).dt.hour.value_counts().sort_index().to_dict()
    res["ex5_%s" % sym] = dict(n=len(f), offset_ms_max=int(off.max()), offset_ms_min=int(off.min()),
                               utc_hours=hrs, interval_hours=f.funding_interval_hours.value_counts().to_dict(),
                               oct_n=len(g), oct_offset_ms_max=int(off2.max()),
                               first=str(pd.to_datetime(ms.min(), unit="ms", utc=True)),
                               last=str(pd.to_datetime(ms.max(), unit="ms", utc=True)),
                               oct_first=str(pd.to_datetime(g.fundingTime.min(), unit="ms", utc=True)))
(HERE / "h_costs.json").write_text(json.dumps(res, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
print(json.dumps(res, ensure_ascii=False, indent=1, default=str))
