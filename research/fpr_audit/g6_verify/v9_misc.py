# -*- coding: utf-8 -*-
import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
BT = HERE.parents[1]
sys.path.insert(0, str(BT))
sys.path.insert(0, str(HERE))
import v2_indep_grid as V
import grid_lab as GL

out = {}
hd = GL.load_hd_wti()
wms, _ = GL.roll_windows_wti(hd)
W = V.bars_from_windows(hd["t"], wms)
acc, keys, _, _ = V.hd_family(bars=hd, wins=W, verbose=False)
k = np.asarray(keys)
for K in (8, 16):
    P = acc[K]["main"]
    G, N = P.G.to_numpy(), P.N.to_numpy()
    m20 = (k // 100) == 2020
    m3 = np.isin(k, [202003, 202004, 202005])
    out["K%d" % K] = dict(
        full=dict(ann_gross=12 * G.mean(), ann_net=12 * N.mean(), months=len(G)),
        ex2020=dict(ann_gross=12 * G[~m20].mean(), ann_net=12 * N[~m20].mean(), months=int((~m20).sum())),
        ex2020_03_05=dict(ann_gross=12 * G[~m3].mean(), ann_net=12 * N[~m3].mean(), months=int((~m3).sum())),
        share_of_total_G_from_2020=float(G[m20].sum() / G.sum()),
        share_of_total_G_from_2020_03_05=float(G[m3].sum() / G.sum()))
print(json.dumps(out, indent=1), flush=True)

t, c = hd["t"], hd["c"]
et = pd.to_datetime(t, unit="ms", utc=True).tz_convert("America/New_York").tz_localize(None)
hm = et.hour * 60 + et.minute
sel = (hm >= 14 * 60 + 15) & (hm <= 14 * 60 + 29)
snap = pd.DataFrame(dict(day=et[sel].normalize(), close=c[sel], et=et[sel])).groupby("day").last()
eia = pd.read_csv(BT / "spot_cache" / "fundamental" / "eia_wti_futures.csv", parse_dates=["date"]).set_index("date")
J = snap.join(eia[["F1", "F2"]], how="inner").loc["2015-02-20":"2015-03-31"]
J["vsF1_%"] = 100 * np.log(J.close / J.F1)
J["vsF2_%"] = 100 * np.log(J.close / J.F2)
J["follows"] = np.where(J["vsF1_%"].abs() < J["vsF2_%"].abs(), "F1", "F2")
J.index.name = "day"
out["mar2015"] = J.reset_index().assign(day=lambda d: d.day.dt.strftime("%Y-%m-%d"),
                                        et=lambda d: d.et.dt.strftime("%H:%M")).to_dict(orient="records")
print(J.round(3).to_string(), flush=True)

pb, F = V.load_perp_own("CLUSDT")
wp = V.bars_from_windows(pb["t"], [(a, b) for a, b, _ in V.perp_windows_ms(int(pb["t"][0]), int(pb["t"][-1]))])
M, _ = V.run_engine(pb["t"], pb["o"], pb["h"], pb["l"], pb["c"], 0.02, 0.0, (16,), wp, log_pos=True)
fu = V.funding_own(M[0], pb, F)
fu["rate"] = F.rate.to_numpy()
cc = float(np.corrcoef(fu.pos, fu.rate)[0, 1])
out["clusdt_K16_phase0"] = dict(corr_pos_rate=cc, mean_pos=float(fu.pos.mean()), mean_rate=float(fu.rate.mean()),
                                share_short=float((fu.pos < 0).mean()), share_long=float((fu.pos > 0).mean()),
                                mean_rate_when_short=float(fu.rate[fu.pos < 0].mean()),
                                mean_rate_when_long=float(fu.rate[fu.pos > 0].mean()),
                                fund_sum=float(fu.pnl.sum()))
print(json.dumps(out["clusdt_K16_phase0"], indent=1))
(HERE / "v9_misc.json").write_text(json.dumps(out, ensure_ascii=False, indent=1, default=float), encoding="utf-8")
