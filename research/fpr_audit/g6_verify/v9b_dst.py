# -*- coding: utf-8 -*-
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
BT = HERE.parents[1]
sys.path.insert(0, str(BT))
import grid_lab as GL

hd = GL.load_hd_wti()
t, c = hd["t"], hd["c"]
et = pd.to_datetime(t, unit="ms", utc=True).tz_convert("America/New_York").tz_localize(None)
hm = et.hour * 60 + et.minute
eia = pd.read_csv(BT / "spot_cache" / "fundamental" / "eia_wti_futures.csv", parse_dates=["date"]).set_index("date")


def snap(h0):
    sel = (hm >= h0 * 60 + 15) & (hm <= h0 * 60 + 29)
    return pd.DataFrame(dict(day=et[sel].normalize(), close=c[sel])).groupby("day").last().close


def mismatch(d):
    y = d.year

    def nth_sun(m, k):
        x = pd.Timestamp(y, m, 1)
        x += pd.Timedelta(days=(6 - x.weekday()) % 7)
        return x + pd.Timedelta(weeks=k - 1)

    def last_sun(m):
        x = pd.Timestamp(y, m, 1) + pd.offsets.MonthEnd(0)
        return x - pd.Timedelta(days=(x.weekday() - 6) % 7)
    us_on, us_off = nth_sun(3, 2), nth_sun(11, 1)
    eu_on, eu_off = last_sun(3), last_sun(10)
    return (us_on <= d < eu_on) or (eu_off <= d < us_off)


S = pd.DataFrame({"s14": snap(14), "s15": snap(15), "s13": snap(13)}).join(eia[["F1", "F2"]], how="inner").dropna()
S = S[(S.F1 > 0) & (S.index < "2023-12-01")]
sp = (S.F2 - S.F1).abs()
S = S[((S.s14 - S.F1).abs() + 0.5 * sp < (S.s14 - S.F2).abs()) | ((S.s15 - S.F1).abs() + 0.5 * sp < (S.s15 - S.F2).abs())]
S["mm"] = [mismatch(d) for d in S.index]
out = {}
for col in ("s13", "s14", "s15"):
    r = (np.log(S[col] / S.F1)).abs()
    out[col] = dict(mismatch_median=float(r[S.mm].median()), mismatch_q90=float(r[S.mm].quantile(0.9)),
                    other_median=float(r[~S.mm].median()), other_q90=float(r[~S.mm].quantile(0.9)),
                    n_mismatch=int(S.mm.sum()), n_other=int((~S.mm).sum()))
by_year = {}
for y in sorted(set(S.index.year)):
    m = S.mm & (S.index.year == y)
    if m.sum() == 0:
        continue
    by_year[int(y)] = dict(n=int(m.sum()), s14_med=float(np.log(S.s14[m] / S.F1[m]).abs().median()),
                           s15_med=float(np.log(S.s15[m] / S.F1[m]).abs().median()))
out["mismatch_by_year"] = by_year
(HERE / "v9b_dst.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
print(json.dumps(out, ensure_ascii=False, indent=1))
