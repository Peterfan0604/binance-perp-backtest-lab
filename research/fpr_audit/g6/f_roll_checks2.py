# -*- coding: utf-8 -*-
import json
import numpy as np, pandas as pd
from g6common import GL, load_hd_cached, HERE
eia = pd.read_csv(GL.EIA_FILE, parse_dates=["date"]).set_index("date")
hol = GL._nymex_holidays()
res = dict(no_switch_on_E=0, switch_on_E=0, ambiguous=0, no_switch_on_E1=0, switch_on_E1=0)
det = []
for p in pd.period_range("2010-11", "2024-03", freq="M"):
    E = GL.cl_expiry(p.to_timestamp(), hol)
    if E not in eia.index: continue
    i = eia.index.get_loc(E)
    if i < 1 or i + 1 >= len(eia): continue
    pv, cu, nx = eia.iloc[i - 1], eia.iloc[i], eia.iloc[i + 1]
    s_prev12, s_prev23 = pv.F2 - pv.F1, pv.F3 - pv.F2
    s_E = cu.F2 - cu.F1
    if not np.isfinite([s_prev12, s_prev23, s_E]).all(): continue
    if abs(s_prev12 - s_prev23) < 0.05: res["ambiguous"] += 1; continue
    on_E = "switch_on_E" if abs(s_E - s_prev23) < abs(s_E - s_prev12) else "no_switch_on_E"
    res[on_E] += 1
    s_E23 = cu.F3 - cu.F2
    s_N = nx.F2 - nx.F1
    if abs(s_E - s_E23) >= 0.05:
        res["switch_on_E1" if abs(s_N - s_E23) < abs(s_N - s_E) else "no_switch_on_E1"] += 1
    det.append(dict(E=str(E.date()), s_prev12=round(s_prev12, 2), s_prev23=round(s_prev23, 2), s_E=round(s_E, 2), verdict=on_E))
bars, W = load_hd_cached()
t = bars["t"]
dt = np.diff(t) / 60000
yr = pd.to_datetime(t[1:], unit="ms", utc=True).year
g = pd.DataFrame(dict(yr=yr, gt5=(dt > 5), m30_180=(dt >= 30) & (dt <= 180), d5_30=(dt > 5) & (dt < 30)))
per_year = g.groupby("yr")[["gt5", "m30_180", "d5_30"]].sum().astype(int)
bars_per_year = pd.Series(yr).value_counts().sort_index()
per_year["bars"] = bars_per_year.values
out = dict(eia_switch=res, eia_detail_first=det[:6], gaps_by_year=per_year.reset_index().to_dict("records"))
(HERE / "f_roll_checks2.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
print(json.dumps(res)); print(per_year.to_string())
