# -*- coding: utf-8 -*-
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
BT = HERE.parents[1]
sys.path.insert(0, str(BT))
sys.path.insert(0, str(HERE))
import v2_indep_grid as V
import grid_lab as GL

t0 = time.time()
hd = GL.load_hd_wti()
wms, tab = GL.roll_windows_wti(hd)
t, c = hd["t"], hd["c"]
et = pd.to_datetime(t, unit="ms", utc=True).tz_convert("America/New_York").tz_localize(None)
hm = et.hour * 60 + et.minute
sel = (hm >= 14 * 60 + 15) & (hm <= 14 * 60 + 29)
snap = pd.DataFrame(dict(day=et[sel].normalize(), close=c[sel], t=t[sel])).groupby("day").last()
eia = pd.read_csv(BT / "spot_cache" / "fundamental" / "eia_wti_futures.csv", parse_dates=["date"]).set_index("date")
J = snap.join(eia[["F1", "F2", "F3"]], how="inner").dropna(subset=["F1", "F2"])
J = J[(J.F1 > 0) & (J.F2 > 0)]
days = list(J.index)

tab = tab[tab.status.isin(["ok", "fallback"])].reset_index(drop=True)
tab["E"] = pd.to_datetime(tab.E)
tab["d1"] = pd.to_datetime(tab.d1)
tab["d2"] = pd.to_datetime(tab.d2)
win_rows = []
for _, r in tab.iterrows():
    win_rows.append((r.E, r.d1, r.d2))
win_rows.sort()


def regime(d):
    for E, d1, d2 in win_rows:
        if d <= d1:
            return "pre", E
        if d1 < d < d2:
            return "in", E
        if d2 <= d <= E + pd.Timedelta(days=40):
            nxt = [w for w in win_rows if w[0] > E]
            if nxt and d > nxt[0][1]:
                continue
            return "post", E
    return "none", None


def contract_px(row, d, state, E):
    if state == "pre":
        return row.F1, row.F1
    if state == "post":
        if d < E:
            return row.F2, row.F2
        if d == E:
            return row.F2, row.F1
        return row.F1, row.F1
    return np.nan, np.nan


rows = []
prev = None
for d in days:
    st, E = regime(d)
    r = J.loc[d]
    a, b = contract_px(r, d, st, E)
    rows.append(dict(day=d, state=st, E=E, cfd=r.close, px_main=a, px_alt=b, F1=r.F1, F2=r.F2))
D = pd.DataFrame(rows)
D["basis_main"] = np.log(D.cfd) - np.log(D.px_main)
D["basis_alt"] = np.log(D.cfd) - np.log(D.px_alt)
D["spread"] = np.log(D.F2) - np.log(D.F1)
res = []
for i in range(1, len(D)):
    p, q = D.iloc[i - 1], D.iloc[i]
    if p.state in ("in", "none") or q.state in ("in", "none") or p.E != q.E or p.state != q.state:
        continue
    if (q.day - p.day).days > 6:
        continue
    r_cfd = math.log(q.cfd / p.cfd)
    cands = []
    for pp in (p.px_main, p.px_alt):
        for qq in (q.px_main, q.px_alt):
            cands.append(r_cfd - math.log(qq / pp))
    main = r_cfd - math.log(q.px_main / p.px_main)
    best = min(cands, key=abs)
    res.append(dict(d0=p.day.date().isoformat(), d1=q.day.date().isoformat(), state=q.state,
                    E=q.E.date().isoformat(), r_cfd=r_cfd, resid_main=main, resid_best=best,
                    spread=float(q.spread), near_E=abs((q.day - q.E).days) <= 10,
                    touches_E=bool(p.day == p.E or q.day == q.E)))
R = pd.DataFrame(res)
absr = R.resid_best.abs()
q_ = absr.quantile([0.5, 0.9, 0.99, 0.999]).to_dict()
big = R[(absr > 0.003) & (absr > 0.5 * R.spread.abs())].copy()
big["abs"] = big.resid_best.abs()
big = big.sort_values("abs", ascending=False)
ends = []
for E, d1, d2 in win_rows:
    if d1 in J.index and d2 in J.index:
        r1, r2 = J.loc[d1], J.loc[d2]
        new2 = r2.F2 if d2 <= E else r2.F1
        ends.append(dict(E=E.date().isoformat(), basis_d1_old=math.log(r1.close / r1.F1),
                         basis_d2_new=math.log(r2.close / new2), spread_d1=math.log(r1.F2 / r1.F1),
                         cfd_ret_in_window=math.log(r2.close / r1.close)))
EN = pd.DataFrame(ends)
out = dict(
    n_pairs=len(R), resid_abs_quantiles={str(k): float(v) for k, v in q_.items()},
    n_big=len(big), n_big_near_E=int(big.near_E.sum()),
    big_top=big.head(25).to_dict(orient="records"),
    sum_abs_big=float(big["abs"].sum()) if len(big) else 0.0,
    sum_abs_big_near_E_sign_match=float(big[big.near_E & (np.sign(big.resid_best) == np.sign(big.spread))]["abs"].sum())
    if len(big) else 0.0,
    window_ends=dict(n=len(EN), basis_d1_abs_q90=float(EN.basis_d1_old.abs().quantile(0.9)),
                     basis_d2_abs_q90=float(EN.basis_d2_new.abs().quantile(0.9)),
                     basis_d1_abs_max=float(EN.basis_d1_old.abs().max()),
                     basis_d2_abs_max=float(EN.basis_d2_new.abs().max()),
                     worst=EN.assign(m=np.maximum(EN.basis_d1_old.abs(), EN.basis_d2_new.abs()))
                     .sort_values("m", ascending=False).head(8).to_dict(orient="records")),
)
print("殘差配對 %d;|殘差| 分位 %s;大殘差 %d(到期 ±10 天內 %d)" % (
    len(R), {k: round(v, 5) for k, v in out["resid_abs_quantiles"].items()}, len(big), out["n_big_near_E"]), flush=True)

st_all = np.sort(snap.t.to_numpy(np.int64))
ext, n_unmapped = [], 0
for s_ms, e_ms in wms:
    i1 = int(np.searchsorted(st_all, s_ms - 60_000))
    i2 = int(np.searchsorted(st_all, e_ms - 60_000))
    if i1 >= len(st_all) or st_all[i1] != s_ms - 60_000 or i2 >= len(st_all) or st_all[i2] != e_ms - 60_000:
        n_unmapped += 1
        ext.append((s_ms, e_ms))
        continue
    ext.append((int(st_all[max(i1 - 1, 0)]) + 60_000, int(st_all[min(i2 + 1, len(st_all) - 1)]) + 60_000))
ext = sorted(ext)
out_unmapped = n_unmapped
merged = []
for s, e in ext:
    if merged and s <= merged[-1][1]:
        merged[-1] = (merged[-1][0], max(merged[-1][1], e))
    else:
        merged.append((s, e))
W0 = V.bars_from_windows(t, wms)
W1 = V.bars_from_windows(t, merged)
sens = {}
for tag, W in (("orig", W0), ("ext1", W1)):
    acc, keys, _, _ = V.hd_family(bars=hd, wins=W, verbose=False)
    sens[tag] = {K: dict(ann_gross=12 * float(acc[K]["main"].G.mean()), ann_net=12 * float(acc[K]["main"].N.mean()),
                         share_bars_in_windows=sum(be - bs for bs, be in W) / len(t)) for K in acc}
    print(tag, {K: {k: round(v, 5) for k, v in d.items()} for K, d in sens[tag].items()}, flush=True)
out["sensitivity_windows_plus_minus_1day"] = sens
out["sensitivity_unmapped_windows"] = out_unmapped
out["n_windows_orig_ext"] = (len(W0), len(W1))
(HERE / "v5_roll_residual.json").write_text(json.dumps(out, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
R.to_csv(HERE / "v5_roll_residual_pairs.csv", index=False)
EN.to_csv(HERE / "v5_window_ends.csv", index=False)
print("完成 %.0f 秒" % (time.time() - t0))
print(json.dumps({k: v for k, v in out.items() if k not in ("big_top",)}, ensure_ascii=False, indent=1, default=str)[:4000])
print(pd.DataFrame(out["big_top"]).to_string())
