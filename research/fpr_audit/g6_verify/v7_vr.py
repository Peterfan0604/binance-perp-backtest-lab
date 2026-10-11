# -*- coding: utf-8 -*-
import json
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

NREP = 1000
rng_master = np.random.default_rng(20261012)


def vr_overlap(r, q):
    r = np.asarray(r, float)
    mu = r.mean()
    x = r - mu
    s1 = np.mean(x * x)
    cs = np.concatenate([[0.0], np.cumsum(x)])
    sq = cs[q:] - cs[:-q]
    return float(np.mean(sq * sq) / (q * s1))


def vr_overlap_batch(R, q):
    X = R - R.mean(axis=1, keepdims=True)
    s1 = np.mean(X * X, axis=1)
    cs = np.concatenate([np.zeros((R.shape[0], 1)), np.cumsum(X, axis=1)], axis=1)
    sq = cs[:, q:] - cs[:, :-q]
    return np.mean(sq * sq, axis=1) / (q * s1)


def test(r, qs, label, nrep=NREP, seed=None):
    r = np.asarray(r, float)
    rng = np.random.default_rng(seed)
    out = dict(label=label, n=len(r), q={})
    nuls = {q: [] for q in qs}
    bs = max(1, min(nrep, int(2e7 // max(len(r), 1))))
    done = 0
    while done < nrep:
        k = min(bs, nrep - done)
        R = rng.choice(np.array([-1.0, 1.0]), size=(k, len(r))) * r[None, :]
        for q in qs:
            nuls[q].append(vr_overlap_batch(R, q))
        done += k
    for q in qs:
        real = vr_overlap(r, q)
        nul = np.concatenate(nuls[q])
        out["q"][str(q)] = dict(vr=real, null_median=float(np.median(nul)), null_p05=float(np.quantile(nul, 0.05)),
                                null_p95=float(np.quantile(nul, 0.95)), null_mean=float(nul.mean()),
                                null_sd=float(nul.std(ddof=1)),
                                pctile_real_in_null=float(np.mean(nul < real)),
                                z_vs_null=float((real - nul.mean()) / nul.std(ddof=1)))
    return out


hd = GL.load_hd_wti()
wms, _ = GL.roll_windows_wti(hd)
t, o, c = hd["t"], hd["o"], hd["c"]
W = V.bars_from_windows(t, wms)
in_win = np.zeros(len(t), bool)
for bs, be in W:
    in_win[bs:be] = True
END = int(pd.Timestamp("2023-12-01", tz="UTC").value // 10**6)
res = {}

et = pd.to_datetime(t, unit="ms", utc=True).tz_convert("America/New_York").tz_localize(None)
hm = et.hour * 60 + et.minute
sel = (hm >= 14 * 60 + 15) & (hm <= 14 * 60 + 29)
idx = np.flatnonzero(sel)
S = pd.DataFrame(dict(day=et[idx].normalize(), i=idx)).groupby("day").last()
S = S[S.index < pd.Timestamp("2023-12-01")]
bi = S.i.to_numpy()
cum_in = np.concatenate([[0], np.cumsum(in_win)])
r_day, yr_day = [], []
for a, b in zip(bi[:-1], bi[1:]):
    if cum_in[b + 1] - cum_in[a + 1] > 0:
        continue
    r_day.append(np.log(c[b] / c[a]))
    yr_day.append(pd.Timestamp(int(t[b]), unit="ms").year)
r_day = np.array(r_day)
yr_day = np.array(yr_day)
res["A_daily_hd"] = test(r_day, (2, 5, 10, 20), "HistData 日快照(換約窗口剔除)", seed=1)
res["A_daily_hd_ex2020"] = test(r_day[yr_day != 2020], (2, 5, 10, 20), "同上,2020 除外(描述)", seed=2)
res["A_daily_hd_2010_2016"] = test(r_day[yr_day <= 2016], (5, 20), "2010-11 ~ 2016", seed=3)
res["A_daily_hd_2017_2023"] = test(r_day[yr_day >= 2017], (5, 20), "2017 ~ 2023-11", seed=4)
print("A 完成", json.dumps({k: {q: round(v["vr"], 3) for q, v in res[k]["q"].items()} for k in res}), flush=True)

n = len(c)
nbk = n // 60
lc = np.log(c)
blk_end = np.arange(nbk) * 60 + 59
prev_close = np.concatenate([[np.log(o[0])], lc[blk_end[:-1]]])
Rb = lc[blk_end] - prev_close
blk_in = np.add.reduceat(in_win[:nbk * 60].astype(int), np.arange(nbk) * 60) > 0
keep = (~blk_in) & (t[blk_end] < END)
Rk = Rb[keep]
yr_b = pd.to_datetime(t[blk_end][keep], unit="ms").year.to_numpy()
res["B_block60"] = test(Rk, (23, 115, 460), "60 根區塊報酬(對齊正式 null)", seed=5)
res["B_block60_ex2020"] = test(Rk[yr_b != 2020], (23, 115, 460), "同上,2020 除外(描述)", seed=6)
print("B 完成", json.dumps({k: {q: round(v["vr"], 3) for q, v in res[k]["q"].items()} for k in res if k.startswith("B")}),
      flush=True)

r1 = np.diff(lc)
ok1 = (~in_win[1:]) & (~in_win[:-1]) & (t[1:] < END)
r1k = r1[ok1]
ref = {}
for q in (60, 1380, 6900):
    ref[str(q)] = vr_overlap(r1k, q)
res["ref_1min_base_vr_no_null"] = ref
print("1 分鐘基準(參考)", ref, flush=True)

eia = pd.read_csv(BT / "spot_cache" / "fundamental" / "eia_wti_futures.csv", parse_dates=["date"]).set_index("date")
e = eia.loc["2010-11-15":"2023-11-30", ["F2"]].dropna()
e = e[e.F2 > 0]
exps = set()
for p in pd.period_range("2010-10", "2024-01", freq="M"):
    E = GL.cl_expiry(p.to_timestamp())
    exps.add(E.normalize())
    nxt = e.index[e.index > E]
    if len(nxt):
        exps.add(nxt[0])
lr = np.log(e.F2).diff().dropna()
lr = lr[~lr.index.isin(exps)]
res["C_eia_F2"] = test(lr.to_numpy(), (2, 5, 10, 20), "EIA F2 連續(到期日與隔天剔除)", seed=7)
res["C_eia_F2_ex2020"] = test(lr[lr.index.year != 2020].to_numpy(), (2, 5, 10, 20), "同上,2020 除外", seed=8)
print("C 完成", json.dumps({k: {q: round(v["vr"], 3) for q, v in res[k]["q"].items()} for k in res if k.startswith("C")}),
      flush=True)
(HERE / "v7_vr.json").write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
for k, v in res.items():
    if "q" not in v:
        continue
    print(k, v["n"])
    for q, d in v["q"].items():
        print("   q=%s VR %.3f  null 中位 %.3f [p05 %.3f, p95 %.3f]  真實百分位 %.3f  z %.2f" % (
            q, d["vr"], d["null_median"], d["null_p05"], d["null_p95"], d["pctile_real_in_null"], d["z_vs_null"]))
