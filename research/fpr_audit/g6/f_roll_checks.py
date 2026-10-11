# -*- coding: utf-8 -*-
import json
import numpy as np
import pandas as pd

from g6common import GL, load_hd_cached, HERE

bars, W = load_hd_cached()
t, o, h, l, c = bars["t"], bars["o"], bars["h"], bars["l"], bars["c"]
n = len(t)
out = {}

inwin = np.zeros(n, dtype=bool)
for bs, be in W:
    inwin[bs:be] = True
dt = np.diff(t)
gap = np.zeros(n)
gap[1:] = np.abs(np.log(o[1:] / c[:-1]))
cont = np.zeros(n, dtype=bool)
cont[1:] = dt <= GL.GAP_MS
sess = np.zeros(n, dtype=bool)
sess[1:] = dt > GL.GAP_MS
body = np.abs(np.log(c / o))
rng = np.log(h / l)
move = np.maximum(gap, np.log(h / l))

hol = GL._nymex_holidays()
et_days = pd.to_datetime(t, unit="ms", utc=True).tz_convert("America/New_York").tz_localize(None).normalize()
first, last = et_days[0], et_days[-1]
exps = []
for p in pd.period_range(first.to_period("M") + 1, last.to_period("M") + 2, freq="M"):
    E = GL.cl_expiry(p.to_timestamp(), hol)
    if first <= E <= last:
        exps.append(E)
exps = pd.DatetimeIndex(exps)
day_np = et_days.values.astype("datetime64[D]")
eidx = np.searchsorted(exps.values.astype("datetime64[D]"), day_np)
dist_next = (exps.values.astype("datetime64[D]")[np.minimum(eidx, len(exps) - 1)] - day_np).astype(int)
near = (dist_next >= 0) & (dist_next <= 15)

res_a = {}
for thr in (0.005, 0.01, 0.02):
    big_c = cont & (gap > thr)
    big_s = sess & (gap > thr)
    for nm, m in (("cont_gap", big_c), ("sess_gap", big_s)):
        a = m & near & ~inwin
        b = m & ~near & ~inwin
        res_a["%s>%.1f%%" % (nm, thr * 100)] = dict(
            near_outside_win=int(a.sum()), near_bars=int((near & ~inwin).sum()),
            far_outside_win=int(b.sum()), far_bars=int((~near & ~inwin).sum()),
            in_win=int((m & inwin).sum()), win_bars=int(inwin.sum()),
            rate_near_per_1e5=round(1e5 * a.sum() / max(1, (near & ~inwin).sum()), 3),
            rate_far_per_1e5=round(1e5 * b.sum() / max(1, (~near & ~inwin).sum()), 3),
            rate_win_per_1e5=round(1e5 * (m & inwin).sum() / max(1, inwin.sum()), 3))
out["a_big_gaps_near_expiry"] = res_a

idx = np.flatnonzero(cont & ~inwin)
top = idx[np.argsort(gap[idx])[-15:]][::-1]
out["a_top_cont_gaps_outside_windows"] = [dict(utc=GL._iso(t[i]), gap_pct=round(100 * gap[i], 3),
                                                days_to_expiry=int(dist_next[i])) for i in top]
idx = np.flatnonzero(sess & ~inwin)
top = idx[np.argsort(gap[idx])[-15:]][::-1]
out["a_top_session_gaps_outside_windows"] = [dict(utc=GL._iso(t[i]), gap_pct=round(100 * gap[i], 3),
                                                   days_to_expiry=int(dist_next[i])) for i in top]

tab = pd.read_csv(GL.OUT_DIR / "roll_windows_wti.csv")
eia = pd.read_csv(GL.EIA_FILE, parse_dates=["date"]).set_index("date")
rows = []
for (bs, be), (_, r) in zip(W, tab[tab.status.isin(["ok", "fallback"])].iterrows()):
    seg = slice(bs, be)
    g = gap[seg]
    k = int(np.argmax(g)) if be > bs else 0
    sp = abs(r.sp_at_d1) if np.isfinite(r.sp_at_d1) else np.nan
    px = c[bs - 1]
    rows.append(dict(E=r.E, status=r.status, spread_pct=100 * sp / px, max_gap_in_win_pct=100 * g.max() if len(g) else 0,
                     win_hours=r.hours))
bdf = pd.DataFrame(rows)
bdf["ratio"] = bdf.max_gap_in_win_pct / bdf.spread_pct
out["b_window_vs_spread"] = dict(
    n=len(bdf), median_spread_pct=round(bdf.spread_pct.median(), 3),
    median_max_gap_in_window_pct=round(bdf.max_gap_in_win_pct.median(), 3),
    share_maxgap_ge_half_spread=round(float((bdf.max_gap_in_win_pct >= 0.5 * bdf.spread_pct).mean()), 3),
    share_spread_gt_1pct=round(float((bdf.spread_pct > 1).mean()), 3),
    windows_spread_gt1pct_maxgap_lt_half=bdf[(bdf.spread_pct > 1) & (bdf.max_gap_in_win_pct < 0.5 * bdf.spread_pct)]
    [["E", "status", "spread_pct", "max_gap_in_win_pct", "win_hours"]].round(3).to_dict("records"))

cc = []
for E in exps:
    if E not in eia.index:
        continue
    nxt = eia.index[eia.index > E]
    if len(nxt) == 0:
        continue
    e1 = nxt[0]
    f1e, f2e, f1n = eia.loc[E, "F1"], eia.loc[E, "F2"], eia.loc[e1, "F1"]
    if np.isfinite([f1e, f2e, f1n]).all() and abs(f2e - f1e) > 0.05:
        cc.append(abs(f1n - f2e) < abs(f1n - f1e))
out["c_eia_F1_is_old_on_expiry_day"] = dict(n=len(cc), share_F1next_closer_to_F2=round(float(np.mean(cc)), 3))

dd = {}
for E in ("2010-11-19", "2017-02-21", "2023-05-22"):
    Ed = np.datetime64(E)
    m = (day_np >= Ed - np.timedelta64(15, "D")) & (day_np <= Ed + np.timedelta64(3, "D")) & ~inwin
    ii = np.flatnonzero(m)
    if len(ii) == 0:
        dd[E] = "no bars"
        continue
    k = ii[np.argsort(gap[ii])[-3:]][::-1]
    dd[E] = dict(first_bar=GL._iso(t[ii[0]]), last_bar=GL._iso(t[ii[-1]]), n_bars=int(len(ii)),
                 top3=[dict(utc=GL._iso(t[i]), gap_pct=round(100 * gap[i], 3), session_open=bool(sess[i])) for i in k],
                 eia=eia.loc[(eia.index >= pd.Timestamp(E) - pd.Timedelta(days=15)) &
                             (eia.index <= pd.Timestamp(E) + pd.Timedelta(days=3)), ["F1", "F2"]]
                 .assign(sp=lambda x: (x.F2 - x.F1).round(2)).sp.to_dict())
    dd[E]["eia"] = {str(k.date()): v for k, v in dd[E]["eia"].items()}
out["d_fallback_windows"] = dd

utc = pd.to_datetime(t, unit="ms", utc=True)
brk = np.flatnonzero((np.diff(t) >= 30 * 60_000) & (np.diff(t) <= 3 * 3_600_000))
bt = utc[brk + 1]
et = bt.tz_convert("America/New_York")
is_dst = np.array([bool(x.dst()) for x in et])
dfb = pd.DataFrame(dict(year=bt.year, dst=is_dst, et_hour=et.hour, et_min=et.minute))
summ = {}
for (y, dst), g in dfb.groupby(["year", "dst"]):
    vc = (g.et_hour.astype(str) + ":" + (g.et_min // 15 * 15).astype(str).str.zfill(2)).value_counts()
    summ["%d_%s" % (y, "EDT" if dst else "EST")] = dict(n=int(len(g)), top=vc.head(2).to_dict(),
                                                       share_top=round(float(vc.iloc[0] / len(g)), 3))
out["e_reopen_et_time_by_year"] = summ

k_after = np.full(n, 10 ** 9)
last_open = -1
sess_idx = np.flatnonzero(sess)
pos = np.searchsorted(sess_idx, np.arange(n), "right") - 1
k_after = np.where(pos >= 0, np.arange(n) - sess_idx[np.maximum(pos, 0)], 10 ** 9)
rb = 1e4 * rng
amp = {}
for nm, m in (("bar1", k_after == 0), ("bar2_5", (k_after >= 1) & (k_after <= 4)), ("bar6_30", (k_after >= 5) & (k_after <= 29)),
              ("all", np.ones(n, dtype=bool))):
    amp[nm] = dict(n=int(m.sum()), median_range_bp=round(float(np.median(rb[m])), 2),
                   p90_range_bp=round(float(np.quantile(rb[m], 0.9)), 2),
                   mean_abs_gap_bp=round(float(1e4 * np.mean(gap[m])), 2))
dbrk = brk + 1
sg = 1e4 * np.log(o[dbrk] / c[dbrk - 1])
amp["daily_reopen_signed_gap_bp"] = dict(n=int(len(sg)), mean=round(float(np.mean(sg)), 3),
                                         median=round(float(np.median(sg)), 3),
                                         trimmed_mean_5pct=round(float(pd.Series(sg).clip(*np.quantile(sg, [0.05, 0.95])).mean()), 3),
                                         share_zero=round(float(np.mean(sg == 0)), 3))
out["e_amplitude_after_open"] = amp
(HERE / "f_roll_checks.json").write_text(json.dumps(out, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
print(json.dumps(out, ensure_ascii=False, indent=1, default=str)[:12000])
