# -*- coding: utf-8 -*-
from vg10_core2 import *
from vg10_item1 import statement

HALF = {"2026-11-27": 780, "2026-12-24": 780}
k = pd.read_pickle(os.path.join(RAW, "perp_SOXLUSDT_1m.pkl")); z = pd.to_datetime(k.open_time, unit="ms", utc=True).dt.tz_convert("America/New_York"); k["day"] = z.dt.strftime("%Y-%m-%d").values; k["m"] = (z.dt.hour * 60 + z.dt.minute).values
x, y = load("SOXX"), load("SOXL"); v = VIX.reindex(x.index).ffill()
rows = []
for day, g in k[(k.m >= 570) & (k.m <= 960)].groupby("day"):
    T = pd.Timestamp(day); e = HALF.get(day, 960)
    if T not in y.index or T < pd.Timestamp("2026-05-18"): continue
    s, b = g[g.m == e - 2], g[g.m == e - 1]
    if len(s) and len(b): rows.append((T, s.close.iloc[0], b.close.iloc[0], int(b.open_time.iloc[0]) + 60000, g[g.m <= e - 2].high.max(), g[g.m <= e - 2].low.min(), b.low.iloc[0], b.high.iloc[0], b.quote_volume.iloc[0]))
d = pd.DataFrame(rows, columns=["day", "see", "fill", "t", "ph", "pl", "bl", "bh", "vol"]).set_index("day")
print("永續交易日", len(d), d.index[0].date(), d.index[-1].date(), "|15:59 那根成交額中位 %.0f 萬 USDT 最低 %.0f 萬" % (d.vol.median() / 1e4, d.vol.min() / 1e4), "|那根高低差中位 %.2f%%" % ((d.bh / d.bl - 1).median() * 100))
pxc, plc = x.close.shift(1).reindex(d.index), y.close.shift(1).reindex(d.index); est = pxc * (1 + (d.see / plc - 1) / 3); err = est / x.close.reindex(d.index) - 1; print("推估 SOXX 對官方收盤:標準差 %.2f%% 最大 %.2f%%;永續成交價對 SOXL 官方收盤:標準差 %.2f%% 平均 %+.2f%%" % (err.std() * 100, err.abs().max() * 100, (d.fill / y.close.reindex(d.index) - 1).std() * 100, (d.fill / y.close.reindex(d.index) - 1).mean() * 100))

def ind_seen(see, hi=None, lo=None):
    base = x[["high", "low", "close"]]; full = indicators(base, v.values, zwin=20); out = {q: np.array(w, float).copy() for q, w in full.items()}
    for T in see.index:
        i = x.index.get_loc(T); j = max(0, i - 400); w = base.iloc[j:i + 1].copy(); p = see[T]; w.iloc[-1, 2] = p; H = base.high.iloc[i] if hi is None else hi[T]; L = base.low.iloc[i] if lo is None else lo[T]; w.iloc[-1, 0] = max(H, p); w.iloc[-1, 1] = min(L, p)
        q = indicators(w, v.values[j:i + 1], zwin=20)
        for n in out: out[n][i] = q[n][-1]
    return out


def tgt(I):
    A, B = rules(I); k0 = x.index >= SPLIT; A = [(q[0], q[1] & k0, q[2], q[3] & k0, q[4], q[5]) for q in A]; B = [(q[0], q[1] & k0, q[2], q[3], q[4], q[5]) for q in B]
    a, b = run_rules(A, True, False).mean(1), run_rules(B, True, False).mean(1); f = lambda w: pd.Series(w, x.index).reindex(d.index).values
    return f(target(a, b, I["sd20"])), f(target(a, 0 * b, I["sd20"])), f(target(0 * a, b, I["sd20"])), f(I["sd20"])


F = pd.read_csv(os.path.join(RAW, "funding_SOXLUSDT.csv")); ft, fr = F.t.values, F.r.values
print("資金費資料最後一筆", pd.to_datetime(ft[-1], unit="ms"), "→ 之後 %d 個交易日沒有資金費資料" % (d.t > ft[-1] + 8 * 3600000).sum())
fund = np.array([0.] + [fr[(ft > d.t.iloc[i - 1]) & (ft <= d.t.iloc[i])].sum() for i in range(1, len(d))])


def run(w, col="fill", cost=.0014, fd=fund, show=None):
    r = d[col].pct_change().fillna(0).values; h, p, dq = account(w, r, caldays(d.index), rel="max", cost=cost, fund_actual=fd); s = stats(p)
    q = c0 = fee = 0.; out = []; idx = np.cumprod(1 + r)
    for i in range(len(p)):
        if i and q: fee += q * idx[i - 1] * fd[i]
        dd_ = dq[i] / idx[i]
        if dd_ == 0: continue
        nq = q + dd_; nq = 0. if abs(nq) < 1e-12 else nq
        if q == 0 or q * dd_ > 0: c0 = (c0 * abs(q) + idx[i] * abs(dd_)) / abs(nq); fee += abs(dq[i]) * cost / 2; q = nq; continue
        cl = min(abs(dd_), abs(q)); f_ = cl / abs(q); out.append(np.sign(q) * cl * (idx[i] - c0) - cl * idx[i] * cost / 2 - fee * f_); fee *= 1 - f_
        if q * nq < 0: c0 = idx[i]; fee = abs(nq) * idx[i] * cost / 2
        q = nq
    if q: out.append(q * (idx[-1] - c0) - fee)
    out = np.array(out)
    if show: print("%-34s 合計 %+.2f%% S %.2f 回撤 %.2f%% 對帳單PF %.2f(n%d) 平均|部位| %.1f%% 資金費合計 %+.2f%%" % (show, p.sum() * 100, s["S"], s["dd"] * 100, pf(out), len(out), np.abs(h).mean() * 100, -(np.r_[0, h[:-1]] * fd).sum() * 100))
    return p, h, out


w, wa, wb, sd = tgt(ind_seen(est)); p, h, o = run(w, show="核心(照文件口徑)"); run(wa, show="只 A"); run(wb, show="只 B")
run(np.nan_to_num(np.minimum(1, .02 / (3 * sd))), show="同樣縮放的長抱")
m = pd.Series(p, d.index).groupby(d.index.strftime("%Y-%m")).sum() * 100; print("逐月", m.round(1).to_dict())
ref = pd.read_csv(os.path.join(OUTD, "g10_perp_daily.csv"), parse_dates=["day"]).set_index("day"); print("逐日比對:目標差 max %.1e 部位差 max %.1e 損益差 max %.1e" % (np.abs(w - ref.target.values).max(), np.abs(h - ref.held.values).max(), np.abs(p - ref.pnl.values).max()))
run(w, cost=.0030, show="核心 來回 0.30%"); run(w, fd=np.zeros(len(d)), show="核心 不計資金費"); lag = np.r_[0, w[:-1]]; run(lag, show="核心 晚一天")
wo, *_ = tgt(indicators(x, v.values, zwin=20)); run(wo, show="改用官方收盤當訊號(理想)"); e0 = y.close.reindex(d.index); d["etf"] = e0; run(wo, col="etf", fd=np.where(True, .00039 * caldays(d.index), 0) , show="ETF 收盤成交、固定資金費")
hi, lo = pxc * (1 + (d.ph / plc - 1) / 3), pxc * (1 + (d.pl / plc - 1) / 3); w2, *_ = tgt(ind_seen(est, hi, lo)); run(w2, show="高低也用永續推估(15:58 前)")
g = np.sort(p)[::-1]; print("最好 5 天合計 %+.1f%%、最差 5 天 %+.1f%%;去掉最好 5 天剩 %+.1f%%、最好 3 天剩 %+.1f%%;最好的幾天 %s" % (g[:5].sum() * 100, g[-5:].sum() * 100, (p.sum() - g[:5].sum()) * 100, (p.sum() - g[:3].sum()) * 100, {str(d.index[i].date()): round(p[i] * 100, 1) for i in np.argsort(-p)[:5]}))
rng = np.random.default_rng(1); n = len(p); st = rng.integers(0, n - 10, (4000, n // 10 + 1)); i = (st[:, :, None] + np.arange(10)).reshape(4000, -1)[:, :n]; tot = p[i].sum(1); print("區塊重抽 90%% 區間 合計 %+.1f%% ~ %+.1f%%,P(≤0) %.2f;S 的標準誤約 %.2f" % (*np.percentile(tot, [5, 95]) * 1 * np.array([100, 100]), (tot <= 0).mean(), (252 / n) ** .5))
print("SOXL 起訖", round(d.fill.iloc[0], 1), round(d.fill.iloc[-1], 1), "|平均淨部位 %.1f%%,多 %d 天 空 %d 天" % (h.mean() * 100, (h > 0).sum(), (h < 0).sum()))
