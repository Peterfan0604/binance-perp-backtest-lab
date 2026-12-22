# -*- coding: utf-8 -*-
from vg10_core2 import *

CH = ["INTC", "AMD", "TXN", "AMAT", "ADI", "KLAC", "MU", "LRCX", "TER"]


def runA(px, vix=None, beg=None, end=None, lev=3, fam="A", hl=True, cost=.0014):
    s = px.copy()
    if end is not None: s = s[s.index <= end]
    v = np.full(len(s), 10.) if vix is None else vix.reindex(s.index).ffill().values
    if not hl: s["high"] = s["low"] = s["close"]
    I, pa, pb, A, B = signals(s, v, beg=beg); k = np.ones(len(s), bool) if beg is None else s.index >= beg
    irx = IRX.reindex(s.index, method="ffill").values / 100; r1 = np.r_[np.nan, s.close.values[1:] / s.close.values[:-1] - 1]; r = np.nan_to_num(lev * r1 - (((lev - 1) * irx + .0095) / 252 if lev > 1 else 0)); r[0] = 0
    a = pa.mean(1); w = target(a, 0 * a, I["sd20"]); h, p, dq = account(w[k], r[k], caldays(s.index[k]), rel="max", cost=cost); return pd.Series(p, s.index[k]), pd.Series(h, s.index[k]), pd.Series(r, s.index)


def ac(c, n=756):
    r = np.log(c).diff(); return r.rolling(n).corr(r.shift(1))


cl = pd.DataFrame({c: load(c).close for c in CH}); c0 = cl[(cl.index >= "1980-01-01") & (cl.index <= "1994-05-03")]
ew = (1 + c0.pct_change(fill_method=None).clip(-.5, 1).mean(axis=1).fillna(0)).cumprod(); px = pd.DataFrame(dict(close=ew, high=ew, low=ew))
p, h, r = runA(px, hl=False); q = stats(p); print("9 檔等權、只有 A:S %.2f 年化 %.1f%% 回撤 %.0f%% MAR %.2f;每年上市檔數" % (q["S"], q["ann"] * 100, q["dd"] * 100, q["mar"]), c0.notna().groupby(c0.index.year).max().sum(axis=1).to_dict())
p0, *_ = runA(px, hl=False, cost=0); print("  不計成本 S %.2f;逐年%%:" % stats(p0)["S"], (p.groupby(p.index.year).sum() * 100).round(0).astype(int).to_dict())
ga = ac(ew); print("  近 3 年自相關:首個有值 %s,最低 %.2f 最高 %.2f,≥0.10 比例 %.0f%%" % (ga.first_valid_index().date(), ga.min(), ga.max(), (ga.dropna() >= .1).mean() * 100))
print("  到第一次有 3 年資料(%s)以前 A 已經 %.0f%%" % (ga.first_valid_index().date(), p[p.index < ga.first_valid_index()].sum() * 100))
print("— 單一個股自己的訊號、自己的價格(沒有非同步交易的假自相關),1980–1994-05,合成三倍:")
for c in CH:
    s = load(c); s = s[s.index >= "1980-01-01"]
    if (s.index <= "1994-05-03").sum() < 600: print("  ", c, "資料不足"); continue
    p1, *_ = runA(s, end=pd.Timestamp("1994-05-03")); z = ac(s.close[s.index <= "1994-05-03"]).dropna(); print("  %-5s S %+.2f(%d 天) 近3年自相關 %.2f ~ %.2f,≥0.10 的日子 %.0f%%" % (c, stats(p1)["S"], len(p1), z.min(), z.max(), (z >= .1).mean() * 100))
print("— 指數,只有 A,1980–1994-05(有高低價):")
for t in ("^GSPC", "^NDX", "^RUT", "^DJI"):
    s = load(t); s = s[s.index >= "1979-01-01"] if t == "^GSPC" else s; p1, *_ = runA(s, end=pd.Timestamp("1994-05-03"), beg=pd.Timestamp("1980-01-01")); z = ac(s.close[(s.index <= "1994-05-03")]).dropna(); print("  %-6s %s 起 S %+.2f 回撤 %.0f%% 近3年自相關 %.2f ~ %.2f ≥0.10 %.0f%%" % (t, p1.index[0].date(), stats(p1)["S"], stats(p1)["dd"] * 100, z.min(), z.max(), (z >= .1).mean() * 100))
print("— 停用條款在 1995–2026")
for t, a, b in (("^SOX", BEG, SPLIT - pd.Timedelta(days=1)), ("SOXX", SPLIT, END)):
    z = ac(load(t).close); z = z[(z.index >= a) & (z.index <= b)]; print("  %s:沒有值(歷史不足)的日子 %d(到 %s)、最高 %.3f(%s)、最低 %.3f、最後 %.3f、觸發 %d 天" % (t, z.isna().sum(), z[z.isna()].index[-1].date() if z.isna().any() else "—", z.max(), z.idxmax().date(), z.min(), z.iloc[-1], (z >= .1).sum()))
e2 = (1 + cl[cl.index >= "1980-01-01"].pct_change(fill_method=None).clip(-.5, 1).mean(axis=1).fillna(0)).cumprod(); z = ac(e2); print("  同一個 9 檔等權指數延伸:年底近 3 年自相關", {y: round(float(z[z.index.year == y].iloc[-1]), 2) for y in range(1983, 2003)}); w = z[(z.index >= BEG) & (z.index < "1997-06-01")]; print("  1995-06 ~ 1997-05(^SOX 算不出來的期間)該指數 ≥ 0.10 的日子 %.0f%%" % ((w >= .1).mean() * 100))
last = z[z >= .1].index[-1]; print("  該指數最後一次 ≥ 0.10:", last.date())
s = load("^SOX").close; m = np.log(e2).diff().reindex(s.index), np.log(s).diff(); 
for a, b in (("1994-05-05", "1999-12-31"), ("2000-01-01", "2009-12-31")):
    f = lambda x: x[(x.index >= a) & (x.index <= b)]; u, v = f(m[0]), f(m[1]); print("  %s~%s 一階自相關:等權 9 檔 %.3f、^SOX %.3f" % (a[:4], b[:4], u.corr(u.shift(1)), v.corr(v.shift(1))))
x = pd.concat([np.log(load("SOXX").close).diff().iloc[-1500:], np.log(ew).diff().iloc[1:]]).reset_index(drop=True); z = x.rolling(756).corr(x.shift(1)); t0 = 1500; hit = int(np.argmax(z.values[t0:] >= .1)); print("— 假設明天起變成 1980 年代那種市場:停用條款 %d 個交易日後才觸發;這段時間 A 的損益(1980 年起)%.0f%%(1 倍)" % (hit, p.iloc[:hit].sum() * 100))
for st in ("1983-01-01", "1986-01-01", "1989-01-01"):
    y = np.log(ew).diff(); y = y[y.index >= st]; x = pd.concat([np.log(load("SOXX").close).diff().iloc[-1500:], y]).reset_index(drop=True); z = x.rolling(756).corr(x.shift(1)); hit = int(np.argmax(z.values[t0:] >= .1)); print("   從 %s 接:%d 日後觸發,期間 A %.0f%%" % (st, hit, p[p.index >= st].iloc[:hit].sum() * 100))
