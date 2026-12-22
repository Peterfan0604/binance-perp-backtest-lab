# -*- coding: utf-8 -*-
import json
from vg10_core2 import *
import vg10_core2 as V2
from vg10r2_b2 import guard, chips, prep
C = core(); S = lambda v: v.mean() / v.std() * 252 ** .5
print("== (1) 25% 名目:進場時定 25%,持有期間不調整,逐日含浮虧")
for nm, lab in (("I", "1995-06 ~ 2010-03"), ("II", "2010-03 ~ 2026-12")):
    d = V2._cache[nm]; I, r, cd = d["I"], d["r"], caldays(d["idx"])
    with np.errstate(invalid="ignore"):
        up, dn = I["c"] > I["sma200"], I["c"] < I["sma200"]; xl, xs = I["c"] > I["sma5"], I["c"] < I["sma5"]
        for rule, lo, hi in (("C", I["rsi2"] < 5, I["rsi2"] > 95), ("R", I["z3"] < -1.25, I["z3"] > 1.25)):
            tot = np.zeros(len(r)); ev = []
            for e, x, sg in ((lo & up, xl, 1), (hi & dn, xs, -1)):
                h = 0.; age = 0; acc = 0.
                for i in range(len(r)):
                    if h:
                        g = h * r[i] - max(h, 0) * .00039 * cd[i]; h *= 1 + r[i]; age += 1; tot[i] += g; acc += g
                        if x[i] or age >= 10: c_ = abs(h) * .0007; tot[i] -= c_; ev.append((i, acc - c_)); h = 0.
                    if not h and e[i]: h = .25 * sg; age = 0; tot[i] -= .25 * .0007; acc = -.25 * .0007
            q = stats(tot); eq = np.cumprod(1 + tot); cdd = (1 - eq / np.maximum.accumulate(np.maximum(eq, 1))).max(); v = np.cumsum([z[1] for z in sorted(ev)]); tdd = (np.maximum.accumulate(np.maximum(v, 0)) - v).max(); print("  %s 規則 %s:年化 %.1f%% 逐日回撤 %.1f%%(複利 %.1f%%)|只看平倉 %.1f%%|筆數 %d(%.1f 筆/年)最差一筆 %.0f%%(名目)" % (lab, rule, q["ann"] * 100, q["dd"] * 100, cdd * 100, tdd * 100, len(ev), len(ev) / len(r) * 252, min(z[1] for z in ev) / .25 * 100))
print("== (2) B1(2010–2023 是當時沒看過的)對 核心(看過)、我的另一組定義(先寫死)")
y = load("SOXL"); o, h, l, c = (y[k] for k in ("open", "high", "low", "close")); sg = (c / o - 1).abs().rolling(14).mean().shift(1); pc = c.shift(1); U = np.maximum(o, pc) * (1 + sg); D_ = np.minimum(o, pc) * (1 - sg); hu, hd = h >= U, l <= D_; g = pd.Series(np.nan, index=y.index); g[hu & ~hd] = (c / U - 1)[hu & ~hd]; g[hd & ~hu] = (1 - c / D_)[hd & ~hu]; b = hu & hd; g[b] = np.minimum(D_ / U - 1, 1 - U / D_)[b]; g = g[sg.notna() & g.notna()]; sd = np.log(load("SOXX").close).diff().rolling(20).std().shift(1).reindex(g.index)
F = pd.read_pickle("C:/Users/peter/.claude/jobs/4cc411d4/tmp/verify3/factorial.pkl"); idx = C[1].index; cand = {"核心": C[1].pnl.values, "我的定義": F[("II", 1, 1, 1, 1)]}
for cst in (.0014, .0020):
    p = ((g - .00013 * hu.reindex(g.index) - cst) * np.minimum(1, .02 / (3 * sd))).reindex(idx).fillna(0).values
    for lab, x in cand.items():
        rng = np.random.default_rng(5); n = len(p); z = []
        for _ in range(2000):
            i = (rng.integers(0, n - 60, n // 60 + 1)[:, None] + np.arange(60)).ravel()[:n]; z.append(S(x[i]) - S(p[i]))
        z = np.array(z); m = idx < "2024-01-01"; print("  B1 成本 %.2f%%(S %.2f;2010–2023 %.2f、2024 起 %.2f)|%s S %.2f → 差 %+.2f ± %.2f,≤0 機率 %.0f%%" % (cst * 100, S(p), S(p[m]), S(p[~m]), lab, S(x), S(x) - S(p), z.std(), (z <= 0).mean() * 100))
    print("     合理預期 S 0.6 對 B1 %.2f:差 %+.2f,抽樣標準誤約 %.2f" % (S(p), .6 - S(p), (2 / (n / 252)) ** .5))
print("== (3) 1987:上限觸發後不停,當天收盤照目標恢復(再差 1 / 5 / 10%)")
for lab, q in (("9檔半導體", chips("1985-01-01", "1989-12-31")), ("^GSPC", load("^GSPC")), ("^NDX", load("^NDX"))):
    q = q[(q.index <= "1989-12-31") & (q.index >= "1984-06-01")]; ix, w, r, lo, hi, op = prep(q, "1986-01-02"); cd = caldays(ix); out = []
    for slip in (.01, .05, .10):
        hh = 0.; p = np.zeros(len(w)); hit = []
        for i in range(len(w)):
            p[i] = -max(hh, 0) * .00039 * cd[i]
            if hh and hh * (lo[i] if hh > 0 else hi[i]) <= -.10: p[i] -= .10 + abs(hh) * (slip + .0007); hh = 0.; hit.append(i)
            else: p[i] += hh * r[i]; hh *= 1 + r[i]
            if (w[i] == 0 and hh) or w[i] * hh < 0 or abs(w[i] - hh) > .25 * max(abs(w[i]), abs(hh), 1e-12): p[i] -= abs(w[i] - hh) * .0007; hh = w[i]
        s = pd.Series(p, ix)["1987-10-12":"1987-10-23"]; out.append("最差日 %.0f%% 兩週 %.0f%% 觸發 %s" % (s.min() * 100, s.sum() * 100, [str(ix[i].date())[5:] for i in hit if pd.Timestamp("1987-10-12") <= ix[i] <= pd.Timestamp("1987-10-23")]))
    print("  ", lab, "|".join(out))
print("== (4) 永續:一分鐘內最低相對上一分鐘收盤"); k = pd.read_pickle(os.path.join(RAW, "perp_SOXLUSDT_1m.pkl")); m1 = k.low / k.close.shift(1) - 1; m5 = k.low.rolling(5).min() / k.close.shift(5) - 1; t = pd.to_datetime(k.open_time, unit="ms", utc=True).dt.tz_convert("America/New_York"); print("   1 分鐘最大跌 5 次:", [(str(t[i])[:16], round(m1[i] * 100, 1)) for i in m1.nsmallest(5).index], "|跌 > 3%% 的分鐘 %d、> 2%% %d;5 分鐘最大跌 %.1f%%" % ((m1 < -.03).sum(), (m1 < -.02).sum(), m5.min() * 100))
u = json.load(open(os.path.join(OUTD, "g10_external.json"), encoding="utf-8"))["美股組"]["table"]; print("== (5)", {a: (round(v["S 前"], 3), round(v["S 後"], 3)) for a, v in u.items() if min(v["S 前"], v["S 後"]) >= .44}, "|至少一段 < 0.10:", {a: (round(v["S 前"], 2), round(v["S 後"], 2)) for a, v in u.items() if min(v["S 前"], v["S 後"]) < .10})
