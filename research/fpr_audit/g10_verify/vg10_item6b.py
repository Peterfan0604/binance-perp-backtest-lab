# -*- coding: utf-8 -*-
from vg10_core2 import *
import vg10_core2 as V2
C = core(); x = pd.concat([s.pnl for s in C]); T0 = "C:/Users/peter/.claude/jobs/4cc411d4/tmp/verify3/"
S = lambda v: v.mean() / v.std() * 252 ** .5

D = pd.read_pickle(T0 + "us_daily.pkl")["core"]; D = D[D.index >= BEG]; D["SOX"] = x; s = D.apply(S); print("== (a) 14 個市場 1995-06 起的核心 S:", s.round(2).to_dict())
Z = D.dropna(); R = np.corrcoef(Z.T.values); yrs = np.array([D[c].notna().sum() / 252 for c in D]); V = R / np.sqrt(np.outer(yrs, yrs)); y = s.values; n = len(y); best = None
for tau in np.linspace(0, .8, 81):
    W = V + tau ** 2 * np.eye(n); iW = np.linalg.inv(W); one = np.ones(n); mu = one @ iW @ y / (one @ iW @ one); e = y - mu; ll = -.5 * np.linalg.slogdet(W)[1] - .5 * e @ iW @ e - .5 * np.log(one @ iW @ one)
    if best is None or ll > best[0]: best = (ll, tau, mu, W, iW)
ll, tau, mu, W, iW = best; post = mu + tau ** 2 * iW @ (y - mu); pv = tau ** 2 - tau ** 4 * np.diag(iW); print("   共同平均 %.2f、市場間真差異 τ %.2f → SOX 收縮後 S %.2f(±%.2f);NDX %.2f、GSPC %.2f、XLK %.2f" % (mu, tau, post[-1], pv[-1] ** .5, *[post[list(D).index(c)] for c in ("^NDX", "^GSPC", "XLK")]))
rho = {c: round(float(np.corrcoef(Z[c], Z["SOX"])[0, 1]), 2) for c in D}; print("   和 SOX 核心日損益的相關:", rho, "|13 檔簡單平均 S %.2f、文件拿來收縮的 3 檔平均 %.2f(是 13 檔裡最高的 3 檔)" % (s[:-1].mean(), s[["^NDX", "^GSPC", "XLK"]].mean()), "排名:", s[:-1].sort_values(ascending=False).round(2).to_dict())

print("== (b) 逐年挑選(2003–2026,各家族用 1995 起到年初前 15 日的 t 值挑前 K,等風險)")
P, N_ = [], {}
for nm in ("I", "II"):
    d = V2._cache[nm]; k = np.nan_to_num(np.minimum(1, .02 / (3 * d["sd"]))); cd = caldays(d["idx"]); r = d["r"]
    for f, M in (("A", d["pa"]), ("B", d["pb"])):
        w = M * k[:, None]; z = np.zeros(w.shape); z[1:] = w[:-1] * r[1:, None] - np.maximum(w[:-1], 0) * .00039 * cd[1:, None]; z -= .0007 * np.abs(np.diff(w, axis=0, prepend=0)); N_.setdefault(f, []).append((w, z))
W_ = {f: np.vstack([q[0] for q in v]) for f, v in N_.items()}; X_ = {f: np.vstack([q[1] for q in v]) for f, v in N_.items()}; idx = x.index; r = np.r_[C[0].ret.values, C[1].ret.values]; cd = np.r_[caldays(C[0].index), caldays(C[1].index)]; yr = idx.year.values; s0 = np.searchsorted(yr, 2003)
def acct(w): return account(w, r, cd, rel="max")[1]
def pick(f, K):
    w = np.zeros(len(yr))
    for y_ in range(2003, 2027):
        c = np.searchsorted(yr, y_) - 15; z = X_[f][:c]; t = z.mean(0) / np.maximum(z.std(0), 1e-12); q = np.argsort(-t)[:K]; m = yr == y_; w[m] = W_[f][m][:, q].mean(1)
    return w
for K in (1, 10, 30, 1000):
    a, b = (pick(f, K) if K < 1000 else W_[f].mean(1) for f in ("A", "B")); a, b = a / acct(a)[s0:].std(), b / acct(b)[s0:].std(); q = stats(acct((a + b) * .003)[s0:]); print("   前 %4s 條:S %.2f MAR %.2f" % (K if K < 1000 else "全部", q["S"], q["mar"]), end=" |")
print()
n1 = len(C[0]); al = np.hstack([X_["A"], X_["B"]])
for tr, te, lab in ((slice(0, n1), slice(n1, None), "1995–2010 挑 → 2010–2026"), (slice(n1, None), slice(0, n1), "2010–2026 挑 → 1995–2010")):
    U = al[tr]; sd = U.std(0) + 1e-12; m = U.mean(0) / sd; cc = np.corrcoef(U.T); p = (m[:, None] + m[None]) / np.sqrt(2 + 2 * cc); iu = np.triu_indices(len(m), 1); o = np.argsort(-p[iu])[:200]; f = lambda Q: np.median([stats(Q[:, iu[0][j]] / sd[iu[0][j]] + Q[:, iu[1][j]] / sd[iu[1][j]])["mar"] for j in o]); g = lambda Q: np.median([S(Q[:, iu[0][j]] / sd[iu[0][j]] + Q[:, iu[1][j]] / sd[iu[1][j]]) for j in o]); print("   只在 360 條裡挑最好的 200 組配對,", lab, "當時 S %.2f MAR %.2f → 之後 S %.2f MAR %.2f" % (g(U), f(U), g(al[te]), f(al[te])))

print("== (c) 回撤")
e = x.cumsum(); pk = e.cummax(); dd = pk - e
for lab, q in (("1995–2010", C[0].pnl), ("2010–2026", C[1].pnl)):
    e = q.cumsum(); pk = np.maximum(e.cummax(), 0); d_ = pk - e; t1 = d_.idxmax(); t0 = e[:t1].idxmax(); rec = e[t1:][e[t1:] >= pk[t1]]; print("   %s 最大 %.1f%%:%s → %s,回到高點 %s;水下最久 %d 個交易日" % (lab, d_.max() * 100, t0.date(), t1.date(), rec.index[0].date() if len(rec) else "未回", max(len(list(g)) for k_, g in __import__("itertools").groupby((d_ > 1e-9).values) if k_)))
mo = x.groupby([x.index.year, x.index.month]).sum() * 100; print("   最差 5 個月", {"%d-%02d" % k: round(v, 1) for k, v in mo.nsmallest(5).items()}, "|虧錢月份 %.0f%%" % ((mo < 0).mean() * 100))

print("== (d) 暴跌情境:部位最大的日子")
h = pd.concat([s_.held for s_ in C]); sd = pd.concat([pd.Series(V2._cache[k]["sd"] * 3, V2._cache[k]["idx"]) for k in ("I", "II")]); print("   多單 ≥ 40%% 權益的天數 %d(%.1f%%);最大多單前 5 天" % ((h >= .4).sum(), (h >= .4).mean() * 100), {str(k.date()): round(v, 2) for k, v in h.nlargest(5).items()})
CH = ["INTC", "AMD", "TXN", "AMAT", "ADI", "KLAC", "MU", "LRCX", "TER"]; cl = pd.DataFrame({c: load(c).close for c in CH}); hi = pd.DataFrame({c: load(c).high / load(c).close.shift(1) for c in CH}); lo = pd.DataFrame({c: load(c).low / load(c).close.shift(1) for c in CH}); m = (cl.index >= "1985-01-01") & (cl.index <= "1988-12-31"); r1 = cl.pct_change(fill_method=None).clip(-.5, 1)[m].mean(axis=1).fillna(0); ew = (1 + r1).cumprod(); pv_ = ew.shift(1).fillna(1); px = pd.DataFrame(dict(close=ew, high=np.maximum(pv_ * hi[m].mean(axis=1), ew), low=np.minimum(pv_ * lo[m].mean(axis=1), ew)))
vx = pd.Series(18., index=ew.index); 
for d_, v_ in (("1987-10-14", 22.), ("1987-10-15", 28.), ("1987-10-16", 36.)): vx[pd.Timestamp(d_)] = v_
vx[vx.index >= "1987-10-19"] = 100.; I, pa, pb, A, B = signals(px, vx.values); t = pd.Series(target(pa.mean(1), pb.mean(1), I["sd20"]), px.index); a, b = pd.Series(pa.mean(1), px.index), pd.Series(pb.mean(1), px.index); q = slice("1987-10-13", "1987-10-27"); print(pd.DataFrame(dict(等權報酬=(r1 * 100).round(1), a=a.round(2), b=b.round(2), 目標=t.round(3), 次日三倍報酬=(3 * r1.shift(-1) * 100).round(0)))[q].to_string()); w = t[pd.Timestamp("1987-10-16")]; k = r1[pd.Timestamp("1987-10-19")]; print("   1987-10-19:9 檔等權 %.1f%% → 三倍 %.0f%%(每日再平衡 ETF 若盤中不熔斷);1 倍風險單日損益 %.0f%% 權益、2 倍 %.0f%%、3 倍 %.0f%%;10-20 再 %.1f%%" % (k * 100, 300 * k, w * 300 * k, 2 * w * 300 * k, 3 * w * 300 * k, r1[pd.Timestamp("1987-10-20")] * 100))
