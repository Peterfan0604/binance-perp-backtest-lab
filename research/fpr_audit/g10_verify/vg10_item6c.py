# -*- coding: utf-8 -*-
from vg10_core2 import *
import vg10_core2 as V2
C = core(); n1 = len(C[0]); r = np.r_[C[0].ret.values, C[1].ret.values]; idx = C[0].index.append(C[1].index); cd = np.r_[caldays(C[0].index), caldays(C[1].index)]
K = np.concatenate([np.nan_to_num(np.minimum(1, .02 / (3 * V2._cache[k]["sd"]))) for k in ("I", "II")]); acct = lambda w: account(w, r, cd, rel="max")[1]
A = np.r_[V2._cache["I"]["a"], V2._cache["II"]["a"]] * K; B = np.r_[V2._cache["I"]["b"], V2._cache["II"]["b"]] * K
v = VIX.copy(); m10 = v / v.rolling(10).mean(); r2 = pd.Series(wilder_rsi(v.values, 2), v.index); r5 = v / v.shift(5) - 1; st = np.sign(v.diff()); up3 = (st > 0) & (st.shift(1) > 0) & (st.shift(2) > 0)
VS = [m10 > 1.05, m10 > 1.10, m10 > 1.20, r2 > 90, r2 > 95, r5 > .2, up3]; V = []
for k in ("I", "II"):
    d = V2._cache[k]; I = d["I"]; z = np.zeros(len(d["idx"]), bool); EX = [(I["c"] > I["sma5"], 10), (I["rsi2"] > 50, 10), (I["r1"] > 0, 10), (z, 1), (z, 3), (z, 5), (z, 10)]; V.append(run_rules([(None, q.reindex(d["idx"]).fillna(False).values.astype(bool), x, z, z, m) for q in VS for x, m in EX], True, False).mean(1))
V = np.concatenate(V) * K; mth = idx.year * 12 + idx.month; mth = mth.values; k_ = np.zeros(len(idx), int); e_ = np.zeros(len(idx), int); c = 0
for t in range(len(idx)): c = 1 if t == 0 or mth[t] != mth[t - 1] else c + 1; k_[t] = c
c = 0
for t in range(len(idx) - 1, -1, -1): c = 1 if t == len(idx) - 1 or mth[t] != mth[t + 1] else c + 1; e_[t] = c
TOM = np.mean([((e_ <= a) | (k_ <= b - 1)) for a in (1, 2, 3) for b in (2, 3, 4)], 0) * K; nx = np.r_[idx.month.values[1:], idx.month.values[-1]]; WIN = np.isin(nx, (11, 12, 1, 2, 3, 4)) * K
full = [load("^SOX").close, load("SOXX").close]; TR = np.mean([np.concatenate([(f.reindex(s.index) > f.rolling(n).mean().reindex(s.index)).values for f, s in zip(full, C)]) for n in (50, 100, 150, 200, 250)], 0) * K
nz = lambda w: w / acct(w).std() * .004; F = dict(拉回A=A, 恐慌B=B, VIX急升=V, 冬半年=WIN, 月底月初=TOM, 趨勢=TR)


def rep(n, w):
    p = acct(w); a, b, c = stats(p[:n1]), stats(p[n1:]), stats(p); print("  %-22s 95–10 S %.2f MAR %.2f | 10–26 S %.2f MAR %.2f | 合計 S %.2f MAR %.2f" % (n, a["S"], a["mar"], b["S"], b["mar"], c["S"], c["mar"])); return p


P = {n: rep(n, w) for n, w in F.items()}; rep("A + B 等風險", nz(A) + nz(B)); rep("六個家族等風險", sum(nz(w) for w in F.values())); rep("不含 A、B 的四個", sum(nz(w) for n, w in F.items() if n not in ("拉回A", "恐慌B")))
print("  損益相關:", pd.DataFrame(P).corr().round(2).to_string())
