# -*- coding: utf-8 -*-
import sys
from vg10_core2 import *
import vg10_core2 as V2
sys.path.insert(0, ROOT)
os.chdir(ROOT)
import soxl_lab3 as G
import soxl_lab5 as K

which = sys.argv[1]
rng = np.random.default_rng(11)

if which == "mine":
    S = core(); full = {n: s for n, s in zip(("I", "II"), S)}
    import vg10_core as V1
    orig = V1.load
    bad = 0; cnt = 0; mx = 0
    for nm, sig, px, beg in (("I", "^SOX", None, BEG), ("II", "SOXX", "SOXL", SPLIT)):
        f = full[nm]
        cuts = list(f.index[rng.integers(5, len(f), 22)]) + [f.index[-1], f.index[-2]]
        big = f.index[(f.target.abs() > .15)]; cuts += list(big[rng.integers(0, len(big), 12)])
        raw = {t: orig(t) for t in (sig, "^VIX", "^IRX") + ((px,) if px else ())}
        for T in cuts:
            s = raw[sig]; s = s[s.index <= T]
            v = raw["^VIX"].close; v = v[v.index <= T].reindex(s.index).ffill().values
            I, pa, pb, A, B = signals(s, v, beg=BEG if nm == "I" else None)
            t = target(pa.mean(1), pb.mean(1), I["sd20"]); k = s.index >= beg
            d = np.abs(t[k] - f.target.reindex(s.index[k]).values); mx = max(mx, d.max()); bad += d.max() > 1e-9; cnt += 1
            assert abs(t[-1] - f.target[T]) < 1e-9
    print("我的引擎:截斷 %d 次,不一致 %d 次,最大差 %.1e(含截止當天)" % (cnt, bad, mx))
elif which == "theirs":
    keep = G.rd; full = {}
    for nm, args in (("I", ("^SOX", None) + G.SEALED), ("II", ("SOXX", "SOXL") + G.SEEN)):
        f = K.build(*args); full[nm] = pd.Series(K.core(f)[0], index=f.index)
    cache = {t: keep(t) for t in ("^SOX", "SOXX", "SOXL", "^VIX", "^IRX")}
    bad = cnt = 0; mx = 0; nz = 0
    for nm, args in (("I", ("^SOX", None) + G.SEALED), ("II", ("SOXX", "SOXL") + G.SEEN)):
        F = full[nm]; big = F.index[F.abs() > .12]
        cuts = [q for q in list(F.index[rng.integers(260, len(F), 7)]) + list(big[rng.integers(0, len(big), 6)]) + [F.index[-1]] if q > F.index[230]]
        for T in cuts:
            G.rd = lambda t, T=T: cache[t][cache[t].index <= T]
            try:
                f = K.build(args[0], args[1], args[2], str(T.date())); w = pd.Series(K.core(f)[0], index=f.index)
            finally:
                G.rd = keep
            assert w.index[-1] == T
            d = (w - F.reindex(w.index)).abs(); mx = max(mx, d.max()); bad += d.max() > 1e-9; cnt += 1; nz += abs(w.iloc[-1]) > .02
    print("soxl_lab5:截斷 %d 次,不一致 %d 次,最大差 %.1e;截止當天部位非零(>2%%)%d 次" % (cnt, bad, mx, nz))
else:
    x, y, v, s = load("SOXX"), load("SOXL"), load("^VIX"), load("^SOX")
    a = pd.concat([x.close.pct_change(), y.close.pct_change()], axis=1).dropna(); a.columns = ["x", "y"]
    print("SOXL 對 SOXX 日報酬相關:lag −1 %.3f / 0 %.3f / +1 %.3f;斜率 %.3f;殘差標準差 %.2f%%" % (a.y.shift(1).corr(a.x), a.y.corr(a.x), a.y.shift(-1).corr(a.x), np.polyfit(a.x, a.y, 1)[0], (a.y - 3 * a.x).std() * 100))
    for nm, z in (("SOXX", x), ("^SOX", s)):
        q = pd.concat([z.close.pct_change(), np.log(v.close).diff()], axis=1).dropna(); q.columns = ["x", "v"]
        print(nm, "對 VIX 變化相關:VIX 前一天 %.3f / 同一天 %.3f / 後一天 %.3f" % (q.v.shift(1).corr(q.x), q.v.corr(q.x), q.v.shift(-1).corr(q.x)))
    q = pd.concat([x.close.pct_change(), s.close.pct_change()], axis=1).dropna(); q.columns = ["x", "s"]; print("SOXX 對 ^SOX 同日相關 %.3f" % q.corr().iloc[0, 1])
    print("VIX 已知收盤:", {d: float(v.close[d]) for d in ("2008-10-27", "2011-08-08", "2018-02-05", "2020-03-16")})
    for t in ("^SOX", "SOXX", "SOXL"):
        z = load(t); miss = [d for d in z.index if d not in v.index]
        print(t, "首日", z.index[0].date(), "列數", len(z), "沒有 VIX 的日子", len(miss), [str(m.date()) for m in miss[:5]], "高低不含收盤的列", int(((z.close > z.high + 1e-6) | (z.close < z.low - 1e-6)).sum()), "高=低", int((z.high <= z.low).sum()),
              "週末列", int((z.index.dayofweek > 4).sum()), "間隔>5天", int((np.diff(z.index.values).astype("timedelta64[D]").astype(int) > 5).sum()))
    S = core(); 
    for s_ in S:
        c0 = np.corrcoef(s_.held.values[:-1] * s_.ret.values[1:], s_.pnl.values[1:])[0, 1]; c1 = np.corrcoef(s_.held.values * s_.ret.values, s_.pnl.values)[0, 1]
        print("損益 vs 昨日部位×今日報酬 相關 %.4f;vs 今日部位×今日報酬 %.4f;若偷吃當天報酬 S = %.2f" % (c0, c1, stats(s_.held.values * s_.ret.values)["S"]))
