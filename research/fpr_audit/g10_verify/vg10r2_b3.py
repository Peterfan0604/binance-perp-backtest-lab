# -*- coding: utf-8 -*-
from vg10_core2 import *
from vg10r2_b2 import guard, chips, CH
C = core()
D = []
for nm, s in zip(("I", "II"), C):
    u = load("^SOX") if nm == "I" else load("SOXL"); p0 = u.close.shift(1); m = 3 if nm == "I" else 1; lo, hi = (m * (u[c] / p0 - 1).reindex(s.index).fillna(0).values for c in ("low", "high")); D.append((s, lo, hi)); h = np.r_[0, s.held.values[:-1]]; bad = pd.Series(np.where(h > 0, h * lo, h * hi), s.index); print(nm, "當日最不利(盤中)虧損最大的 6 天:", {str(k.date()): round(v * 100, 1) for k, v in bad.nsmallest(6).items()})
print("cap  觸發次數(1995–2010 / 2010–2026)  恢復=當天收盤可再進場:S / MAR | 恢復=隔天起")
for cap in (.12, .10, .09, .08, .07, .06, .05, .04):
    for slip in (.01, .05):
        o = []
        for s, lo, hi in D:
            p, H, hit = guard(s.index, s.target.values, s.ret.values, lo, hi, cap=cap, slip=slip, stay=False); q = stats(p); o.append((len(hit), q["S"], q["mar"], q["dd"]))
        print("  %.0f%% 再差%.0f%%:%d / %d 次;S %.2f / %.2f MAR %.2f / %.2f 回撤 %.0f%% / %.0f%%" % (cap * 100, slip * 100, o[0][0], o[1][0], o[0][1], o[1][1], o[0][2], o[1][2], o[0][3] * 100, o[1][3] * 100))
for risk in (2., 3.):
    o = [guard(s.index, s.target.values, s.ret.values, lo, hi, cap=.10, slip=.01, stay=False, risk=risk) for s, lo, hi in D]; print("風險 %d 倍時 10%% 上限觸發 %d / %d 次" % (risk, len(o[0][2]), len(o[1][2])))
print("== 停用條款反應時間:SOXX 近況之後接 1980 年代 9 檔等權(只有收盤價 / 有高低價兩種 A)")
cl = pd.DataFrame({c: load(c).close for c in CH}); c0 = cl[(cl.index >= "1980-01-01") & (cl.index <= "1994-05-03")]; ew = (1 + c0.pct_change(fill_method=None).clip(-.5, 1).mean(axis=1).fillna(0)).cumprod()
def runA(px):
    I, pa, pb, A, B = signals(px, np.full(len(px), 10.)); r = np.nan_to_num(synth3(px.close.values, px.index)); r[0] = 0; a = pa.mean(1); return pd.Series(account(target(a, 0 * a, I["sd20"]), r, caldays(px.index), rel="max")[1], px.index)
pc = runA(pd.DataFrame(dict(close=ew, high=ew, low=ew))); ph = runA(chips("1980-01-01", "1994-05-03")); base = np.log(load("SOXX").close).diff().iloc[-1500:]; y = np.log(ew).diff(); out = []
for yr in range(1980, 1991):
    st = pd.Timestamp("%d-01-01" % yr); z = y[y.index >= st].dropna(); x = pd.concat([base, z]).reset_index(drop=True); ac = x.rolling(756).corr(x.shift(1)).values[1500:]; hit = int(np.argmax(ac >= .1)) if (ac >= .1).any() else -1; q1 = pc[pc.index >= st].iloc[:hit + 1].sum(); q2 = ph[ph.index >= st].iloc[:hit + 1].sum(); out.append((yr, hit, round(q1 * 100), round(q2 * 100)))
print("  (起始年, 觸發前交易日, 期間 A 損益%% 只有收盤, 期間 A 損益%% 有高低價):", out)
print("  範圍:%d ~ %d 天;A %d ~ %d%% / %d ~ %d%%" % (min(o[1] for o in out), max(o[1] for o in out), max(o[2] for o in out), min(o[2] for o in out), max(o[3] for o in out), min(o[3] for o in out)))
