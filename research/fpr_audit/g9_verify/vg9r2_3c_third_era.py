# -*- coding: utf-8 -*-
import io, contextlib
from vg9_fast import *
with contextlib.redirect_stdout(io.StringIO()):
    from vg9r2_2c_cross import TR, short, pull, ED

pfr = lambda r: pf(np.random.default_rng(0).normal(r, 1, 400000))
RV = np.array([-.1, 0, .05, .1, .15, .2, .25, .3, .35, .4, .5]); w = real_seg(); v = book(w["seg"], [R], last=True)[R]; v = v["net"][v["seg"] == 1]; z = (v - v.mean()) / v.std(ddof=1); PV = np.array([pf(z + r) for r in RV]); f = lambda r: float(np.interp(r, RV, PV)); print("比值 → PF(用 R 的損益形狀換算):", dict(zip(RV.round(2), PV.round(2))))
al = []
for minpf, lab in ((2.0, "兩折 PF 都 ≥2"), (2.2, "兩折 PF 都 ≥2.2(和 R 一樣)")):
    for sub, sl in ((lambda i: True, "全部"), (lambda i: pull[i], "順勢拉回")):
        res = []
        for h in range(3):
            o = [k for k in range(3) if k != h]; Q = []
            for i, (dy, x) in TR.items():
                if not short[i] or not sub(i): continue
                p = [x[(dy >= ED[k]) & (dy < ED[k + 1])] for k in range(3)]
                if min(len(p[o[0]]), len(p[o[1]])) < 20 or len(p[h]) < 15 or min(pf(p[o[0]]), pf(p[o[1]])) < minpf: continue
                t = ts(np.concatenate([p[o[0]], p[o[1]]]))
                if t < 3.5: continue
                g = p[h]; Q.append((g.mean() / g.std(ddof=1), 1 / len(g), pf(g)))
            Q = np.array(Q)
            if len(Q) >= 5: res.append((len(Q), Q[:, 0].mean(), max(Q[:, 0].var() - Q[:, 1].mean(), 0) ** .5, np.median(Q[:, 2])))
        res = np.array(res); m = res[:, 1].mean(); sd = np.sqrt((res[:, 2] ** 2).mean() + res[:, 1].var(ddof=1)); print("%s、%s、t≥3.5:各折條數 %s;第三個年代 PF 中位 %s;平均比值 %.3f → PF %.2f;80%% 區間(±1.28×%.3f)PF %.2f ~ %.2f;真實 PF≥2 的機率 %.0f%%" % (lab, sl, res[:, 0].astype(int).tolist(), res[:, 3].round(2).tolist(), m, f(m), sd, f(m - 1.2816 * sd), f(m + 1.2816 * sd), 100 * np.mean([f(q) >= 2 for q in np.random.default_rng(1).normal(m, max(sd, .02), 3000)])))
