# -*- coding: utf-8 -*-
from vg10_core2 import *
from vg10r2_b2 import chips
C = core()


def g2(w, r, cd, lo, hi, op=None, cap=.10, slip=.01, halt=False):
    h = 0.; p = np.zeros(len(w)); hit = []; gap = 0
    for i in range(len(w)):
        p[i] = -max(h, 0) * .00039 * cd[i]
        if h and h * (lo[i] if h > 0 else hi[i]) <= -cap:
            loss = cap
            if op is not None and h * op[i] < -cap: loss = -h * op[i]; gap += 1
            p[i] -= loss + abs(h) * (slip + .0007); h = 0.; hit.append(i)
            if halt: break
        else: p[i] += h * r[i]; h *= 1 + r[i]
        if (w[i] == 0 and h) or w[i] * h < 0 or abs(w[i] - h) > .25 * max(abs(w[i]), abs(h), 1e-12): p[i] -= abs(w[i] - h) * .0007; h = w[i]
    return p, hit, gap


D = []
for nm, s in zip(("I", "II"), C):
    u = load("^SOX") if nm == "I" else load("SOXL"); m = 3 if nm == "I" else 1; p0 = u.close.shift(1); f = lambda c: m * (u[c] / p0 - 1).reindex(s.index).fillna(0).values; D.append((s, f("low"), f("high"), f("open")))
print("== 上限 → 觸發(1995–2010 / 2010–2026)、S、MAR(當天收盤照目標再進場,再差 1%)")
for cap in (.10, .09, .08, .07, .06, .05, .04):
    o = [g2(s.target.values, s.ret.values, caldays(s.index), lo, hi, op, cap) for s, lo, hi, op in D]; q = [stats(z[0]) for z in o]; print("  %.0f%%:觸發 %d / %d(其中開盤就跳過停損價 %d / %d)S %.2f / %.2f MAR %.2f / %.2f 最差日 %.1f%% / %.1f%%" % (cap * 100, len(o[0][1]), len(o[1][1]), o[0][2], o[1][2], q[0]["S"], q[1]["S"], q[0]["mar"], q[1]["mar"], o[0][0].min() * 100, o[1][0].min() * 100))
print("== 開盤跳空(標的三倍 / SOXL 開盤相對昨收)× 昨天部位:對權益的傷害最大的幾天")
for (s, lo, hi, op), nm in zip(D, ("I", "II")):
    h = np.r_[0, s.held.values[:-1]]; z = pd.Series(h * op, s.index); print("  ", nm, {str(k.date()): (round(v * 100, 1), "部位 %.0f%%" % (h[s.index.get_loc(k)] * 100), "開 %.0f%%" % (op[s.index.get_loc(k)] * 100)) for k, v in z.nsmallest(4).items()})
b = D[1]; print("   SOXL 開盤跳空 ≤ −15% 的日子:", {str(k.date()): round(v * 100, 1) for k, v in pd.Series(b[3], b[0].index)[lambda q: q <= -.15].items()})
print("== 延長時段(yf_SOXL_1h_ext):昨天 16:00 → 今天 16:00 之間的最低 / 最高,和只看正常時段比")
e = pd.read_csv(os.path.join(ROOT, "spot_cache", "soxl", "yf_SOXL_1h_ext.csv")); t = pd.to_datetime(e.iloc[:, 0], unit="s", utc=True).dt.tz_convert("America/New_York"); e["t"] = t.values if t.dt.tz is None else t; s, y = C[1], load("SOXL"); idx = s.index[(s.index > pd.Timestamp(str(t.min().date()))) & (s.index <= pd.Timestamp(str(t.max().date())))]; H = s.held.shift(1); out = []
tn = t.dt.tz_localize(None).values; lo_, hi_ = e.low.values, e.high.values
for k in idx:
    i = s.index.get_loc(k); a, z = s.index[i - 1] + pd.Timedelta(hours=16), k + pd.Timedelta(hours=16); m = (tn >= np.datetime64(a)) & (tn < np.datetime64(z)); pc = y.close[s.index[i - 1]]
    if m.any(): h = H[k]; out.append((k, h, lo_[m].min() / pc - 1, hi_[m].max() / pc - 1, y.low[k] / pc - 1, y.high[k] / pc - 1))
o = pd.DataFrame(out, columns=["day", "h", "xlo", "xhi", "rlo", "rhi"]).set_index("day"); o["ext"] = np.where(o.h > 0, o.h * o.xlo, o.h * o.xhi); o["rth"] = np.where(o.h > 0, o.h * o.rlo, o.h * o.rhi); print("   天數 %d(%s ~ %s);含盤前盤後的當日最不利(對權益)最差 5 天:" % (len(o), o.index[0].date(), o.index[-1].date())); print((o.nsmallest(5, "ext")[["h", "xlo", "rlo", "ext", "rth"]] * 100).round(1).to_string())
print("== 永續 24 小時(05-18 ~ 12-18):昨天成交 → 今天成交之間的最低 / 最高")
k = pd.read_pickle(os.path.join(RAW, "perp_SOXLUSDT_1m.pkl")); d = pd.read_csv(os.path.join(OUTD, "g10_perp_daily.csv"), parse_dates=["day"]).set_index("day"); ot, kl, kh = k.open_time.values, k.low.values, k.high.values; w = []
for i in range(1, len(d)):
    m = slice(np.searchsorted(ot, d.t.iloc[i - 1]), np.searchsorted(ot, d.t.iloc[i])); h = d.held.iloc[i - 1]; pc = d.before.iloc[i - 1]; w.append((d.index[i], h, kl[m].min() / pc - 1, kh[m].max() / pc - 1))
w = pd.DataFrame(w, columns=["day", "h", "lo", "hi"]).set_index("day"); w["bad"] = np.where(w.h > 0, w.h * w.lo, w.h * w.hi); print((w.nsmallest(4, "bad") * 100).round(1).to_string())
print("== 停損價用目標算、但實際部位因 25% 門檻沒調整:實際虧損 / 上限"); 
for nm, s in zip(("I", "II"), C):
    z = s[(s.target * s.held > 0) & (s.held.abs() > .10)]; q = (z.held / z.target); print("   %s 部位 > 10%% 的日子:held/target 10/50/90/最大 = %s → 照目標掛的停損最多賠 %.1f%%" % (nm, np.percentile(q, [10, 50, 90, 100]).round(2), 10 * q.max()))
