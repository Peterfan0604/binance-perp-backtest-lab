import sys, os, json, types, csv, io, contextlib
from datetime import date, datetime, timedelta, timezone
botdir, tmp, research = sys.argv[1:4]
sys.path.insert(0, botdir); os.environ["QR_RESEARCH_DIR"] = research
src = open(os.path.join(botdir, "test_soxl_b1.py"), encoding="utf-8").read().split("# ============================== 日曆與數字")[0]
T = types.ModuleType("T"); T.__file__ = os.path.join(botdir, "test_soxl_b1.py"); exec(compile(src, "T", "exec"), T.__dict__)
B, lt = T.B, T.lt
sys.path.insert(0, research)
import pandas as pd, numpy as np, soxl_lab2 as L2
def load(iv): return [(int(r[0]), *map(float, r[1:5])) for r in list(csv.reader(open(f"{tmp}/soxl_{iv}.csv")))[1:]]
m1, m15 = load("1m"), load("15m"); i1 = {r[0]: k for k, r in enumerate(m1)}
class W(T.World):
    def public_get(self, url, p):
        a, step = (m1, 60000) if p["interval"] == "1m" else (m15, 900000)
        k0 = max(0, -(-(p["startTime"] - a[0][0]) // step)); out = []
        for r in a[k0:k0 + p["limit"]]:
            if r[0] > self.now: break
            if step == 60000 and r[0] == self.now // 60000 * 60000:
                r = (r[0], *self.m1[r[0]])
            out.append([r[0], *map(str, r[1:]), "1", 0, "1"])
        return out
    def _fire(self, aid):
        a = self.algos[aid]; t, buy, px = a["trig"], a["side"] == "BUY", self.px
        if not HARSH and ((self.prev < t) if buy else (self.prev > t)):
            self.px = t
        super()._fire(aid); self.px = px
HARSH = len(sys.argv) > 4
rows, d = [], date(2026, 6, 5)
while d <= date(2026, 12, 15):
    ses = B.session(d)
    if not ses: d += timedelta(days=1); continue
    w = W(now=ses["open_ms"] - 20 * 60000, px=m1[i1[ses["open_ms"]]][1], equity=1e6); b = T.Bot(w); b.tick()
    got_prep = (b.b1.get("prep") or {}).get("date") == d.isoformat()
    w.now = ses["open_ms"]; k = i1[ses["open_ms"]]; last = 0
    while w.now < ses["close_ms"] + 90000:
        t, o, h, l, c = m1[k]; k += 1
        for j, px in enumerate((o, l, h, c) if c >= o else (o, h, l, c)):
            w.now = t + j * 15000; w.prev = px if j == 0 else w.px; w.move(px, 0); b.tick()
    r = (b.b1.get("closed") or [None])[0]
    day = dict(day=d.isoformat(), prep=got_prep, result=b.b1.get("last_result"), clean=T.clean(w))
    if r:
        n = r["notional"]; day.update(U=r["U"], L=r["L"], side=0 if len(r["legs"]) == 2 else (1 if "LONG" in r["legs"] else -1),
            gross=sum((g["exit"] - g["entry"]) * g["qty"] * (1 if s == "LONG" else -1) for s, g in r["legs"].items()) / n,
            real=sum((1 if x["side"] == "SELL" else -1) * float(x["qty"]) * float(x["price"]) for x in w.trades) / n)
    rows.append(day); d += timedelta(days=1)
R = pd.DataFrame(rows)
b15 = {r[0]: (r[1], r[4]) for r in m15}; res = []
for d in [date.fromisoformat(x) for x in R.day]:
    ses = B.session(d); g = B.sigma_prev_close(b15, d)
    if not g: res.append({}); continue
    bars = pd.DataFrame([r for r in m15 if ses["open_ms"] <= r[0] < ses["close_ms"]], columns=["ts", "open", "high", "low", "close"])
    u, l = B.bands(bars.open[0], g[1], g[0]); x = L2.b1_path(bars, u, l, lambda *a: 0.0)
    res.append(dict(rU=u, rL=l, **({k: x[k] for k in ("side", "gross")} if x else {})))
Q = pd.DataFrame(res).rename(columns=dict(side="rside", gross="rgross")); D = pd.concat([R, Q], axis=1); D.to_csv(f"{tmp}/replay.csv", index=False)
print("交易日", len(D), "σ 算得出", int(D.rU.notna().sum()), "收盤後全部收乾淨", bool(D.clean.all()))
t = D[D.side.notna() | D.rside.notna()]; print("有交易的日子:模組", int(D.side.notna().sum()), "研究", int(D.rside.notna().sum()), "方向不同", int((t.side.fillna(9) != t.rside.fillna(9)).sum()))
e = (D.real - D.rgross).dropna(); print("逐日毛報酬差(模組 − 研究):平均 %.5f 中位 %.5f 最大絕對值 %.5f" % (e.mean(), e.median(), e.abs().max()))
def pf(x, c): x = x.dropna() - c; return x[x > 0].sum() / -x[x <= 0].sum()
for c in (0.0014, 0.002, 0.0025, 0.003): print(f"來回成本 {c:.2%}  PF 模組 {pf(D.real, c):.3f}  研究(同 σ){pf(D.rgross, c):.3f}")
print(t[(t.side.fillna(9) != t.rside.fillna(9)) | ((t.real - t.rgross).abs() > 0.004)][["day", "result", "U", "rU", "L", "rL", "side", "rside", "real", "rgross"]].round(4).to_string())
print(D.result.value_counts().to_dict())
