# -*- coding: utf-8 -*-
import csv
import json
import sys
from datetime import date

import numpy as np

sys.path.insert(0, r"C:\Users\peter\.claude\jobs\e2f94fa4\tmp\verify_g5")
from common import *

R = load_results()
fo = json.loads((HYPO / "fomc_dates.json").read_text(encoding="utf-8"))
sched = [x for x in fo["scheduled"] if not x.get("future")]
fdates = sorted({x["date"] for x in sched})
print("scheduled non-future:", len(fdates), fdates[0], fdates[-1])
from collections import Counter
print(Counter(d[:4] for d in fdates))
wd = Counter(date.fromisoformat(d).strftime("%a") for d in fdates)
print("weekday distribution", wd)
odd = [d for d in fdates if date.fromisoformat(d).weekday() not in (1, 2)]
print("non Tue/Wed dates:", odd)

out = {}
for tk in ("SPY", "QQQ"):
    dates, adj, cl, meta = load_yahoo(tk)
    ds = [str(d) for d in dates]
    idx = {d: i for i, d in enumerate(ds)}
    for lag, fann, key in ((0, 0.005, "main"), (1, 0.005, "day_before"), (0, 0.05, "funding_5pct")):
        ev = []
        miss = []
        for t in fdates:
            if t < "2009-01-01" or t > ds[-1]:
                continue
            if t not in idx:
                miss.append(t)
                continue
            i = idx[t]
            ev.append((t, i - lag - 1, i - lag))
        e = np.array([v[1] for v in ev]); x = np.array([v[2] for v in ev])
        r = adj[x] / adj[e] - 1
        cal = (dates[x] - dates[e]).astype(int)
        net = r - 0.0014 - fann * cal / 365
        y = np.array([int(v[0][:4]) for v in ev])
        b = R["H2"][tk][key]
        mine = dict(n=len(ev), mean_net=net.mean(), mean_gross=r.mean(), win_rate=(net > 0).mean(),
                    p0915=net[y <= 2015].mean(), p16=net[y >= 2016].mean(), p22=net[y >= 2022].mean(),
                    drop5=drop_top(net), median=float(np.median(net)))
        rep = dict(n=b["n"], mean_net=b["mean_net"], mean_gross=b["mean_gross"], win_rate=b["win_rate"],
                   p0915=b["periods"]["2009–2015"]["mean_net"], p16=b["periods"]["2016–"]["mean_net"],
                   p22=b["periods"]["2022–"]["mean_net"], drop5=b["drop_top5_mean_net"], median=b["median_net"])
        print("\n== %s %s (missing %s) cal values %s" % (tk, key, miss, sorted(set(cal.tolist()))))
        for kk in mine:
            print("  %-10s rep=%-24r mine=%-24r rel=%.2e" % (kk, rep[kk], float(mine[kk]), rel(float(rep[kk]), float(mine[kk]))))
        out[(tk, key)] = (ev, r, net)

rows = list(csv.DictReader(open(OUT / "h2_events.csv", encoding="utf-8")))
mx = 0
for tk in ("SPY", "QQQ"):
    for key in ("main", "day_before"):
        sub = [r for r in rows if r["ticker"] == tk and r["window"] == key]
        ev, r, net = out[(tk, key)]
        assert len(sub) == len(ev)
        for rr, v, nn in zip(sub, ev, net):
            assert rr["fomc"] == v[0]
            mx = max(mx, abs(float(rr["net"]) - nn))
print("\nh2_events.csv max |net diff|:", mx)
for rr in rows[:3] + rows[-3:]:
    print(rr)
