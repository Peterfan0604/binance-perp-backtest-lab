# -*- coding: utf-8 -*-
import os, json, time
from rb_common import *
from rb_lib import *
import pandas as pd

set_idle()
P = load_panel()
prep_fund(P)
T = int(P["T"]); N = int(P["N"]); syms = P["syms"]
t, j, fd = l_candidates(P)
print("L candidates:", len(t))
keep = keep_entry(P, t, j)
print("dropped by delist block:", [(str(syms[jj]), ts(tt)) for tt, jj in zip(t[~keep], j[~keep])])
t, j, fd = t[keep], j[keep], fd[keep]
d = -np.ones(len(t))
res = {}
for H in (72, 168, 336):
    sim = simulate(P, t, j, d, H)
    st, net, sl = series_stats(P, sim, H)
    res[H] = st
    print("H%d" % H, {k: (round(v, 4) if isinstance(v, float) else v) for k, v in st.items()})
    if H == 168:
        sim168, net168, sl168 = sim, net, sl
off = pd.read_csv(os.path.join(BT, "research_out", "hourly_lab", "hourly_primary.csv"))
off = off.sort_values("hour").reset_index(drop=True)
hrs = H0 + np.arange(T) * HOUR
mine = pd.Series(net168, index=hrs[sl168])
o = off.set_index("hour")["L"]
print("official rows", len(o), "first", ts((o.index.min() - H0) // HOUR), "last", ts((o.index.max() - H0) // HOUR), "NaN", int(o.isna().sum()))
print("mine rows", len(mine), "first", ts(sl168.start), "last", ts(sl168.stop - 1))
common = o.dropna().index.intersection(mine.index)
diff = (mine.loc[common] - o.loc[common])
print("common", len(common), "max|diff|", float(diff.abs().max()), "sum diff", float(diff.sum()), "corr", float(np.corrcoef(mine.loc[common], o.loc[common])[0, 1]))
print("ann mine %.6f official %.6f" % (mine.loc[common].mean() * ANN, o.loc[common].mean() * ANN))
big = diff.abs().sort_values(ascending=False).head(10)
for h, v in big.items():
    print("  diff at", ts((h - H0) // HOUR), "%.3e" % v, "mine %.6f off %.6f" % (mine.loc[h], o.loc[h]))
rows = []
for e in sim168["ev"]:
    jj = e["j"]; tt = e["t"]
    rows.append(dict(sym=str(syms[jj]), j=jj, t0=int(P["fh"][jj]), dec=tt, list_time=ts(P["fh"][jj]), dec_time=ts(tt), exit_row=e["b"],
                     dead=bool(P["lh"][jj] < T - 24), lh=int(P["lh"][jj]), gross=e["gross"], cost_fix=e["cost_fix"], cost_rng=e["cost_rng"], fund=e["fund"], w0=e["w0"]))
ev = pd.DataFrame(rows)
ev.to_csv(os.path.join(OUT, "rb_L_events_H168.csv"), index=False)
json.dump({str(k): v for k, v in res.items()}, open(os.path.join(OUT, "rb_L_stats.json"), "w"), indent=1)
pd.DataFrame({"hour": hrs[sl168], "L": net168}).to_csv(os.path.join(OUT, "rb_L_net_H168.csv"), index=False)
print("events saved", len(ev))
