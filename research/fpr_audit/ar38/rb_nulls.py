# -*- coding: utf-8 -*-
import os, json, time, sys
from rb_common import *
from rb_lib import *
import pandas as pd

set_idle()
P = load_panel(); prep_fund(P)
T = int(P["T"]); N = int(P["N"]); syms = [str(s) for s in P["syms"]]
fh, lh = P["fh"], P["lh"]
em, dead = entry_max(P)
t, j, fd = l_candidates(P)
k = keep_entry(P, t, j)
t, j = t[k], j[k]
d = -np.ones(len(t))
H = 168
NR = int(sys.argv[1]) if len(sys.argv) > 1 else 300
sim = simulate(P, t, j, d, H)
real, _, sl = series_stats(P, sim, H)
s0 = real["s0"]
print("real", {k_: round(v, 4) for k_, v in real.items() if isinstance(v, float)})
rng = np.random.default_rng(2038)
B = P["B"]; U = P["U"]


def run(tt, jj, beta=None):
    s = simulate(P, tt, jj, -np.ones(len(tt)), H, beta=beta)
    st, _, _ = series_stats(P, s, H, s0=s0)
    return st


res = {"a": [], "a_bhat": [], "b1": [], "b2": [], "b3": []}
t_start = time.time()
age = t[:, None] * 0
for r in range(NR):
    ta, ja, ba = [], [], []
    for i in range(len(t)):
        jj = j[i]; a0 = int(fh[jj])
        kmax = min(83, (int(em[jj]) - a0 - 24) // 24)
        if kmax < 7:
            continue
        kk = int(rng.integers(7, kmax + 1))
        s_ = a0 + 24 + 24 * kk
        ta.append(s_); ja.append(jj); ba.append(float(B[s_ // 24, jj]))
    ta = np.array(ta); ja = np.array(ja)
    res["a"].append(run(ta, ja))
    res["a_bhat"].append(run(ta, ja, beta=np.array(ba)))
    tb1, jb1, bb1, tb2, jb2, bb2 = [], [], [], [], [], []
    for i in range(len(t)):
        dd = int(t[i]) // 24
        mem = np.nonzero(U[dd])[0]
        mem = mem[(mem != j[i]) & (em[mem] >= t[i])]
        if len(mem):
            x = int(rng.choice(mem)); tb1.append(t[i]); jb1.append(x); bb1.append(float(B[dd, x]))
        old = mem[(t[i] - fh[mem]) >= 90 * 24]
        if len(old):
            x = int(rng.choice(old)); tb2.append(t[i]); jb2.append(x); bb2.append(float(B[dd, x]))
    res["b1"].append(run(np.array(tb1), np.array(jb1), beta=np.array(bb1)))
    res["b2"].append(run(np.array(tb2), np.array(jb2)))
    res["b3"].append(run(np.array(tb2), np.array(jb2), beta=np.array(bb2)))
    if (r + 1) % 25 == 0:
        print("run %d (%.0fs)" % (r + 1, time.time() - t_start), flush=True)
out = {"real": real}
for kk, v in res.items():
    df = pd.DataFrame(v)
    out[kk] = dict(n=len(df), t_gross_mean=float(df.t_gross.mean()), t_gross_sd=float(df.t_gross.std(ddof=1)), t_mean=float(df.t.mean()), t_sd=float(df.t.std(ddof=1)),
                   ann_mean=float(df.ann.mean()), ann_sd=float(df.ann.std(ddof=1)), ann_gross_mean=float(df.ann_gross.mean()),
                   z_gross=float((real["t_gross"] - df.t_gross.mean()) / df.t_gross.std(ddof=1)),
                   z_net=float((real["t"] - df.t.mean()) / df.t.std(ddof=1)),
                   p_emp_gross=float((df.t_gross >= real["t_gross"]).mean()), p_emp_net=float((df.t >= real["t"]).mean()),
                   p_emp_ann=float((df.ann >= real["ann"]).mean()))
    df.to_csv(os.path.join(OUT, "rb_null_%s.csv" % kk), index=False)
    print(kk, {k_: round(v_, 4) if isinstance(v_, float) else v_ for k_, v_ in out[kk].items()})
json.dump(out, open(os.path.join(OUT, "rb_nulls.json"), "w"), indent=1)
