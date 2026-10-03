# -*- coding: utf-8 -*-
from rb_common import *
import pandas as pd, os
P = load_panel()
T = int(P["T"]); syms = [str(s) for s in P["syms"]]
fh, lh, op, cl = P["fh"], P["lh"], P["op"], P["cl"]
D = pd.read_csv(os.path.join(OUT, "rb_L_data.csv"))
lhs = np.array(lh)
for _, e in D.iterrows():
    j = int(e.j); a = int(fh[j])
    near = np.nonzero((np.abs(lhs - a) <= 96) & (np.arange(len(syms)) != j) & (lhs < T - 24) & (lhs >= 0))[0]
    for k in near:
        r = float(op[a, j]) / float(cl[lh[k], k])
        lg = np.log10(r); dev = abs(lg - round(lg))
        if dev < np.log10(1.15):
            print(e.sym, ts(a), "<-", syms[k], ts(lh[k]), "ratio %.4g" % r)
print("--- symbols containing KAIA/POL/RENDER/SUSDT/SKY/BEAMX/RAYSOL/DODOX/GUSDT/LUNA ---")
for s in syms:
    if any(x in s for x in ("KAIA", "POLUSDT", "RENDER", "SKY", "BEAMX", "RAYSOL", "DODOX", "LUNA", "MATIC", "RNDR", "FTMUSDT", "EOSUSDT", "MKRUSDT", "GALUSDT", "BTT", "HNT", "KLAY", "OMG", "TON")) or s in ("SUSDT", "GUSDT", "AUSDT", "AAVEUSDT", "LENDUSDT"):
        j = syms.index(s); print(s, ts(fh[j]) if fh[j] >= 0 else '-', ts(lh[j]) if lh[j] >= 0 else '-', "L" if s in set(D.sym) else "")
