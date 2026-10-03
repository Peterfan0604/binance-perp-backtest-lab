# -*- coding: utf-8 -*-
import os, re
from rb_common import *
import pandas as pd
P = load_panel()
T = int(P["T"]); syms = [str(s) for s in P["syms"]]
fh, lh, op, cl = P["fh"], P["lh"], P["op"], P["cl"]
D = pd.read_csv(os.path.join(OUT, "rb_L_data.csv"))
Lset = set(D.sym)
print("== SETTLED segments ==")
for j, s in enumerate(syms):
    if "SETTLED" in s:
        b = s
        while b.endswith("SETTLED"):
            b = b[:-7].rstrip("_")
        seg = [(x, ts(fh[syms.index(x)]) if fh[syms.index(x)] >= 0 else "-", ts(lh[syms.index(x)]) if lh[syms.index(x)] >= 0 else "-",
                float(cl[lh[syms.index(x)], syms.index(x)]) if lh[syms.index(x)] >= 0 else np.nan,
                float(op[fh[syms.index(x)], syms.index(x)]) if fh[syms.index(x)] >= 0 else np.nan, x in Lset)
               for x in syms if x == b or (x.startswith(b) and "SETTLED" in x)]
        print(s, "->", b, seg)
print()
print("== 換幣 / 同期下市:L 事件上市 ±7 天內有其他幣最後一根 ==")
lhs = np.array(lh)
cand = []
for _, e in D.iterrows():
    j = int(e.j); a = int(fh[j])
    near = np.nonzero((np.abs(lhs - a) <= 168) & (np.arange(len(syms)) != j) & (lhs < T - 24))[0]
    for k in near:
        r = float(op[a, j]) / float(cl[lh[k], k])
        cand.append((e.sym, ts(a), syms[k], ts(lh[k]), round(r, 4)))
for c in cand:
    print(c)
