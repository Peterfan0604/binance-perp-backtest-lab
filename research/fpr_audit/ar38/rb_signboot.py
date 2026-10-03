# -*- coding: utf-8 -*-
import os, json
from rb_common import *
from rb_lib import *
import pandas as pd
set_idle()
P = load_panel(big=("retp",))
E = pd.read_csv(os.path.join(OUT, "rb_L_unit_events2.csv"))
R, btcp, ewrp = P["retp"], P["btcp"], P["ew_residp"]
paths = []
for _, e in E.iterrows():
    rows = np.arange(int(e.t), int(e.b) + 1)
    x = -(np.nan_to_num(R[rows + 1, int(e.j)].astype(float)) - btcp[rows + 1] - ewrp[rows + 1])
    paths.append(x - x.mean())
rng = np.random.default_rng(11)
fr, med, mn = [], [], []
for r in range(200):
    s = np.array([p[rng.integers(0, len(p), len(p))].sum() for p in paths])
    fr.append((s < 0).mean()); med.append(np.median(s)); mn.append(s.mean())
real_fr = float((E.h < 0).mean()); real_med = float(E.h.median())
o = dict(real_frac_neg=real_fr, null_frac_neg_mean=float(np.mean(fr)), null_frac_neg_sd=float(np.std(fr, ddof=1)), real_median=real_med,
         null_median_mean=float(np.mean(med)), null_median_sd=float(np.std(med, ddof=1)))
o["z_frac"] = (o["null_frac_neg_mean"] - real_fr) / o["null_frac_neg_sd"]
print(o)
json.dump(o, open(os.path.join(OUT, "rb_signboot.json"), "w"), indent=1)
