import pandas as pd, numpy as np
d=pd.read_pickle("soxl1m.pkl"); d.index=d.ny
pd.set_option("display.width",200)
w=d.loc["2026-11-20 19:00":"2026-11-23 04:30",["c","ic","mc","basis","qv","s"]].iloc[::60]
print(w.assign(basis=(w.basis*100).round(3),qv=w.qv.round(0)).to_string())
