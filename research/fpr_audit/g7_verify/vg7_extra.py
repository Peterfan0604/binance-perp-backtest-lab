import pandas as pd, numpy as np, json
import vg7_intraday as V
from vg7_i3_variants import variant
res={s['name']:s for s in json.load(open('research_out/soxl_lab/results.json',encoding='utf-8'))['strategies']}
def full_stats(x):
    x=np.asarray(x,float); eq=np.concatenate([[0],np.cumsum(x)]); k=int(np.ceil(.05*len(x))); s=np.sort(x)[:-k]
    pf=lambda y: y[y>0].sum()/(-y[y<0].sum())
    return dict(win=(x>0).mean(),mdd=(np.maximum.accumulate(eq)-eq).max(),worst=x.min(),pf_trim=pf(s))
t=V.run_i3(variant(False)); t=t[t.seg.notna()]
for sg in ('開發','驗證','最終'):
    g=t[t.seg==sg]; m=full_stats(g.gross-.0014-g.fund); r=res['I3']['segments'][sg]['base']
    print('I3',sg,' '.join(f"{k}:{m[k]:.6f}/{r[k]:.6f}" for k in m))
x=(t.gross-.0014-t.fund).values; g=pd.factorize(t.day)[0]
w=np.bincount(g,np.clip(x,0,None)); l=np.bincount(g,np.clip(-x,0,None)); rng=np.random.default_rng(99)
v=[]
for _ in range(20000):
    i=rng.integers(0,len(w),len(w)); v.append(w[i].sum()/l[i].sum())
print('I3 拔靴 95%% 我=[%.3f, %.3f]  報告=%s'%(*np.percentile(v,[2.5,97.5]),[round(q,3) for q in res['I3']['boot95']]))
for f in ('yf_SOXL_1h.csv','yf_SOXL_1h_ext.csv'):
    d=pd.read_csv('spot_cache/soxl/'+f); j=(d.open/d.close.shift(1)-1).abs()
    print(f,'相鄰棒 |開/前收-1| 最大',round(j.max(),4),pd.to_datetime(d.ts[j.idxmax()],unit='s',utc=True))
k=pd.read_csv('spot_cache/soxl/kl_SOXLUSDT_15m_720d.csv'); j=(k.open/k.close.shift(1)-1).abs(); print('永續 15m 最大跳價',round(j.max(),4))
