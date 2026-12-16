import pandas as pd, numpy as np, json, copy
import vg7_intraday as V
from vg7_i3_variants import variant
NY=V.NY
days=variant(False)
res=json.load(open('research_out/soxl_lab/results.json',encoding='utf-8'))
RS={s['name']:s for s in res['strategies']}

print('=== (1) I1：訊號價用 15:30 那根的開盤（程式）vs 用 14:30 那根收盤（規則字面「該時點價格」）')
def run_i1(days,use_close5,mult=1.0):
    tr=[]; hist=[]; prev=None
    for r in days:
        if r['kind']!='full':
            prev=r['close']; continue
        if prev is not None:
            px=r['c'][5] if use_close5 else r['o'][6]
            ret=px/prev-1
            if len(hist)>=14 and ret!=0 and abs(ret)>=mult*np.mean(hist[-14:]):
                s=int(np.sign(ret)); tr.append((r['day'],r['venue'],s,r['ts'][6],r['ts'][6]+1800,r['o'][6],r['c'][6]))
            hist.append(abs(ret))
        prev=r['close']
    df=pd.DataFrame(tr,columns='day venue side t0 t1 e x'.split())
    df['fund']=[V.funding(v,s,a,b) for v,s,a,b in zip(df.venue,df.side,df.t0,df.t1)]
    df['gross']=df.side*(df.x/df.e-1); df['seg']=df.day.map(V.seg); return df
for u in (False,True):
    d=run_i1(days,u); lab='C[14:30收]' if u else 'O[15:30開]'
    out=[]
    for sg in ['開發','驗證','最終']:
        g=d[d.seg==sg]; b=V.stats(g.gross-.0014-g.fund); s=V.stats(g.gross-.003-g.fund); out.append(f"{sg} n={b['n']} PF={b['pf']:.4f}/{s['pf']:.4f}")
    print(' ',lab,' | '.join(out))
print('  報告:',' | '.join(f"{k} n={v['base']['n']} PF={v['base']['pf']:.4f}/{v['stress']['pf']:.4f}" for k,v in RS['I1']['segments'].items()))

print('\n=== (2) I3 替代對照 p（全期、基準成本）')
from vg7_i3_variants import V as _V
t=V.run_i3(days); t=t[t.seg.notna()].reset_index(drop=True)
t['net']=t.gross-.0014-t.fund; real=V.stats(t.net)['pf']; print('  實際 PF',real,'n',len(t))
rng=np.random.default_rng(20261216)
dayid=pd.factorize(t.day)[0]; nd=dayid.max()+1
cost=.0014+t.fund.values; g=t.gross.values
v=[]
for _ in range(20000):
    f=rng.choice([-1,1],nd)[dayid]
    v.append(V.stats(f*g-.0014-np.where(f>0,t.fund.values,-t.fund.values))['pf'])
v=np.array(v); print(f'  (a) 每日隨機翻轉方向 p={(1+(v>=real).sum())/(1+len(v)):.4f}  對照中位 PF={np.median(v):.3f}')
rows=[r for r in days if r['kind']=='full']; idx={r['day']:i for i,r in enumerate(rows)}
O=np.array([r['o'] for r in rows]); C=np.array([r['c'] for r in rows]); TS=np.array([r['ts'] for r in rows])
t0=t.t0.values; dI=np.array([idx[d] for d in t.day]); 
a_slot=np.array([int(np.where(TS[i]==x)[0][0]) for i,x in zip(dI,t0)])
b_slot=np.array([ (6 if w=='eod' else int(np.where(TS[i]==x)[0][0])) for i,x,w in zip(dI,t.t1.values,t.why)])
def px_exit(rr,bs,why): return np.where(why=='eod',C[rr,6],O[rr,np.minimum(bs,6)])
why=t.why.values; side=t.side.values; carry=.0014+t.fund.values
chk=side*(px_exit(dI,b_slot,why)/O[dI,a_slot]-1)-carry; print('  (b) 以矩陣重算實際 PF',V.stats(chk)['pf'])
v=[]
nrow=len(rows)
for _ in range(20000):
    perm=rng.permutation(nrow); newd=perm[dI]
    x=side*(px_exit(newd,b_slot,why)/O[newd,a_slot]-1)-carry; v.append(V.stats(x)['pf'])
v=np.array(v); print(f'  (b) 隨機調換日期（整天一起）p={(1+(v>=real).sum())/(1+len(v)):.4f} 對照中位 PF={np.median(v):.3f}')
v=[]
for k in range(5,nrow-5):
    newd=(dI+k)%nrow; x=side*(px_exit(newd,b_slot,why)/O[newd,a_slot]-1)-carry; v.append(V.stats(x)['pf'])
v=np.array(v); print(f'  (c) 自寫旋轉（出場用真實出場價位） p={(1+(v>=real).sum())/(1+len(v)):.4f} 中位 {np.median(v):.3f}  報告 p={RS["I3"]["null_p"]:.4f} 中位 {RS["I3"]["null_median_pf"]:.3f}')
print('  備註：0.05/8 =',0.05/8)
fm=(t.seg=='最終').values; realf=V.stats(t.net[fm])['pf']
v=[]
for _ in range(20000):
    f=rng.choice([-1,1],nd)[dayid][fm]; v.append(V.stats(f*g[fm]-.0014-np.where(f>0,t.fund.values[fm],-t.fund.values[fm]))['pf'])
v=np.array(v); print(f'  (e) 最終段每日隨機翻轉 PF={realf:.4f} p={(1+(v>=realf).sum())/(1+len(v)):.4f}')
