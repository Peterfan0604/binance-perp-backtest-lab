import pandas as pd, numpy as np, json
import vg7_intraday as V
from vg7_i3_variants import variant, dd
days=variant(False)
prev0=float(dd.close[dd.day<days[0]['day']].iloc[-1])
R=[s for s in json.load(open('research_out/soxl_lab/results.json',encoding='utf-8'))['strategies'] if s['name']=='I1'][0]
for use_c5 in (False,True):
    tr=[]; hist=[]; prev=prev0
    for r in days:
        if r['kind']!='full': prev=r['close']; continue
        px=r['c'][5] if use_c5 else r['o'][6]; ret=px/prev-1
        if len(hist)>=14 and ret!=0 and abs(ret)>=np.mean(hist[-14:]):
            s=int(np.sign(ret)); tr.append((r['day'],r['venue'],s,r['ts'][6],r['ts'][6]+1800,r['o'][6],r['c'][6]))
        hist.append(abs(ret)); prev=r['close']
    d=pd.DataFrame(tr,columns='day venue side t0 t1 e x'.split())
    d['fund']=[V.funding(v,s,a,b) for v,s,a,b in zip(d.venue,d.side,d.t0,d.t1)]; d['gross']=d.side*(d.x/d.e-1); d['seg']=d.day.map(V.seg)
    print('訊號價=', '14:30 棒收盤' if use_c5 else '15:30 棒開盤(程式現行)')
    for sg in ('開發','驗證','最終'):
        g=d[d.seg==sg]; b=V.stats(g.gross-.0014-g.fund); s=V.stats(g.gross-.003-g.fund); t=R['segments'][sg]
        print(f"  {sg} 我 n={b['n']} PF={b['pf']:.6f}/{s['pf']:.6f} | 報告 n={t['base']['n']} PF={t['base']['pf']:.6f}/{t['stress']['pf']:.6f}")
etf=V.load_etf(); p=etf[etf.hm.isin(['14:30','15:30'])].pivot(index='day',columns='hm')
print('ETF 段 14:30 收盤 == 15:30 開盤 的天數比例:',float((np.abs(p[('close','14:30')]/p[('open','15:30')]-1)<1e-9).mean()))
