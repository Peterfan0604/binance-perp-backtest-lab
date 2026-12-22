import sys,os; sys.path.insert(0,os.getcwd())
import numpy as np, pandas as pd, soxl_lab3 as G, soxl_lab4 as M, soxl_lab as L
fr=M.frames(); f=fr[0]; idx=f.index; rate=G.rd("^IRX").close.reindex(idx,method="ffill").fillna(0)/100
chips=["INTC","AMD","TXN","AMAT","ADI","KLAC","MU","LRCX","TER","MCHP"]; R=pd.DataFrame({c:G.rd(c).close.reindex(idx).pct_change() for c in chips}); ew=(1+R.clip(-.5,1).mean(axis=1).fillna(0)).cumprod()
src={"^SOX(原)":f.c,"等權 10 檔個股":ew,"SMH":G.rd("SMH").close.reindex(idx),"SOXX":G.rd("SOXX").close.reindex(idx)}
r=f.c.pct_change(); print("^SOX 日報酬與等權個股相關 by 年:",{int(y):round(float(g.corr(R.mean(axis=1).reindex(g.index))),2) for y,g in r.groupby(r.index.year)})
d=(r-R.mean(axis=1)); big=d.abs().sort_values(ascending=False).head(8); print("最大差異日:",[(str(i.date()),f"SOX {r[i]:+.1%}",f"個股 {R.mean(axis=1)[i]:+.1%}") for i in big.index])
for nm,key in (("C",M.C),("R",M.R)):
    b=M.book([f],key); print(f"\n{nm}: 訊號 = ^SOX,損益改用獨立價格(三倍合成)")
    for s,c in src.items():
        ok=c.notna(); px=G.synth3(c.ffill(),rate); a,z=px.reindex(b.day).to_numpy(),px.reindex(b.out).to_numpy(); have=(ok.reindex(b.day).to_numpy()&ok.reindex(b.out).to_numpy()&(b.day.to_numpy()>=c.first_valid_index().to_numpy() if hasattr(c.first_valid_index(),'to_numpy') else ok.reindex(b.day).to_numpy()))
        v=(b.side*(z/a-1)-b.fund-L.COST["base"]).to_numpy()[have]; same=b.net.to_numpy()[have]; print(f"   {s:12s} n={len(v)} PF={L.pf(v):.2f}  (同一批交易用 ^SOX 價: {L.pf(same):.2f})")
def alt(c):
    g=M.more(G.feats(c,c,c,c,c*np.nan)); return G.with_px(g,G.synth3(c.ffill(),rate.reindex(c.index).ffill()))
print("\n訊號與損益都用獨立序列(1994–2010)")
for s in ("等權 10 檔個股","SMH","SOXX"):
    c=src[s].dropna(); g=alt(c)
    for nm,key in (("C",M.C),("R",M.R)): b=M.book([g],key); print(f"   {s:12s} {nm}: n={len(b)} PF={L.pf(b.net):.2f} 多 {L.pf(b.net[b.side>0]):.2f} 空 {L.pf(b.net[b.side<0]):.2f}")
f2=fr[1]; i2=f2.index; R2=pd.DataFrame({c:G.rd(c).close.reindex(i2).pct_change() for c in chips+["NVDA","AVGO"] if os.path.exists(os.path.join(G.DIR,f"yf_{c}_1d.csv"))}); sx=G.rd("^SOX").close.reindex(i2)
for nm,key in (("C",M.C),("R",M.R)):
    b=M.book([f2],key); 
    for s,c in (("SOXL(原)",None),("^SOX 合成",sx),("SOXX 合成",f2.c),("等權個股合成",(1+R2.mean(axis=1).fillna(0)).cumprod())):
        if c is None: v=b.net.to_numpy()
        else: px=G.synth3(c.ffill(),G.rd("^IRX").close.reindex(i2,method="ffill")/100); v=(b.side*(px.reindex(b.out).to_numpy()/px.reindex(b.day).to_numpy()-1)-b.fund-L.COST["base"]).to_numpy()
        print(f"   2010–2026 {nm} 損益用 {s:10s} PF={L.pf(v):.2f}")
