from eng import *
f=NEW.copy(); f["on"]=f.px_op/f.px.shift(1)-1; f["id"]=f.px/f.px_op-1; f["dn"]=f.sd.shift(1)
def sp(x,lab):
    x=x.dropna(); return f"{lab} {x.mean():+.2%} (比值 {x.mean()/x.std():+.3f}, t{x.mean()/x.std()*len(x)**.5:+.1f})"
print("全部日子:",sp(f.on,"隔夜"),sp(f.id,"盤中"),"n",len(f))
for nm in ("R","C","P1"):
    T=trades_of(f,nm)
    for s,l in ((1,"多"),(-1,"空")):
        k=[(i,j) for i,j,q in T if q==s]
        if not k: continue
        d=np.concatenate([np.arange(i+1,j+1) for i,j in k]); first=np.array([i+1 for i,j in k]); on,idd=s*f.on.iloc[d],s*f.id.iloc[d]
        print(f"{nm} {l} 持倉日 {len(d)}:",sp(on,"隔夜"),sp(idd,"盤中"),"| 第一天:",sp(s*f.on.iloc[first],"隔夜"),sp(s*f.id.iloc[first],"盤中"))
print("\n狀態 × 時段(狀態用前一收盤;報酬為做多 SOXL 方向)"); st=f[["c","sma200","z3","rsi2","ibs","vix","rv20"]].shift(1); up=st.c>st.sma200
bins=[-9,-1.25,-.5,.5,1.25,9]; lab=["急跌<-1.25","-1.25~-.5","中間",".5~1.25","急漲>1.25"]; z=pd.cut(st.z3,bins,labels=lab)
for u,l in ((True,"SMA200 上"),(False,"SMA200 下")):
    for b in lab:
        m=(up==u)&(z==b)&st.sma200.notna(); print(f"  {l} {b:12s} n={m.sum():4d}",sp(f.on[m],"隔夜"),"|",sp(f.id[m],"盤中"))
print("\n依當日盤中之前的隔夜跳空方向:盤中報酬"); 
for u in (True,False):
    for g,m in (("跳空跌<-1σ",f.on<-f.dn*.5),("小",f.on.abs()<=f.dn*.5),("跳空漲>1σ",f.on>f.dn*.5)): q=m&(up==u); print("  ","上" if u else "下",g,int(q.sum()),sp(f.id[q],"盤中"))
