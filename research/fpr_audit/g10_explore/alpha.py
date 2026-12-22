import os,sys; H=os.path.join(os.environ["CLAUDE_JOB_DIR"],"tmp","g10"); sys.path.insert(0,H)
from combo import *
names,ent,POS=load(); a0=np.searchsorted(days,np.datetime64("1995-06-01"))
def daily(w):
    x=np.zeros(N); x[1:]=w[:-1]*ret[1:]-np.where(w[:-1]>0,w[:-1]*fund[1:],0); return x-C1*np.abs(np.diff(w,prepend=0))
Rx,Px=daily(S_["R"]),daily(S_["P1"]); seg=[slice(a0,off),slice(off,N)]; res=[]
B=[np.column_stack([np.ones(s.stop-s.start),Rx[s],Px[s]]) for s in seg]; Q=[np.linalg.pinv(b) for b in B]
for a in range(0,POS.shape[1],500):
    p=POS[:,a:a+500].astype(np.float32); w=p*K_[:,None].astype(np.float32); x=np.zeros_like(w); x[1:]=w[:-1]*ret[1:,None].astype(np.float32)-np.where(w[:-1]>0,w[:-1]*fund[1:,None].astype(np.float32),0); x-=C1*np.abs(np.diff(p,axis=0,prepend=0))*K_[:,None].astype(np.float32)
    o=[]
    for s,b,q in zip(seg,B,Q):
        y=x[s]; c=q@y; e=y-b@c; sd=e.std(0); sh=y.mean(0)/np.maximum(y.std(0),1e-9)*252**.5; o+= [sh,np.where(sd>1e-6,c[0]/np.maximum(sd,1e-9)*252**.5,0),(np.abs(p[s])>0).mean(0)]
    res.append(np.array(o).T)
d=pd.DataFrame(np.concatenate(res),columns="S_old A_old T_old S_new A_new T_new".split()); d[["sig","reg","side","exit"]]=names; d["n"]=[len(e) for e in ent]
d["m"]=d[["A_old","A_new"]].min(axis=1); d.to_pickle(os.path.join(H,"alpha.pkl"))
print("扣掉 R、P1 後的年化剩餘比值(appraisal ratio):兩段都 >0.3 的條數",(d.m>.3).sum(),">0.4",(d.m>.4).sum(),">0.5",(d.m>.5).sum(),"共",len(d))
print(d.sort_values("m",ascending=False).head(40).round(2).to_string(index=False))
print("\n放空類:"); print(d[d.side<0].sort_values("m",ascending=False).head(12).round(2).to_string(index=False))
