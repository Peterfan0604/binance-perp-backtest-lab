import os,sys,io,contextlib; H=os.path.join(os.environ["CLAUDE_JOB_DIR"],"tmp","g10"); sys.path.insert(0,H)
from ens2 import *
k=pd.read_pickle(os.path.join(G.DIR,"perp_SOXLUSDT_1m.pkl")); y=G.rd("SOXL").close; X=G.rd("SOXX"); ft,fr_=np.loadtxt(os.path.join(G.DIR,"funding_SOXLUSDT.csv"),delimiter=",",skiprows=1,unpack=True); cs=np.r_[0,np.cumsum(fr_)]
d=G.perp_days(k,{pd.Timestamp("2026-11-27")}); d=d[d.index.isin(y.index)]; est=M.est_soxx(X.close.shift(1).reindex(d.index),y.shift(1).reindex(d.index),d.p)
OV=list(M.OSC); vol=dict(A=.0,B=.0)
def positions(x,v):
    f=M.more(G.feats(x.open,x.high,x.low,x.close,v)); f["vix"]=v; n=len(f); a=[];b=[]
    for key in M.FAMILY:
        s0=0
        for s,e,l,mh in M.legs(f,key):
            I,J=M.fast(f,e,l,mh,s)
            if len(I) and J[-1]==n-1 and not (l is not None and bool(l.iloc[-1])) and J[-1]-I[-1]<mh: s0=s
            if bool(e.iloc[-1]): s0=s
        a.append(s0)
    for th in (20,25,30):
        for o in OV:
            for ex,(l0,_,mh) in M.EXIT.items():
                e=M.OSC[o][0](f)&(f.vix>th); l=l0(f) if l0 else None; I,J=M.fast(f,e,l,mh,1); s0=0
                if len(I) and J[-1]==n-1 and not (l is not None and bool(l.iloc[-1])) and J[-1]-I[-1]<mh: s0=1
                if bool(e.iloc[-1]): s0=1
                b.append(s0)
    return np.mean(a),np.mean(b),float(f.rv20.iloc[-1])*3/252**.5
if __name__=="__main__":
    v=VIX.reindex(X.index).ffill(); out=[]
    for t in d.index:
        x=X[X.index<=t].iloc[-420:].copy(); c=est[t]; x.loc[t,"close"]=c; x.loc[t,"high"]=max(x.loc[t,"high"],c); x.loc[t,"low"]=min(x.loc[t,"low"],c); out.append((t,)+positions(x,v.reindex(x.index)))
    q=pd.DataFrame(out,columns=["day","A","B","sd"]).set_index("day"); q["px"]=d.before; q["t"]=d.t; q.to_pickle(os.path.join(H,"perp_pos.pkl")); print(q[(q.A!=0)|(q.B!=0)].round(3).to_string())
