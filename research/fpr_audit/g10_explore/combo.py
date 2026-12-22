import os,sys; H=os.path.join(os.environ["CLAUDE_JOB_DIR"],"tmp","g10"); sys.path.insert(0,H)
from fam import *
def cat(fn): return np.concatenate([np.nan_to_num(np.asarray(fn(f),float)) for f in fr])
A=np.load(os.path.join(H,"fam_SOX.npy")); I_=M.FAMILY.index
S_={}
S_["PB144"]=(A*K_[:,None]).mean(1); S_["R"]=A[:,I_(M.R)]*K_
S_["TREND"]=cat(lambda f:np.minimum(1,.02/f.sd)*(f.c>f.sma200))
p1=np.zeros(N)
for q,f in enumerate(fr):
    e,x=G.p1(f)
    for i,j in zip(*M.fast(f,e,x,10,1)): p1[i+q*off:j+q*off]=1
S_["P1"]=p1*K_
S_["LONG"]=K_*1.0
if __name__=="__main__":
    a0=np.searchsorted(days,np.datetime64("1995-06-01")); X={}
    for k,w in S_.items(): X[k]=ev(k,w)[0]
    d=pd.DataFrame(X); print("相關 舊:\n",d.iloc[a0:off].corr().round(2).to_string(),"\n相關 新:\n",d.iloc[off:].corr().round(2).to_string())
    vol={k:np.std(np.r_[X[k][a0:]]) for k in X}; u={k:S_[k]/vol[k]*.006 for k in S_}
    for c in (("PB144","TREND"),("PB144","P1"),("PB144","TREND","P1"),("R","TREND"),("R","P1"),("R","TREND","P1"),("R","PB144","TREND","P1")):
        ev("+".join(c),sum(u[k] for k in c)/len(c))
    ev("R×2+TREND+P1",(2*u["R"]+u["TREND"]+u["P1"])/4)
