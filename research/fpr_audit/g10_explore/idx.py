import os,sys; H=os.path.join(os.environ["CLAUDE_JOB_DIR"],"tmp","g10"); sys.path.insert(0,H)
from fam import *
def idxframes(t):
    x=G.cut(G.rd(t),"1900",G.SEEN[1]); f=M.more(G.feats(x.open,x.high,x.low,x.close,x.close*np.nan)); return [f.reindex(g.index).assign(px=g.px) for g in (OLD,NEW)]
def fpos(frs,keys):
    P=np.zeros((N,len(keys)),np.int8)
    for c,k in enumerate(keys):
        for q,f in enumerate(frs):
            for s,en,x,mh in M.legs(f,k):
                for i,j in zip(*M.fast(f,en,x,mh,s)): P[i+q*off:j+q*off,c]=s
    return P
if __name__=="__main__":
    W={}; W["SOX"]=(fampos(M.FAMILY)[0]*K_[:,None]).mean(1)
    for t in ("^NDX","^GSPC"):
        p=fpos(idxframes(t),M.FAMILY); W[t]=(p*K_[:,None]).mean(1); np.save(os.path.join(H,f"fam_{t[1:]}.npy"),p)
    np.save(os.path.join(H,"fam_SOX.npy"),fampos(M.FAMILY)[0])
    X={}
    for k,w in W.items(): X[k]=ev(f"{k} 訊號,144 條平均",w)[0]; ev("   只做多",np.where(w>0,w,0)); ev("   只做空",np.where(w<0,w,0))
    print(pd.DataFrame(X).iloc[400:].corr().round(2).to_string())
    ev("三個指數平均",(W["SOX"]+W["^NDX"]+W["^GSPC"])/3); ev("SOX + NDX",(W["SOX"]+W["^NDX"])/2)
    i=M.FAMILY.index(M.R); R_={t:np.load(os.path.join(H,f"fam_{t}.npy"))[:,i]*K_ for t in ("SOX","NDX","GSPC")}
    for t,w in R_.items(): ev(f"R 規則 {t} 訊號",w)
    ev("R 規則 三指數平均",sum(R_.values())/3)
