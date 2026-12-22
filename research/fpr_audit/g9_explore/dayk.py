import sys,os; sys.path.insert(0,os.path.join(os.environ["CLAUDE_JOB_DIR"],"tmp"))
from wfsym import *
def tl(o,t,x,mh=10,extra=None):
    out=[]
    for k,f in enumerate(FR):
        px=f.px.to_numpy(float)
        for sd in(1,-1):
            q=0 if sd>0 else 1; e=b(OS[o][q](f)&TR[t][q](f)); n=len(f); nx=nxt(b(EX[x][q](f)),True) if EX[x][q] else np.full(n,n); en=nxt(e,False); i=0
            while i<n-1:
                i=en[i]
                if i>=n-1: break
                j=min(nx[i],i+mh,n-1); out.append((k,sd,i,j,px,f.index[i],f)); i=j
    return out
for o,x in (("rsi5","sma5"),("rsi5","rsi50"),("z3","sma5")):
    T=tl(o,"200",x); print(f"\n{o}/200/{x}: marginal daily return on day k of the trade (signed), given still open")
    for lab,sel in (("all",lambda r:True),("long",lambda r:r[1]>0),("short",lambda r:r[1]<0)):
        s=[]
        for k in range(1,11):
            v=np.array([sd*(px[i+k]/px[i+k-1]-1) for (e,sd,i,j,px,_,_) in filter(sel,T) if i+k<=j]); s.append(f"{k}:{v.mean():+.1%}(n{len(v)},t{v.mean()/v.std()*len(v)**.5:+.1f})" if len(v)>4 else f"{k}:-")
        print("  ",lab," ".join(s))
    for mh in (2,3,4,5,6,8,10,15):
        r=[(e,sd,sd*(px[min(j,len(px)-1)]/px[i]-1)-(G.FUND_DAY*(f.index[j]-f.index[i]).days if sd>0 else 0)-.0014) for (e,sd,i,j,px,_,f) in tl(o,"200",x,mh)]
        r=np.array(r); a,c=r[r[:,0]==0],r[r[:,0]==1]; print(f"   maxhold {mh:2d}: old {pf(a[:,2]):.2f}({len(a)}) new {pf(c[:,2]):.2f}({len(c)}) all {pf(r[:,2]):.2f} worst {r[:,2].min():+.0%} t{r[:,2].mean()/r[:,2].std()*len(r)**.5:+.1f}")
