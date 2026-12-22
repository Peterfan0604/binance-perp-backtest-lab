from look import *
z=lambda f,n:np.log(f.c).diff().rolling(n).sum()/(f.rv20/252**.5*n**.5)
def both(nm,k=1.25,n=3,ma=200,exn=5,mh=10,lag=0,stop=None):
    S=lambda f:f.c.rolling(ma).mean() if ma!=200 else f.sma200; E=lambda f:f.c.rolling(exn).mean()
    a=ev(nm+" LONG",lambda f:(z(f,n)<-k)&(f.c>S(f)),lambda f:f.c>E(f),1,mh=mh,lag=lag)
    b=ev(nm+" SHORT",lambda f:(z(f,n)>k)&(f.c<S(f)),lambda f:f.c<E(f),-1,mh=mh,lag=lag)
    t=pd.concat([a,b]); v=t.net.to_numpy(); o=(t.d0<"2010-03-11").to_numpy(); print(f"{nm+' BOTH':46s} old {pf(v[o]):.2f}({o.sum()}) new {pf(v[~o]):.2f}({(~o).sum()}) all {pf(v):.2f} t{v.mean()/v.std()*len(v)**.5:+.1f} snr{v.mean()/v.std():+.2f}\n"); return t
if __name__=="__main__":
    for k in (.75,1.,1.25,1.5): both(f"z3 k={k}",k)
    for n in (2,4,5): both(f"z{n} k=1.25",1.25,n)
    for m in (100,150,250): both(f"z3 k=1.25 SMA{m}",ma=m)
    for x in (3,10): both(f"z3 k=1.25 exit SMA{x}",exn=x)
    both("z3 k=1.25 one day late",lag=1)
