import numpy as np
rng=np.random.default_rng(1)
def mdd(x): 
    e=np.cumsum(x,1); return (np.maximum.accumulate(np.maximum(e,0),1)-e).max(1)
print("MAR (arithmetic annual return / max drawdown) that a strategy of given true Sharpe shows, by sample length; median [10%,90%]")
for yrs in (1,5,16,33):
    n=252*yrs; row=[]
    for S in (.5,.75,1.,1.25,1.5,2.,2.5):
        x=rng.normal(S/252**.5,1,(600,n))/252**.5; a=x.sum(1)/yrs; m=a/mdd(x); row.append(f"S{S}: {np.median(m):.2f} [{np.quantile(m,.1):.2f},{np.quantile(m,.9):.2f}]")
    print(f"{yrs:2d}y "," | ".join(row))
print("\nk independent sleeves, each Sharpe 0.8, equal risk, 16 years: median MAR")
for k in (1,2,3,4,6): 
    n=252*16; x=sum(rng.normal(.8/252**.5,1,(600,n)) for _ in range(k))/k/252**.5; print(k,"Sharpe",round(.8*k**.5,2),"MAR",round(float(np.median(x.sum(1)/16/mdd(x))),2))
print("\nleverage effect with compounding (true Sharpe 1.2, 16y): vol target -> CAGR, MDD, MAR (median)")
for v in (.05,.1,.2,.3,.5,.8):
    x=rng.normal(1.2*v/252,v/252**.5,(600,252*16)); e=np.cumsum(np.log1p(np.clip(x,-.95,None)),1); pk=np.maximum.accumulate(np.maximum(e,0),1); dd=1-np.exp((e-pk).min(1)); cg=np.exp(e[:,-1]/16)-1; print(f"  vol {v:.0%}: CAGR {np.median(cg):+.0%} MDD {np.median(dd):.0%} MAR {np.median(cg/dd):.2f}")
