import numpy as np
from scipy.stats import norm
from scipy.optimize import brentq
def pf(m): 
    up = norm.pdf(m)+m*norm.cdf(m); dn = up-m
    return up/dn
print("PF vs per-trade SNR (normal):", {round(x,2): round(pf(x),2) for x in (0.05,.1,.15,.2,.25,.3,.4,.5)})
m2 = brentq(lambda m: pf(m)-2, .01, 2)
print("SNR per trade needed for PF=2: %.3f"%m2)
for n in (250,100,50,25,12,6,4):
    print(f"  {n:4d} trades/yr -> annual Sharpe needed {m2*np.sqrt(n):.2f}")
print("n trades so that true PF=2 gives t>=2: %.0f ; t>=3: %.0f"%((2/m2)**2,(3/m2)**2))
rng=np.random.default_rng(0)
for true in (1.0,1.2,1.4,2.0):
    m = brentq(lambda m: pf(m)-true, -.01, 2) if true!=1 else 0
    out=[]
    for n in (10,20,40,80,160,320):
        x = rng.standard_t(4,(20000,n))/np.sqrt(2)+m
        g=np.clip(x,0,None).sum(1); l=np.clip(-x,0,None).sum(1)
        out.append(f"n{n}:{np.mean(g/l>=2):.1%}")
    print(f"true PF {true}: P(obs PF>=2) ", " ".join(out))
