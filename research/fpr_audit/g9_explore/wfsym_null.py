import sys,os; sys.path.insert(0,os.path.join(os.environ["CLAUDE_JOB_DIR"],"tmp"))
import io,contextlib
from wfsym import *
rng=np.random.default_rng(int(sys.argv[1]))
for _ in range(int(sys.argv[2])):
    sh=[int(rng.integers(60,len(f)-60)) for f in FR]; C=fam(sh); r=[]
    for met,K in (("t",1),("t",5),("minpf",1),("minpf",5),("t",144)):
        o,_=wf(C,2003,K,met); v=o[:,1]; dd=pd.Series(v).groupby(o[:,0]).mean().to_numpy(); r+=[pf(v),dd.mean()/dd.std()*len(dd)**.5]
    print("N"," ".join(f"{x:.2f}" for x in r),flush=True)
