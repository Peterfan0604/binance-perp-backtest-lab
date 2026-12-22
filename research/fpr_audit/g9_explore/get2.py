import sys,time,pandas as pd
from getv import kl
t0=time.time()
for s in sys.argv[1:]:
    d=kl("klines",s); print(s,None if d is None else (len(d),str(pd.Timestamp(d.open_time.iloc[0],unit="ms"))),round(time.time()-t0),flush=True)
