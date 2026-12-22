import sys,os,time; sys.path.insert(0,os.getcwd())
import numpy as np, pandas as pd, soxl_lab4 as M, soxl_lab5 as Z
def averages2(f):
    b=lambda s: s.fillna(False).to_numpy(bool); n=len(f); no=np.zeros(n,bool)
    O={k:(b(v[0](f)),b(v[1](f))) for k,v in M.OSC.items()}; T={k:(b(v[0](f)),b(v[1](f))) for k,v in M.TREND.items()}; X={k:((b(v[0](f)),b(v[1](f))) if v[0] else (no,no))+(v[2],) for k,v in M.EXIT.items()}; V={v:b(f.vix>v) for v in Z.VIX_TH}
    L=[(O[o][i]&T[t][i],X[x][i],X[x][2]) for i in (0,1) for o,t,x in M.FAMILY]+[(O[o][0]&V[v],X[x][0],X[x][2]) for v,o,x in Z.PANIC]
    E=np.array([q[0] for q in L]).T; Q=np.array([q[1] for q in L]).T; mh=np.array([q[2] for q in L]); m=len(M.FAMILY); pos=np.zeros(len(L),bool); age=np.zeros(len(L),int); a=np.zeros(n); c=np.zeros(n)
    for t in range(n):
        age+=1; pos&=~(Q[t]|(age>=mh)); new=E[t]&~pos; pos|=new; age[new]=0; a[t]=np.count_nonzero(pos[:m])-np.count_nonzero(pos[m:2*m]); c[t]=np.count_nonzero(pos[2*m:])
    return a/m,c/len(Z.PANIC)
for f in Z.frames():
    t0=time.time(); r=Z.averages(f); t1=time.time(); q=averages2(f); t2=time.time(); print(len(f),"舊 %.2f 秒 新 %.2f 秒"%(t1-t0,t2-t1),"最大差",np.abs(r[0]-q[0]).max(),np.abs(r[1]-q[1]).max())
