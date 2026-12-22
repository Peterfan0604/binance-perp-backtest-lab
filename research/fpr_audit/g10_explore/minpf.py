import sys,os; sys.path.insert(0,os.getcwd())
import numpy as np, soxl_lab as L, soxl_lab4 as M, soxl_lab5 as Z
fr=Z.frames(); fr[0]=fr[0][fr[0].index>="1995-06-01"]; mk=[Z.market(f) for f in fr]; FA,PA=M.FAMILY,Z.PANIC[:]
def go(nm,fa=FA,pa=PA,late=0,cost=Z.C1):
    M.FAMILY,Z.PANIC[:]=fa,pa; o=[]
    for f,(r,d) in zip(fr,mk):
        w=Z.core(f)[0]; w=np.r_[np.zeros(late),w[:len(w)-late]] if late else w; x,_=Z.account(w,r,d,cost=cost); q=Z.rate(x); o.append((q["sharpe"],q["mar"],L.pf(Z.realised(w,r,d,cost=cost))))
    M.FAMILY,Z.PANIC[:]=FA,PA; print(f"{nm:22s} "+" | ".join("S%+.2f MAR%+.2f 對帳單PF %.2f"%q for q in o),flush=True); return min(q[2] for q in o)
v=[go("規格"),go("晚一天執行",late=1)]
v+=[go(f"只留出場 {x}",[k for k in FA if k[2]==x],[k for k in PA if k[2]==x]) for x in M.EXIT]
for g in (("rsi5","rsi10"),("ibs10","ibs20"),("z3","z5"),("3d",),("hl10","hl20")): v.append(go("只留超賣 "+"/".join(g),[k for k in FA if k[0] in g],[k for k in PA if k[1] in g]))
for t in M.TREND: v.append(go(f"只留趨勢 {t}",[k for k in FA if k[1]==t]))
v+=[go("來回成本 1.0%",cost=.005)]; print("最低(不含 1.0% 成本)%.2f"%min(v[:-1]))
