import sys,os; sys.path.insert(0,os.getcwd())
import numpy as np, pandas as pd, soxl_lab as L, soxl_lab4 as M, soxl_lab5 as Z
fr=Z.frames(); fr[0]=fr[0][fr[0].index>="1995-06-01"]; mk=[Z.market(f) for f in fr]; FA,PA=M.FAMILY,Z.PANIC
def go(nm,fa,pa,r=1.23):
    M.FAMILY,Z.PANIC=fa,pa; o=[]; xs=[]
    for f,(q,d) in zip(fr,mk):
        a,b=Z.averages(f); w=(a+r*b)*Z.scale(f.sd); x,H=Z.account(w,q,d); v=Z.rate(x,H); o.append(f"S{v['sharpe']:+.2f} MAR{v['mar']:+.2f} 對帳單PF{L.pf(Z.realised(w,q,d)):.2f}"); xs.append(x)
    M.FAMILY,Z.PANIC=FA,PA; t=Z.rate(np.concatenate(xs)); print(f"{nm:46s} {o[0]} | {o[1]} | 合計 S{t['sharpe']:+.2f} MAR{t['mar']:+.2f}",flush=True)
six=("rsi5","rsi10","ibs10","ibs20","3d","hl10")
go("規格(144 + 216)",FA,PA)
go("A 只留文獻常見 48 條 + B 不動",M.PURE,PA)
go("A 48 條 + B 去掉 z3/z5/20日低(144 條)",M.PURE,[k for k in PA if k[1] in six])
go("A 去掉 z3/z5(112 條)+ B 去掉 z3/z5(168 條)",[k for k in FA if k[0] not in("z3","z5")],[k for k in PA if k[1] not in("z3","z5")])
go("只用 z3/z5 兩種訊號",[k for k in FA if k[0] in("z3","z5")],[k for k in PA if k[1] in("z3","z5")])
for v in ((20,),(25,),(30,),(15,20,25,30),(22,)): go(f"B 的 VIX 門檻 {v}",FA,[(t,o,x) for t in v for o in M.OSC for x in M.EXIT])
go("只有 RSI2 / IBS",[k for k in FA if k[0][:3] in("rsi","ibs")],[k for k in PA if k[1][:3] in("rsi","ibs")])
go("只有收盤型態(連三日 / 高低點)",[k for k in FA if k[0] in("3d","hl10","hl20")],[k for k in PA if k[1] in("3d","hl10","hl20")])
