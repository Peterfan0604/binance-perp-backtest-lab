import os,sys; H=os.path.join(os.environ["CLAUDE_JOB_DIR"],"tmp","g10"); sys.path.insert(0,H)
from wfe import *
def fampos(keys):
    P=np.zeros((N,len(keys)),np.int8); L_=np.zeros((N,len(keys)),bool); E=[]
    for c,k in enumerate(keys):
        e=[]
        for q,f in enumerate(fr):
            for s,en,x,mh in M.legs(f,k):
                I,J=M.fast(f,en,x,mh,s)
                for i,j in zip(I,J): P[i+q*off:j+q*off,c]=s
                e+=[i+q*off for i in I]
        E.append(np.array(sorted(e)))
    return P,E
def ev(nm,w,a=None,lev=None,show=True,band=.25,cost=C1):
    a=a if a is not None else np.searchsorted(days,np.datetime64("1995-06-01")); o,h=net_sim(w,band=band,cost=cost); d,e,g=rate(o,h,a,N),rate(o,h,a,off),rate(o,h,off,N)
    if show: print(f"{nm:34s} 全 {txt(d)} || 舊 S{e['sharpe']:+.2f} MAR{e['mar']:+.2f} PF{e['pf']:.2f}(n{e['n']}) | 新 S{g['sharpe']:+.2f} MAR{g['mar']:+.2f} PF{g['pf']:.2f}(n{g['n']}) 年化{g['ann']:+.1%} 回撤{g['mdd']:.1%}",flush=True)
    return o,h
if __name__=="__main__":
    P,E=fampos(M.FAMILY); W=P*K_[:,None]
    for nm,sel in (("全部 144 條平均",range(144)),("只用 SMA200(72 條)",[i for i,k in enumerate(M.FAMILY) if k[1]=="200"]),("文獻常見 48 條",[M.FAMILY.index(k) for k in M.PURE]),("R",[M.FAMILY.index(M.R)]),("C",[M.FAMILY.index(M.C)])):
        w=W[:,list(sel)].mean(1); ev(nm,w)
        if len(list(sel))>1:
            for s,l in ((1,"  只做多"),(-1,"  只做空")): ev(l,np.where(np.sign(w)==s,w,0))
    for o in M.OSC: ev("訊號 "+o,W[:,[i for i,k in enumerate(M.FAMILY) if k[0]==o]].mean(1))
    for x in M.EXIT: ev("出場 "+x,W[:,[i for i,k in enumerate(M.FAMILY) if k[2]==x]].mean(1))
