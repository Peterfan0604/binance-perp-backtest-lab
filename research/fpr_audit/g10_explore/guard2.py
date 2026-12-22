import sys,os,io,contextlib; sys.path.insert(0,os.path.join(os.environ["CLAUDE_JOB_DIR"],"tmp","g10")); sys.path.insert(0,os.getcwd())
with contextlib.redirect_stdout(io.StringIO()): from guard import *
def acct2(f,w,lim,slip=.01,band=.25,cost=Z.C1,cap=9.):
    r,d=Z.market(f); p=f.px.shift(1).to_numpy(); lo,hi=f.lo.to_numpy()/p-1,f.hi.to_numpy()/p-1; w=np.clip(w,-cap,cap); hh=0.; x=np.zeros(len(w)); H=np.zeros(len(w)); ev=[]
    for t in range(len(w)):
        g=hh*r[t]-max(hh,0)*Z.FUND*d[t]; s=lim/abs(hh) if hh else 9e9
        if t and hh and ((hh>0 and lo[t]<=-s) or (hh<0 and hi[t]>=s)): g=-lim-abs(hh)*(slip+cost)-max(hh,0)*Z.FUND*d[t]; hh=0.; ev.append(f.index[t])
        else: hh*=1+r[t]
        if Z.moves(hh,w[t],band): g-=abs(w[t]-hh)*cost; hh=w[t]
        x[t]=g; H[t]=hh
    return x,H,ev
def line2(nm,k=1.,**a):
    o=[];xs=[];E=[]
    for f,w in zip(fr,W): x,H,e=acct2(f,w*k,**a); xs.append(x); E+=e; q=Z.rate(x); o.append(f"S{q['sharpe']:+.2f} MAR{q['mar']:+.2f} 回撤{q['mdd']:.0%} 最差日{x.min():+.1%}")
    t=Z.rate(np.concatenate(xs)); z=[]
    for kk,f in CR.items(): x,H,e=acct2(f,CW[kk]*k,**a); s=pd.Series(x,index=f.index); z.append(f"{kk} {s['1987-10-19']:+.1%}/{s['1987-10-12':'1987-10-23'].sum():+.1%}")
    print(f"{nm:30s} {o[0]} | {o[1]} | 合計 S{t['sharpe']:+.2f} MAR{t['mar']:+.2f} 停損{len(E)}次 || 1987 當日/兩週:"+";".join(z)); return E
line2("無保護",lim=9)
for m in (.12,.10,.08,.06,.05,.04): e=line2(f"單日權益虧損上限 {m:.0%}",lim=m)
print("  上限 8% 觸發日:",[str(q.date()) for q in line2("  (上限 8%)",lim=.08)][:40])
line2("上限 8%,滑價 5%",lim=.08,slip=.05); line2("上限 8%,滑價 10%",lim=.08,slip=.10)
line2("2 倍風險,上限 16%",k=2,lim=.16); line2("2 倍風險,上限 10%",k=2,lim=.10)
