import os,sys; H=os.path.join(os.environ["CLAUDE_JOB_DIR"],"tmp","g10"); sys.path.insert(0,H)
from combo import *
D=pd.DatetimeIndex(days); a0=np.searchsorted(days,np.datetime64("1995-06-01")); mth=D.year*12+D.month
last=np.r_[mth[1:]!=mth[:-1],False]; k=np.zeros(N,int)
c=0
for t in range(N): c=1 if t==0 or mth[t]!=mth[t-1] else c+1; k[t]=c
e=np.zeros(N,int); c=0
for t in range(N-1,-1,-1): c=1 if t==N-1 or mth[t]!=mth[t+1] else c+1; e[t]=-c
fri=D.dayofweek==4; third=fri&(D.day>=15)&(D.day<=21); first=fri&(D.day<=7)
nxt=lambda m: np.r_[m[1:],False]
hold={}
hold["月底月初:倒數第1日收盤→第3日"]=(e==-1)|((k>=1)&(k<=2))
hold["月底月初:倒數第4日→第3日"]=(e>=-4)|(k<=2)
hold["非農日(首個週五)持有一天"]=nxt(first)
hold["結算週(第三個週五前一週五→該週四)"]=np.array([any(third[t+1:t+6]) for t in range(N)])
hold["結算後一週"]=np.array([any(third[max(0,t-4):t+1]) for t in range(N)])
hold["假日前一天"]=np.r_[(np.diff(days).astype(int)[1:]>1)&(D.dayofweek[1:-1]!=4),False,False]
for d,l in enumerate("一二三四五"): hold[f"持有到週{l}收盤的那一天"]=nxt(D.dayofweek==d)
X0=net_sim(S_["R"])[0]; X1=net_sim(S_["P1"])[0]
for nm,m in hold.items():
    w=m.astype(float)*K_; o,h=net_sim(w); a,b=rate(o,h,a0,off),rate(o,h,off,N); print(f"{nm:28s} 舊 S{a['sharpe']:+.2f} PF{a['pf']:.2f} | 新 S{b['sharpe']:+.2f} PF{b['pf']:.2f} n{b['n']} | 與R相關 {np.corrcoef(o[a0:],X0[a0:])[0,1]:+.2f} P1 {np.corrcoef(o[a0:],X1[a0:])[0,1]:+.2f}")
s=np.r_[np.log(OLD.c),np.log(NEW.c)]; q=G.rd("^NDX").close; nd=np.r_[np.log(q.reindex(OLD.index).ffill()),np.log(q.reindex(NEW.index).ffill())]; rel=pd.Series(s-nd)
up=np.r_[(OLD.c>OLD.sma200),(NEW.c>NEW.sma200)]
for n in (3,5,10):
    z=(rel.diff(n)/(rel.diff().rolling(60).std()*n**.5)).to_numpy()
    for th in (1.25,):
        for lab,sgn,cond in (("落後那斯達克→多(200上)",1,(z<-th)&up),("領先那斯達克→空(200下)",-1,(z>th)&~up),("落後→多(不看趨勢)",1,z<-th),("領先→空(不看趨勢)",-1,z>th)):
            w=np.zeros(N); hd=0
            for t in range(N):
                if cond[t]: hd=5
                w[t]=sgn*K_[t] if hd>0 else 0; hd-=1
            o,h=net_sim(w); a,b=rate(o,h,a0,off),rate(o,h,off,N); print(f"相對強弱{n}日 {lab:22s} 舊 S{a['sharpe']:+.2f} PF{a['pf']:.2f} | 新 S{b['sharpe']:+.2f} PF{b['pf']:.2f} n{b['n']} | 與R相關 {np.corrcoef(o[a0:],X0[a0:])[0,1]:+.2f}")
