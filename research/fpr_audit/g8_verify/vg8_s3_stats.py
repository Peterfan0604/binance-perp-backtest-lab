from vg8_common import *
from scipy import stats
rng=np.random.default_rng(20261216)
d=daily('SOXL'); T=b1_daily(d); T=T[(T.day>='2010-04-01')&(T.day<='2023-12-31')].reset_index(drop=True)
net=(T.gross-T.fund-BASE).values; gr=T.gross.values; n=len(T)
B=20000
def boot(x,b=1):
    ms=[];ps=[]
    for _ in range(B//2000):
        if b==1: ix=rng.integers(0,n,(2000,n))
        else:
            st=rng.integers(0,n,(2000,n//b+1)); ix=((st[:,:,None]+np.arange(b))%n).reshape(2000,-1)[:,:n]
        z=x[ix]; ms.append(z.mean(1)); g=np.where(z>0,z,0).sum(1); l=-np.where(z<0,z,0).sum(1); ps.append(g/l)
    return np.concatenate(ms),np.concatenate(ps)
for lab,x in(('淨(基準)',net),('淨(壓力)',net-0.0016),('毛',gr)):
    for b in(1,10):
        m,p=boot(x,b); se=x.std(ddof=1)/np.sqrt(n)
        print(f'{lab} 區塊{b}: 均值 {x.mean():.6f} PF {pf(x):.4f} 拔靴 p(mean<=0)={(m<=0).mean():.4f} PF95=[{np.quantile(p,.025):.3f},{np.quantile(p,.975):.3f}]  t={x.mean()/se:.2f} p_t={1-stats.norm.cdf(x.mean()/se):.4f}')
for lab,x in(('淨',net),('毛',gr)):
    m,_=boot(x-x.mean()); print('置中拔靴 p',lab,(m>=x.mean()).mean())
S=rng.choice([-1,1],(20000,n)); z=(S*gr).mean(1); print('隨機翻號(每日毛報酬) p=',(z>=gr.mean()).mean())
print('註：翻號把停損日也翻成獲利,不是乾淨的無優勢模型；以下用模擬路徑')
o,h,l,c=[d[k].values for k in('open','high','low','close')]; r=np.abs(c/o-1)
idx=[i for i in range(14,len(d)) if '2010-04-01'<=d.day[i]<='2023-12-31']; idx=np.array(idx); m=len(idx)
sg=np.array([r[i-14:i].mean() for i in idx]); pc=c[idx-1]; oo=o[idx]; U=np.maximum(oo,pc)*(1+sg)/oo; L=np.minimum(oo,pc)*(1-sg)/oo
pk=np.log(h/l)**2/(4*np.log(2)); va=np.sqrt(pk[idx]); vb=np.sqrt([pk[i-14:i].mean() for i in idx])
def sim(v,steps,reps,worse=True,fill='level'):
    out=[]
    for _ in range(reps):
        e=rng.standard_normal((m,steps),dtype=np.float32)*(v/np.sqrt(steps))[:,None].astype(np.float32)-((v**2)/(2*steps))[:,None].astype(np.float32)
        p=np.exp(np.cumsum(e,1)); H=np.maximum(p.max(1),1); Lo=np.minimum(p.min(1),1); C=p[:,-1]
        hu,hl=H>=U,Lo<=L
        if fill=='level': eu,el=U,L
        else:
            iu=np.argmax(p>=U[:,None],1); il=np.argmax(p<=L[:,None],1); eu=np.where(hu,p[np.arange(m),iu],U); el=np.where(hl,p[np.arange(m),il],L)
        g=np.where(hu&hl,np.minimum(L/U-1,1-U/L) if worse else 0,np.where(hu,C/eu-1,np.where(hl,1-C/el,np.nan)))
        both=(hu&hl).sum(); g=g[~np.isnan(g)]; nn=g-0.0014-0.000065
        out.append((len(g),g.mean(),pf(g),pf(nn),both,g.sum()))
    return np.array(out)
print('真實：筆數',n,'毛均',gr.mean(),'毛PF',pf(gr),'淨PF',pf(net),'兩邊日',T.both.sum())
for lab,v in(('當日區間波動',va),('前14日波動',vb)):
    for steps,fill,reps in((390,'level',400),(390,'actual',400),(2340,'level',60)):
        S_=sim(v,steps,reps,fill=fill); q=S_
        print(f'{lab} steps={steps} 成交={fill}: 筆數{q[:,0].mean():.0f} 兩邊日{q[:,4].mean():.0f} 毛均 {q[:,1].mean():.6f}±{q[:,1].std():.6f} 毛PF {q[:,2].mean():.3f}±{q[:,2].std():.3f} 淨PF {q[:,3].mean():.3f}; P(模擬毛均>=真實)={(q[:,1]>=gr.mean()).mean():.4f} P(毛PF>=真實)={(q[:,2]>=pf(gr)).mean():.4f}')
