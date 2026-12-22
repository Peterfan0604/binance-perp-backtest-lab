from eng import *
def expo(f,w,band=.2,cost=C1,fund=True):
    r=f.px.pct_change().fillna(0).to_numpy(); w=np.nan_to_num(w.to_numpy(float)); cal=np.r_[0,np.diff(f.index.to_numpy()).astype("timedelta64[D]").astype(int)]; h=0.; out=np.zeros(len(r)); tn=0
    for t in range(len(r)):
        g=h*r[t]-(F*cal[t]*h if h>0 and fund else 0); out[t]=g; h=h*(1+r[t])/(1+g) if h else 0.
        if (w[t]==0)!=(h==0) or abs(w[t]-h)>band*max(abs(w[t]),1e-9): c=abs(w[t]-h)*cost; out[t]-=c; tn+=abs(w[t]-h); h=w[t]
    return pd.Series(out,index=f.index),tn/(len(r)/252)
def dual(nm,fn):
    s=[]
    for f in fr:
        x,tn=expo(f,fn(f)); s.append((stat(x),tn))
    a,b=s; print(f"{nm:40s} 舊 Sharpe {a[0]['sharpe']:+.2f} 年化 {a[0]['ann']:+.0%} 回撤 {a[0]['mdd']:.0%} MAR {a[0]['mar']:+.2f} | 新 Sharpe {b[0]['sharpe']:+.2f} 年化 {b[0]['ann']:+.0%} 回撤 {b[0]['mdd']:.0%} MAR {b[0]['mar']:+.2f} 週轉 {b[1]:.0f}x/年"); 
if __name__=="__main__":
    T=.02; v=lambda f:np.minimum(1,T/f.sd)
    dual("長抱 1 倍",lambda f:f.c*0+1)
    dual("長抱 波動目標 2%/日",v)
    for m in (50,100,150,200,250):
        dual(f"波動目標 & 收盤>SMA{m}",lambda f:v(f)*(f.c>(f.sma200 if m==200 else f.c.rolling(m).mean())))
    dual("波動目標 & SMA50>SMA200",lambda f:v(f)*(f.sma50>f.sma200))
    dual("波動目標^2 (σ²) & >SMA200",lambda f:np.minimum(1,(T/f.sd)**2)*(f.c>f.sma200))
    dual("2% & >SMA200 & VIX<25",lambda f:v(f)*(f.c>f.sma200)*(f.vix<25))
    dual("SMA200 上做多、下做空(半倉)",lambda f:v(f)*np.where(f.c>f.sma200,1,-.5))
    print("平均曝險(2%):",[round(float((v(f)*(f.c>f.sma200)).mean()),2) for f in fr])
