from eng import *
sys.path.insert(0,os.path.join(os.environ["CLAUDE_JOB_DIR"],"tmp"))
import scan as S
FR=S.frames(); PP=[S.prep(f) for f in FR]; off=len(FR[0]); N=off+len(FR[1])
days=np.r_[FR[0].index.to_numpy(),FR[1].index.to_numpy()].astype("datetime64[D]"); yr=days.astype("datetime64[Y]").astype(int)+1970
px=[f.px.to_numpy(float) for f in FR]; ret=np.r_[0,px[0][1:]/px[0][:-1]-1,0,px[1][1:]/px[1][:-1]-1]
sd=np.r_[3*FR[0].rv20.to_numpy()/252**.5,3*FR[1].rv20.to_numpy()/252**.5]; K_=np.where(np.isfinite(sd),np.minimum(1.0,.02/sd),0)
cal=np.r_[0,np.diff(days).astype(int)]; cal[off]=0; fund=F*cal
def ij(P,e,nx,mh):
    n=len(P["px"]); en=S.nxt(e,False); I=[];J=[]; i=0
    while i<n-1:
        i=en[i]
        if i>=n-1: break
        j=min(nx[i],i+mh,n-1); I.append(i);J.append(j); i=j
    return I,J
def build(filt=None):
    names=[]; cols=[]; ent=[]
    for s in S.SIG:
        for r in S.REG:
            ms=[P["sig"][s]&P["reg"][r] for P in PP]
            for side,ex in ((1,"xl"),(-1,"xs")):
                for x in PP[0][ex]:
                    p=np.zeros(N,np.int8); ne=[]
                    for k,(P,m) in enumerate(zip(PP,ms)):
                        nx,mh=P[ex][x]; I,J=ij(P,m,nx,mh)
                        for i,j in zip(I,J): p[i+k*off:j+k*off]=side
                        ne+= [i+k*off for i in I]
                    if len(ne)>=30: names.append((s,r,side,x)); cols.append(p); ent.append(np.array(ne))
    return names,np.array(cols,np.int8).T,ent
if __name__=="__main__":
    import time; t=time.time(); names,POS,ent=build(); print("rules",len(names),POS.shape,round(POS.nbytes/1e6),"MB",round(time.time()-t),"s")
    np.save("pos.npy",POS); pd.to_pickle((names,ent),"names.pkl")
