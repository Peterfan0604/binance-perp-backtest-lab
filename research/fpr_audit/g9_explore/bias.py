import sys,os; sys.path.insert(0,os.getcwd())
import numpy as np, soxl_lab3 as G, soxl_lab as L
seed=int(sys.argv[1]); rng=np.random.default_rng(seed); g=[];p=[];u=[]
for _ in range(150):
    w=G.world(rng,1500); t=G.sim(w,*G.p1(w)); g.append(t.gross.mean()); u.append(w.px.pct_change().mean()); p.append(L.pf(L.net(t,"base")))
g=np.array(g); print(f"seed {seed}: worlds 150 mean gross {g.mean():+.3%} t={g.mean()/g.std()*150**.5:+.1f}; daily drift {np.mean(u):+.4%}; median net PF {np.median(p):.2f}, share PF>=2 {np.mean(np.array(p)>=2):.1%}")
