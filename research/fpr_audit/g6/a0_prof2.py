import time, math, numpy as np
from g6common import GL, load_hd_cached, signs_like_null, flip_with_signs
from fastgrid import skeleton_fast
import cProfile, pstats
bars, W = load_hd_cached()
nb = flip_with_signs(bars, signs_like_null(len(bars["o"]), 5))
A = float(nb["o"][0]); d = 0.02
t=time.time(); x=np.log(nb["o"]); print("log %.3f"%(time.time()-t))
t=time.time(); GL.level_arrays(nb["o"], nb["h"], nb["l"], nb["c"], A, d); print("level_arrays %.3f"%(time.time()-t))
cProfile.run("skeleton_fast(nb, A, d)", "prof.out")
p = pstats.Stats("prof.out"); p.sort_stats("cumtime").print_stats(12)
t=time.time(); sk = skeleton_fast(nb, A, d); t2=time.time()
ep = GL.walk(sk, 4, nb, A, d, windows=W); t3=time.time()
keys_all = sorted(set(GL.month_key(nb["t"]).tolist())); t4=time.time()
s = GL.period_sums(keys_all, ep, nb, GL.month_key); t5=time.time()
print("skel %.2f walk %.2f keys %.2f psums %.2f"%(t2-t,t3-t2,t4-t3,t5-t4))
