import sys,os; sys.path.insert(0,os.getcwd())
src=open(os.path.join(os.path.dirname(os.path.abspath(__file__)),"lev.py"),encoding="utf-8").read(); a=src.index('print("== 實際歷史'); b=src.index("W,R,D=("); c=src.index('print("== 未來 5 年'); exec(src[:a]); exec(src[b:c])
print("== 本金最少要多少(湊到 5 USDT;未來 5 年、打 7 折)")
for E in (5.,8.,13.,20.,26.,50.,100.):
    o=[]
    for k in (1,2): e,sk,ex=sim(W[i],R[i],D[i],E,k,"round",cut); an,dd,S=stat(e,E); o.append(f"{k} 倍 年化 {np.median(an):+.1%} 回撤 {np.median(dd):.0%} S {np.median(S):.2f} 曾剩不到一半 {np.mean(e.min(0)<E/2):.0%}")
    print(f"  {E:5.0f} USDT: "+" | ".join(o))
