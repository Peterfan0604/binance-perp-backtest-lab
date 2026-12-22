from eng import *
for lab,f in (("1994–2010 合成三倍",OLD),("2010–2026 SOXL",NEW)):
    print("==",lab,"(算術報酬,未複利)"); S={}
    for nm in ("R","C","P1","P2","T200"):
        T=trades_of(f,nm)
        for sz in ("fix","vol"):
            x,t=pnl(f,T,sz); show(f"{nm} {'固定名目1倍' if sz=='fix' else '波動目標2%/日,上限1倍'}",stat(x,t)); S[nm+"_"+sz]=x
    c=pd.DataFrame(S)[["R_vol","C_vol","P1_vol","P2_vol"]].corr().round(2); print(c.to_string())
b=pd.read_csv("research_out/soxl_lab/g8_trades.csv"); b=b[(b.strat=="B1")&(b.venue=="etf")]; b["day"]=pd.to_datetime(b.day); net=(b.gross-b.fund-.0020).set_axis(b.day); sd=NEW.sd.shift(1)
for sz in ("fix","vol"):
    q=1 if sz=="fix" else np.minimum(1,.02/sd.reindex(net.index).to_numpy()); x=(net*q).reindex(NEW.index).fillna(0); print("B1",sz,"(來回 0.20%)"); show("B1 "+sz,stat(x)); 
    print("   與 R / P2 相關:",round(x.corr(pnl(NEW,trades_of(NEW,'R'),sz)[0]),2),round(x.corr(pnl(NEW,trades_of(NEW,'P2'),sz)[0]),2))
