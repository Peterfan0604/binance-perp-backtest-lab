# -*- coding: utf-8 -*-
import os
from rb_common import *
from rb_lib import *
import pandas as pd

MIGR = {
    "AAVEUSDT": "LEND→AAVE 換幣", "POLUSDT": "MATIC→POL 換幣", "RENDERUSDT": "RNDR→RENDER 換幣", "SUSDT": "FTM→S 換幣",
    "KAIAUSDT": "KLAY→KAIA 換幣", "GUSDT": "GAL→G 換幣", "SKYUSDT": "MKR→SKY 換幣", "AUSDT": "EOS→A 換幣", "FORMUSDT": "BNX→FORM 換幣",
    "1000BTTCUSDT": "BTT→BTTC 重新計價", "1000LUNCUSDT": "LUNA(舊鏈) 重新上市", "RAYSOLUSDT": "RAY 重新上市", "DODOXUSDT": "DODO 重新上市",
    "BEAMXUSDT": "MC→BEAM 換幣", "BNXUSDT": "BNX 1:100 重新上市", "ICPUSDT": "ICP 重新上市", "TLMUSDT": "TLM 重新上市",
    "CTKUSDT": "CTK 重新上市", "CVCUSDT": "CVC 重新上市", "CVXUSDT": "CVX 重新上市", "SLPUSDT": "SLP 重新上市", "MAVIAUSDT": "MAVIA 重新上市",
    "AIAUSDT": "AIA 重新上市", "AERGOUSDTSETTLEDSETTLED": "AERGO 重新上市(第二段)",
}


def per_event_table(P, t, j, d, H, beta=None, extra=True):
    T = int(P["T"]); lh = P["lh"]
    R, rg, btcp, ewrp = P["retp"], P["rng"], P["btcp"], P["ew_residp"]
    beta = np.ones(len(t)) if beta is None else np.asarray(beta, float)
    out = []
    for i in range(len(t)):
        a, jj, dd = int(t[i]), int(j[i]), float(d[i])
        b = min(a + H - 1, int(lh[jj]) - 1)
        if b < a:
            continue
        rows = np.arange(a, b + 1)
        r1 = np.nan_to_num(R[rows + 1, jj].astype(float))
        bt = btcp[rows + 1]; ew = ewrp[rows + 1]
        raw = dd * r1.sum()
        hb = dd * (bt * beta[i]).sum()
        he = dd * ew.sum()
        rr = np.nan_to_num(rg[rows, jj].astype(float))
        xr = min(b + 1, T - 1)
        turn = np.r_[1.0, np.abs(r1[:-1])]
        cost = float((turn * (FIX + COEF * rr)).sum() + abs(1 + r1[-1]) * (FIX + COEF * float(np.nan_to_num(rg[xr, jj]))))
        px_end = float(np.prod(1.0 + r1))
        bh = dd * (px_end - 1.0)
        pxs = np.r_[1.0, np.cumprod(1.0 + r1)[:-1]]
        hb_bh = dd * (pxs * bt * beta[i]).sum(); he_bh = dd * (pxs * ew).sum()
        cost_bh = float((FIX + COEF * rr[0]) + px_end * (FIX + COEF * float(np.nan_to_num(rg[xr, jj]))))
        keys = (rows + 1) * int(P["N"]) + jj
        fk, fr = P["_fkeys"], P["_frates"]
        pos = np.minimum(np.searchsorted(fk, keys), len(fk) - 1)
        hitf = fk[pos] == keys
        rate = np.where(hitf, fr[pos], 0.0)
        fund = float((-dd * rate).sum())
        fund_bh = float((-dd * pxs * rate).sum())
        ivs = P["_fiv_by_key"][pos[hitf]] if hitf.any() else np.zeros(0)
        out.append(dict(i=i, t=a, j=jj, d=dd, b=b, nh=len(rows), raw=raw, hedge_btc=hb, hedge_ew=he, h=raw - hb - he, cost=cost, hnet=raw - hb - he - cost,
                        bh=bh, h_bh=bh - hb_bh - he_bh, cost_bh=cost_bh, hnet_bh=bh - hb_bh - he_bh - cost_bh, fund=fund, fund_bh=fund_bh,
                        n_settle=int(hitf.sum()), iv_min=float(ivs.min()) if len(ivs) else np.nan, iv_med=float(np.median(ivs)) if len(ivs) else np.nan,
                        min_rate=float(rate[hitf].min()) if hitf.any() else np.nan, max_rate=float(rate[hitf].max()) if hitf.any() else np.nan,
                        btc_sum=float(bt.sum()), ew_sum=float(P["ewp"][rows + 1].sum())))
    return pd.DataFrame(out)


if __name__ == "__main__":
    set_idle()
    P = load_panel(); prep_fund(P)
    T = int(P["T"]); syms = [str(s) for s in P["syms"]]
    t, j, fd = l_candidates(P)
    k = keep_entry(P, t, j)
    t, j, fd = t[k], j[k], fd[k]
    d = -np.ones(len(t))
    E = per_event_table(P, t, j, d, 168)
    E["sym"] = [syms[x] for x in E.j]
    E["fd_qv"] = fd[E.i.values]
    E["t0"] = P["fh"][E.j.values]
    hrs = pd.to_datetime(H0 + E.t.values.astype(np.int64) * HOUR, unit="ms", utc=True)
    E["year"] = hrs.year; E["month"] = hrs.strftime("%Y-%m"); E["week"] = (E.t // 168).astype(int)
    E["dead"] = P["lh"][E.j.values] < T - 24
    cb = P["cl"][:, int(P["bi"])].astype(float)
    E["btc30"] = [cb[x] / cb[x - 720] - 1 if x >= 720 else np.nan for x in E.t]
    E["cls"] = ["migr/relist" if s in MIGR else "new" for s in E.sym]
    E.to_csv(os.path.join(OUT, "rb_L_unit_events.csv"), index=False)
    print(E[["raw", "hedge_btc", "hedge_ew", "h", "cost", "hnet", "bh", "h_bh", "hnet_bh", "fund", "fund_bh"]].describe().T.round(4).to_string())
    print("classes", E.cls.value_counts().to_dict())
