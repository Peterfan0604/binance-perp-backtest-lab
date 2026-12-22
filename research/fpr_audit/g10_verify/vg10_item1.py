# -*- coding: utf-8 -*-
from vg10_core2 import *


def statement(held, dq, ret, pnl_cost=.0014, fund=.00039, cd=None, inc_fund=False, inc_fee="both"):
    n = len(held); px = np.cumprod(1 + ret)
    q = 0.0; cost = 0.0; fee = 0.0; fnd = 0.0; out = []
    for i in range(n):
        if inc_fund and q > 0 and i > 0 and cd is not None:
            fnd += q * px[i - 1] * fund * cd[i]
        d = dq[i] / px[i]
        if d == 0:
            continue
        nq = q + d
        if abs(nq) < 1e-12:
            nq = 0.0
        if q == 0 or q * d > 0:
            cost = (cost * abs(q) + px[i] * abs(d)) / abs(nq) if nq else 0.0
            if inc_fee == "both":
                fee += abs(dq[i]) * pnl_cost / 2
            q = nq; continue
        close_q = min(abs(d), abs(q)); fr = close_q / abs(q)
        pl = np.sign(q) * close_q * (px[i] - cost)
        pl -= close_q * px[i] * pnl_cost / 2 + fee * fr + fnd * fr
        fee *= 1 - fr; fnd *= 1 - fr
        out.append(pl)
        if q * nq < 0:
            cost = px[i]; fee = abs(nq) * px[i] * pnl_cost / 2; fnd = 0.0
        q = nq
    return np.array(out)


def per_rule(pos, ret, cd, cost=.0014, fund=.00039, wgt=None):
    T, m = pos.shape; out = []
    for j in range(m):
        p = pos[:, j].astype(float); w = 1.0 if wgt is None else wgt[j]
        cur = 0.0; h = 0.0; on = False
        for i in range(T):
            if on:
                cur += h * ret[i] - (fund * cd[i] if h > 0 else 0)
            if p[i] != h:
                if on:
                    out.append(w * (cur - cost)); cur = 0.0
                on = p[i] != 0; h = p[i]
        if on:
            out.append(w * (cur - cost / 2))
    return np.array(out)


if __name__ == "__main__":
    S = core(); ref = reference()
    for nm, s in zip(("1995-2010", "2010-2026"), S):
        q = stats(s.pnl); e = episodes(s.held.values, s.pnl.values)
        j = s.join(ref, rsuffix="_ref", how="inner")
        cd = caldays(s.index)
        print(nm, "天數", len(s), "S %.4f 年化 %.2f%% 回撤 %.2f%% MAR %.3f t %.2f | PF 空手到空手 %.3f(%d) 勝率 %.0f%% | 逐日 PF %.3f" % (
            q["S"], q["ann"] * 100, q["dd"] * 100, q["mar"], q["t"], pf(e), len(e), (e > 0).mean() * 100, pf(s.pnl)))
        for kw in (dict(), dict(inc_fund=True, cd=cd), dict(inc_fee="close")):
            x = statement(s.held.values, s.dq.values, s.ret.values, **kw)
            print("    對帳單", kw if "cd" not in kw else "含資金費", "PF %.3f 勝率 %.0f%% 筆數 %d 合計 %.3f(逐日合計 %.3f)" % (pf(x), (x > 0).mean() * 100, len(x), x.sum(), s.pnl.sum()))
        print("    逐日比對:目標差 max %.2e held 差 max %.2e pnl 差 max %.2e 相同列數 %d / %d" % (
            (j.target - j.target_ref).abs().max(), (j.held - j.held_ref).abs().max(), (j.pnl - j.pnl_ref).abs().max(), len(j), len(s)))
        print("    暴露:部位非零天數 %.0f%% 平均|held| %.3f 最大多 %.2f 最大空 %.2f 年換手 %.1f" % ((s.held != 0).mean() * 100, s.held.abs().mean(), s.held.max(), s.held.min(), s.dq.abs().sum() / len(s) * 252))
    al = pd.concat([x.pnl for x in S]); q = stats(al)
    print("合計 S %.4f 年化 %.2f%% 回撤 %.2f%% MAR %.3f" % (q["S"], q["ann"] * 100, q["dd"] * 100, q["mar"]))
    yr = al.groupby(al.index.year).sum() * 100
    print("年度為正", (yr > 0).sum(), "/", len(yr), "最差", yr.nsmallest(3).round(1).to_dict())
