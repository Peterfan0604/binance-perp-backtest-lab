# -*- coding: utf-8 -*-
import itertools
from vg10_item3 import *


def doc_defs(I):
    lo, hi = osc_conds(I); xl, xs = exit_conds(I)
    with np.errstate(invalid="ignore"):
        up, dn = I["c"] > I["sma200"], I["c"] < I["sma200"]
        TR = {"200": (up, dn), "200&50": (up & (I["c"] < I["sma50"]), dn & (I["c"] > I["sma50"]))}; PN = {v: I["vix"] > v for v in (20, 25, 30)}
    return lo, hi, TR, PN, {x: (xl[x][0], xs[x][0], xl[x][1]) for x in xl}


def bootdiff(p, q, reps=2000, block=60, seed=3):
    rng = np.random.default_rng(seed); n = len(p); s = rng.integers(0, n - block, (reps, n // block + 1)); i = (s[:, :, None] + np.arange(block)).reshape(reps, -1)[:, :n]
    f = lambda x: x[i].mean(1) / x[i].std(1) * 252 ** .5
    d = f(p) - f(q); return d.std(), (d <= 0).mean()


if __name__ == "__main__":
    res = {}
    for nm in ("I", "II"):
        s, v, r, k = data(nm); I, mlo, mhi, mTR, mPN, mEX = my_defs(s, v, 10); D = doc_defs(I); M = (mlo, mhi, mTR, mPN, mEX); r = np.nan_to_num(r[k]); sd = I["sd20"][k]; idx = s.index[k]
        kk = k if nm == "I" else np.ones(len(k), bool)
        for o, t, p, x in itertools.product((0, 1), repeat=4):
            src = lambda j, w: (D, M)[w][j]
            A, B = build_rules(src(0, o), src(1, o), src(2, t), src(3, p), src(4, x), kk); a, b = run_rules(A, True, False)[k].mean(1), run_rules(B, True, False)[k].mean(1)
            q, pn = evaluate(a, b, sd, r, idx); res[nm, o, t, p, x] = (q, pn)
    print("超賣 趨勢 恐慌 出場(文 = 文件,我 = 我的)| 1995–2010 S MAR 對帳單PF | 2010–2026 S MAR 對帳單PF | 合計 S MAR")
    for key in itertools.product((0, 1), repeat=4):
        a, b = res[("I",) + key], res[("II",) + key]; c = stats(np.r_[a[1], b[1]])
        print(" ".join("文我"[z] for z in key), "| %.2f %.2f %.2f | %.2f %.2f %.2f | %.2f %.2f" % (a[0]["S"], a[0]["mar"], a[0]["pf"], b[0]["S"], b[0]["mar"], b[0]["pf"], c["S"], c["mar"]))
    for j, n in enumerate(("超賣", "趨勢", "恐慌", "出場")):
        for era in ("I", "II"):
            d = [res[(era,) + key][0]["S"] - res[(era,) + key[:j] + (1,) + key[j + 1:]][0]["S"] for key in itertools.product((0, 1), repeat=4) if key[j] == 0]; print(n, era, "文件比我的高 S %.2f(8 組平均)" % np.mean(d), end="  ")
        print()
    for era in ("I", "II"):
        a, b = res[(era, 0, 0, 0, 0)][1], res[(era, 1, 1, 1, 1)][1]; sd_, p_ = bootdiff(a, b); print(era, "全文件 − 全我的:S 差 %.2f,區塊重抽標準誤 %.2f,P(差≤0) %.3f" % (stats(a)["S"] - stats(b)["S"], sd_, p_))
    a, b = (np.r_[res[("I",) + (z,) * 4][1], res[("II",) + (z,) * 4][1]] for z in (0, 1)); sd_, p_ = bootdiff(a, b); print("合計:S 差 %.2f,標準誤 %.2f,P(差≤0) %.3f" % (stats(a)["S"] - stats(b)["S"], sd_, p_))
    allS = [stats(np.r_[res[("I",) + key][1], res[("II",) + key][1]])["S"] for key in itertools.product((0, 1), repeat=4)]; print("16 組合合計 S:最低 %.2f 中位 %.2f 最高 %.2f;文件組合排名第 %d" % (min(allS), np.median(allS), max(allS), 1 + sum(z > allS[0] for z in allS)))
    pd.to_pickle({k_: v_[1] for k_, v_ in res.items()}, "C:/Users/peter/.claude/jobs/4cc411d4/tmp/verify3/factorial.pkl")
