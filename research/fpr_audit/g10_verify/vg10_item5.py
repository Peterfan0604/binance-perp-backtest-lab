# -*- coding: utf-8 -*-
import sys, json
from vg10_core2 import *
from vg10_item1 import statement

US = ["^NDX", "^GSPC", "^DJI", "^RUT", "XLK", "XLF", "XLE", "XLI", "XLY", "XLV", "XLB", "XLP", "XLU"]
INTL = ["^N225", "^GDAXI", "^FTSE", "^FCHI", "^HSI", "^KS11", "^TWII", "^AXJO", "^GSPTSE", "^BVSP", "^BSESN", "^SSMI", "^AEX", "^MXX"]
B0 = pd.Timestamp("1990-01-02")


def one(t, lag=False):
    s = load(t); s = s[s.index <= END]
    if lag:
        v = VIX.reindex(s.index - pd.Timedelta(days=1), method="ffill", limit=7).values
    else:
        v = VIX.reindex(s.index).ffill().values
    I, pa, pb, A, B = signals(s, v, beg=B0)
    k = s.index >= B0; idx = s.index[k]; r = np.nan_to_num(synth3(s.close.values, s.index)[k])
    r[0] = 0.0
    a, b, sd = pa.mean(1)[k], pb.mean(1)[k], I["sd20"][k]; cd = caldays(idx); out = {}
    for nm, (x, y) in dict(core=(a, b), A=(a, b * 0), B=(a * 0, b)).items():
        h, p, dq = account(target(x, y, sd), r, cd, rel="max"); out[nm] = pd.Series(p, index=idx)
        if nm == "core":
            o = idx < SPLIT; pfs = [pf(statement(h[q], dq[q], r[q], inc_fund=True, cd=cd[q])) if h[q].any() else np.nan for q in (o, ~o)]; eps = [pf(episodes(h[q], p[q])) for q in (o, ~o)]
    return out, eps, pfs


def grp(names, lag, ref):
    D = {k: {} for k in ("core", "A", "B")}; rows = []
    for t in names:
        o, e, p = one(t, lag)
        for k in D:
            D[k][t] = o[k]
        c = o["core"]; m = c.index < SPLIT; S = lambda q: q.mean() / q.std() * 252 ** .5
        z = ref["table"][t]; rows.append((t, S(c[m]), z["S 前"], S(c[~m]), z["S 後"], S(c), z["S 全"], S(o["A"]), z["S 只A"], S(o["B"]), z["S 只B"], e[0], z["PF 前"], e[1], z["PF 後"], p[0], p[1]))
    q = pd.DataFrame(rows, columns="t S前 (檔) S後 (檔) S全 (檔) 只A (檔) 只B (檔) PF前 (檔) PF後 (檔) 對帳PF前 對帳PF後".split()).set_index("t"); print(q.round(2).to_string())
    av = {k: pd.DataFrame(v).sort_index().mean(axis=1).fillna(0) for k, v in D.items()}; c = av["core"]; m = c.index < SPLIT
    a, b = stats(c[m]), stats(c[~m]); al = {k: stats(v)["S"] for k, v in av.items()}
    print("等權平均:前 S %.3f t %.2f MAR %.2f | 後 S %.3f t %.2f MAR %.2f | 全期 核心 %.3f A %.3f B %.3f;檔案:前 %.3f t %.2f、後 %.3f t %.2f、全期 %s" % (
        a["S"], a["t"], a["mar"], b["S"], b["t"], b["mar"], al["core"], al["A"], al["B"], ref["before"]["sharpe"], ref["before"]["t"], ref["after"]["sharpe"], ref["after"]["t"], {k: round(v, 3) for k, v in ref["sharpe_all"].items()}))
    both = ((q.iloc[:, 0] > 0) & (q.iloc[:, 2] > 0)).sum(); mx = max(np.nanmax(np.abs(q.iloc[:, i].values - q.iloc[:, i + 1].values)) for i in (0, 2, 4, 6, 8)); print("兩段都 > 0:%d / %d;S 與檔案的最大差 %.4f" % (both, len(q), mx))
    return a, b, al, both, D


if __name__ == "__main__":
    ref = json.load(open(os.path.join(OUTD, "g10_external.json"), encoding="utf-8"))
    if sys.argv[1] == "us":
        a, b, al, both, D = grp(US, False, ref["美股組"])
        ok = [a["t"] > 1.65 and b["t"] > 1.65, both >= 9, al["core"] > max(al["A"], al["B"])]; print("登記 1~3:", ok, "→", "1~3 至少過兩項" if sum(ok) >= 2 else "1~3 過不到兩項 → 不成立", "|檔案判定", ref["verdict"])
        pd.to_pickle({k: pd.DataFrame(v).sort_index() for k, v in D.items()}, "C:/Users/peter/.claude/jobs/4cc411d4/tmp/verify3/us_daily.pkl")
    else:
        grp(INTL, True, ref["海外組"])
