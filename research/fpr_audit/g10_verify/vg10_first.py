# -*- coding: utf-8 -*-
import sys, itertools
from vg10_core import *

SPLIT = pd.Timestamp("2010-03-11"); BEG = pd.Timestamp("1995-06-01")
vix = load("^VIX").close
ref = pd.read_csv(os.path.join(OUTD, "g10_daily.csv"), parse_dates=["day"]).set_index("day")


def seg(sig, price, beg, end, synth, reenter, onebook, zwin, ddof=1, rel="target", w=1.23, exp=.0095):
    s = load(sig)
    s = s[s.index <= end]
    v = vix.reindex(s.index).ffill().values
    I = indicators(s, v, zwin=zwin, ddof=ddof)
    A, B = rules(I)
    pa = run_rules(A, reenter, onebook); pb = run_rules(B, reenter, onebook)
    a = pa.mean(1); b = pb.mean(1)
    t = target(a, b, I["sd20"], w=w)
    if synth:
        irx = load("^IRX").close.reindex(s.index).ffill().values / 100
        cd = np.concatenate([[1], np.diff(s.index.values).astype("timedelta64[D]").astype(int)])
        r = 3 * I["r1"] - (2 * irx + exp) * cd / 365
    else:
        p = load(price).close.reindex(s.index)
        r = p.pct_change().values
    k = s.index >= beg
    idx = s.index[k]
    t, r, a, b = t[k], np.nan_to_num(r[k]), a[k], b[k]
    cd = np.concatenate([[0], np.diff(idx.values).astype("timedelta64[D]").astype(int)])
    held, pnl, dq = account(t, r, cd, rel=rel)
    return pd.DataFrame(dict(a=a, b=b, target=t, held=held, pnl=pnl, dq=dq, ret=r), index=idx)


if __name__ == "__main__":
    for reenter, onebook, zwin in itertools.product((False, True), (True, False), (20, 60)):
        s1 = seg("^SOX", None, BEG, SPLIT - pd.Timedelta(days=1), True, reenter, onebook, zwin)
        s2 = seg("SOXX", "SOXL", SPLIT, pd.Timestamp("2026-12-21"), False, reenter, onebook, zwin)
        line = []
        for s in (s1, s2):
            q = stats(s.pnl); e = episodes(s.held.values, s.pnl.values)
            j = s.join(ref, rsuffix="_ref", how="inner")
            line.append("S %.3f ann %.2f%% dd %.2f%% mar %.3f PFep %.2f(%d) | 目標差 max %.4f 均 %.5f corr %.4f" % (
                q["S"], q["ann"] * 100, q["dd"] * 100, q["mar"], pf(e), len(e),
                (j.target - j.target_ref).abs().max(), (j.target - j.target_ref).abs().mean(), np.corrcoef(j.target, j.target_ref)[0, 1]))
        print("reenter", reenter, "onebook", onebook, "zwin", zwin); print("   ", line[0]); print("   ", line[1])
