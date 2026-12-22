# -*- coding: utf-8 -*-
from vg10_core import *

SPLIT = pd.Timestamp("2010-03-11"); BEG = pd.Timestamp("1995-06-01"); END = pd.Timestamp("2026-12-21")
_v = load("^VIX").close; _irx = load("^IRX").close
VIX = _v; IRX = _irx


def synth3(c, idx, exp=.0095, k=2, spread=0.0):
    irx = IRX.reindex(idx).ffill().values / 100
    r1 = np.concatenate([[np.nan], c[1:] / c[:-1] - 1])
    return 3 * r1 - (k * (irx + spread) + exp) / 252


def signals(s, vix, beg=None, reenter=True, onebook=False, zwin=20, **kw):
    I = indicators(s, vix, zwin=zwin)
    A, B = rules(I, **kw)
    if beg is not None:
        k = s.index >= beg
        A = [(r[0], r[1] & k, r[2], r[3] & k, r[4], r[5]) for r in A]
        B = [(r[0], r[1] & k, r[2], r[3] & k, r[4], r[5]) for r in B]
    return I, run_rules(A, reenter, onebook), run_rules(B, reenter, onebook), A, B


def caldays(idx):
    return np.concatenate([[0], np.diff(idx.values).astype("timedelta64[D]").astype(int)])


_cache = {}


def core(w=1.23, L_=1.0, sigs=None, keep=False, **kw):
    out = []
    for nm in ("I", "II"):
        if nm not in _cache:
            if nm == "I":
                s = load("^SOX"); s = s[s.index < SPLIT]
                v = VIX.reindex(s.index).ffill().values
                I, pa, pb, A, B = signals(s, v, beg=BEG)
                r = synth3(s.close.values, s.index); k = s.index >= BEG
            else:
                s = load("SOXX"); s = s[s.index <= END]
                v = VIX.reindex(s.index).ffill().values
                I, pa, pb, A, B = signals(s, v)
                r = load("SOXL").close.reindex(s.index).pct_change().values; k = s.index >= SPLIT
            _cache[nm] = dict(idx=s.index[k], a=pa.mean(1)[k], b=pb.mean(1)[k], sd=I["sd20"][k], r=np.nan_to_num(r[k]), pa=pa[k], pb=pb[k],
                              names=[x[0] for x in A] + [x[0] for x in B], c=s.close.values[k], I={q: z[k] for q, z in I.items()})
        d = _cache[nm]
        t = target(d["a"], d["b"], d["sd"], w=w, L=L_)
        held, pnl, dq = account(t, d["r"], caldays(d["idx"]), rel="max", **kw)
        out.append(pd.DataFrame(dict(a=d["a"], b=d["b"], target=t, held=held, pnl=pnl, dq=dq, ret=d["r"]), index=d["idx"]))
    return out


def reference():
    return pd.read_csv(os.path.join(OUTD, "g10_daily.csv"), parse_dates=["day"]).set_index("day")
