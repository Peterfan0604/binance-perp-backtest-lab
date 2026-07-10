# -*- coding: utf-8 -*-
import sys, os, threading, tempfile, shutil
try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass
import numpy as np
import pandas as pd
import qr_data as D
import qr_engine as E

checks = []


def ck(name, cond):
    checks.append((name, bool(cond)))
    print(f"  [{'PASS' if cond else 'FAIL'}] {name}")


def _base(sym, itv=""):
    return sum(ord(c) for c in sym) * 7 + len(itv)


FUND_CALLS = {}


def mk_kl(sym, itv, days, cache):
    b = _base(sym, itv)
    return pd.DataFrame({"open_time": [b + i for i in range(5)], "open": [1.0] * 5,
                         "high": [2.0] * 5, "low": [0.5] * 5, "close": [float(b)] * 5,
                         "volume": [3.0] * 5, "close_time": [b + i + 1 for i in range(5)]})


def mk_fund(sym, days, cache):
    FUND_CALLS[sym] = FUND_CALLS.get(sym, 0) + 1
    return (np.array([_base(sym)], dtype="int64"), np.array([0.0001 * (_base(sym) % 7)], dtype=float))


def mk_oi(sym, itv, days, cache):
    return pd.DataFrame({"open_time": [_base(sym, itv)], "oi": [float(_base(sym) % 50)]})


def _norm(store):
    out = {}
    for k, (kl, ft, fr, oi) in store.items():
        out[k] = (kl.to_csv(index=False),
                  None if ft is None else tuple(ft.tolist()),
                  None if fr is None else tuple(fr.tolist()),
                  None if oi is None else oi.to_csv(index=False))
    return out


_orig = (E.fetch_klines, E.fetch_funding, E.fetch_oi)
E.fetch_klines, E.fetch_funding, E.fetch_oi = mk_kl, mk_fund, mk_oi
try:
    combos = [(s, i) for s in ("AAAUSDT", "BBBUSDT", "CCCUSDT", "DDDUSDT", "EEEUSDT")
              for i in ("15m", "1h", "1d")]
    cfg = {"lookback_days": 720, "cache_dir": "x", "use_funding": True,
           "fetch_workers": 4, "fetch_rate_per_sec": 1e9, "fetch_burst": 1e9}
    FUND_CALLS.clear()
    sp, okp = E._fetch_parallel(cfg, combos, 4)
    par_fund_calls = dict(FUND_CALLS)
    FUND_CALLS.clear()
    ss, oks = E._fetch_serial(dict(cfg, fetch_workers=1), combos)
    ck("parallel store == serial store (order-independent)", _norm(sp) == _norm(ss))
    ck("both cover all combos ok", okp == oks == len(combos) == 15)
    ck("funding fetched ONCE per unique symbol (5, not 15)",
       len(par_fund_calls) == 5 and all(v == 1 for v in par_fund_calls.values()))
    sp2, _ = E._fetch_parallel(dict(cfg, use_funding=False), combos, 4)
    ss2, _ = E._fetch_serial(dict(cfg, use_funding=False, fetch_workers=1), combos)
    ck("parallel==serial with use_funding=False", _norm(sp2) == _norm(ss2))
finally:
    E.fetch_klines, E.fetch_funding, E.fetch_oi = _orig
    D.set_rate_gate(None, None)

g = D._RateGate(10.0, 10.0)
ok1, w1 = g._try(0.0, 10.0)
ok2, w2 = g._try(0.0, 10.0)
ok3, w3 = g._try(1.0, 10.0)
ck("rategate grant/deny/refill", ok1 and (not ok2) and abs(w2 - 1.0) < 1e-9 and ok3)
g2 = D._RateGate(10.0, 10.0)
g2._try(0.0, 10.0)
g2._try(100.0, 0.0)
ck("rategate refill capped at burst", g2.tokens <= 10.0 + 1e-9)
okX, wX = D._RateGate(1.0, 1.0)._try(0.0, 5.0)
ck("rategate FAILINJECT deny+wait when insufficient", (not okX) and abs(wX - 4.0) < 1e-9)

tmp = tempfile.mkdtemp()
try:
    errs = []

    def w(v):
        try:
            D._atomic_to_csv(pd.DataFrame({"a": [v]}), os.path.join(tmp, "f%d.csv" % v))
        except Exception as e:
            errs.append(repr(e))
    ths = [threading.Thread(target=w, args=(v,)) for v in range(8)]
    [t.start() for t in ths]
    [t.join() for t in ths]
    leftover = [f for f in os.listdir(tmp) if ".tmp." in f]
    allok = all(os.path.exists(os.path.join(tmp, "f%d.csv" % v))
                and int(pd.read_csv(os.path.join(tmp, "f%d.csv" % v))["a"][0]) == v for v in range(8))
    ck("atomic concurrent DISTINCT-path (production): 8 valid / no error / no leftover .tmp",
       (not errs) and (not leftover) and allok)

    p = os.path.join(tmp, "u.csv")
    seen = []
    _orig_replace = os.replace

    def _cap(a, b):
        seen.append(a)
        return _orig_replace(a, b)
    os.replace = _cap
    try:
        D._atomic_to_csv(pd.DataFrame({"a": [1]}), p)
        D._atomic_to_csv(pd.DataFrame({"a": [2]}), p)
    finally:
        os.replace = _orig_replace
    ck("atomic tmp name unique per call (uuid) + valid final",
       len(seen) == 2 and seen[0] != seen[1] and all(".tmp." in s for s in seen)
       and int(pd.read_csv(p)["a"][0]) == 2)
finally:
    shutil.rmtree(tmp, ignore_errors=True)

npass = sum(1 for _, o in checks if o)
ntot = len(checks)
print("-" * 60)
print(f"fetch_parallel: {npass}/{ntot} 通過")
sys.exit(0 if npass == ntot else 1)
