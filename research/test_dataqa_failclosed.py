# -*- coding: utf-8 -*-
import sys, os, tempfile
import pandas as pd
import qr_dataqa as QA

KL_COLS = ["open_time", "open", "high", "low", "close", "volume"]
CASES = []
def check(name, cond):
    CASES.append(bool(cond))
    print(("  [PASS] " if cond else "  [FAIL] ") + name)

def _kl(rows):
    return pd.DataFrame(rows, columns=KL_COLS)

def _no_crash(fn):
    try:
        return fn(), False
    except Exception as e:
        return {"code": "CRASH:" + type(e).__name__, "severity": "CRASH"}, True

r = QA.check_klines(_kl([[1_700_000_000_000, 1, 2, 0.5, 1.5, 10],
                         [1_700_000_300_000, 1, 2, 0.5, 1.5, 10]]), "5m")
check("clean kline -> not CORRUPT (%s)" % r["code"], r["code"] != "CORRUPT" and r["severity"] in ("OK", "WARN"))

r, crashed = _no_crash(lambda: QA.check_klines(
    _kl([[1_700_000_000_000, 1, 2, 0.5, 1.5, 10], [float("nan")] * 6]), "5m"))
check("truncated-last-row kline -> CORRUPT/FAIL no-crash (%s)" % r["code"],
      (not crashed) and r["code"] == "CORRUPT" and r["severity"] == "FAIL")

r = QA.check_klines(_kl([[float("nan"), 1, 2, 0.5, 1.5, 1],
                         [float("nan"), 1, 2, 0.5, 1.5, 1]]), "5m")
check("all-NaN open_time -> CORRUPT", r["code"] == "CORRUPT")

fbad = pd.DataFrame([[1_700_000_000_000, 0.0001], [float("nan"), float("nan")]],
                    columns=["fundingTime", "fundingRate"])
r, crashed = _no_crash(lambda: QA.check_funding(fbad))
check("truncated-last-row funding -> CORRUPT/FAIL no-crash (%s)" % r["code"],
      (not crashed) and r["code"] == "CORRUPT" and r["severity"] == "FAIL")

with tempfile.TemporaryDirectory() as d:
    _kl([[1_700_000_000_000, 1, 2, 0.5, 1.5, 10],
         [1_700_000_300_000, 1, 2, 0.5, 1.5, 10]]).to_csv(
        os.path.join(d, "kl_AAAUSDT_5m_720d.csv"), index=False)
    with open(os.path.join(d, "kl_BBBUSDT_5m_720d.csv"), "w", encoding="utf-8") as f:
        f.write("open_time,open,high,low,close,volume\n")
        f.write("1700000000000,1,2,0.5,1.5,10\n")
        f.write(",,,,,\n")
    with open(os.path.join(d, "kl_CCCUSDT_5m_720d.csv"), "w", encoding="utf-8") as f:
        f.write("open_time,open,high,low,close,volume\n")
        f.write("1700000000000,1,2,0.5,1.5,10\n")
        f.write("178\n")
    res, crashed = _no_crash(lambda: QA.scan_cache(d))
    ncorrupt = sum(1 for x in (res or []) if x.get("code") == "CORRUPT")
    check("scan_cache survives corrupt lib + flags >=2 CORRUPT (crash=%s corrupt=%s)" % (crashed, ncorrupt),
          (not crashed) and ncorrupt >= 2)

def _fd(ts):
    return pd.DataFrame({"fundingTime": ts, "fundingRate": [0.0001] * len(ts)})
_k100 = _kl([[i * 28_800_000, 1, 2, 0.5, 1.5, 10] for i in range(100)])
_k100["close_time"] = _k100["open_time"] + 28_800_000 - 1
r = QA.check_funding_coverage(_k100, _fd(list(range(0, 100 * 28_800_000, 28_800_000))))
check("full-coverage funding -> OK (%s cov=%s)" % (r["code"], r.get("coverage_pct")),
      r["code"] == "FUNDING_COVERAGE_OK" and r["severity"] == "OK")
r = QA.check_funding_coverage(_k100, _fd(list(range(0, 40 * 28_800_000, 28_800_000))))
check("40-pct-coverage funding -> WARN LOW (%s cov=%s)" % (r["code"], r.get("coverage_pct")),
      r["code"] == "FUNDING_COVERAGE_LOW" and r["severity"] == "WARN")
r = QA.check_funding_coverage(_k100, None)
check("missing funding -> WARN LOW cov=0 (%s)" % r["code"],
      r["code"] == "FUNDING_COVERAGE_LOW" and r["severity"] == "WARN" and r.get("coverage_pct") == 0.0)
r, crashed = _no_crash(lambda: QA.check_funding_coverage(pd.DataFrame({"x": [1]}), _fd([0])))
check("uncomputable coverage -> WARN no-crash (%s)" % r["code"],
      (not crashed) and r["code"] == "COVERAGE_UNCOMPUTABLE" and r["severity"] == "WARN")


npass = sum(CASES); ntot = len(CASES)
print("failclosed: %d/%d 通過" % (npass, ntot))
sys.exit(0 if npass == ntot else 1)
