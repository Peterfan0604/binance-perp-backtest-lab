# -*- coding: utf-8 -*-
import sys, json
from datetime import date, datetime, time as dtime
import numpy as np
sys.path.insert(0, r"C:\Users\peter\.claude\jobs\e2f94fa4\tmp\verify_g5")
from common import *
from zoneinfo import ZoneInfo
TPE, NY = ZoneInfo("Asia/Taipei"), ZoneInfo("America/New_York")
rows = [json.loads(l) for l in open(COV, encoding="utf-8") if l.strip()]
us = [r for r in rows if r.get("ticker") and not str(r["ticker"]).split(".")[0].isdigit()]
chk = [("COST","2026-07-17T02:53:52"),("SNDK","2026-07-17T03:10:43"),("MU","2026-07-24T00:28:58"),("GOOG","2026-08-26T00:37:43"),
       ("GEV","2026-09-01T15:59:31"),("BRK-B","2026-09-07T16:27:21"),("GEV","2026-09-17T19:04:08"),("SO","2026-09-25T22:38:34"),
       ("MS","2026-09-25T22:42:53"),("LLY","2026-09-29T18:31:49"),("RIG","2026-10-01T17:49:39"),("LLY","2026-10-04T19:01:52")]
for t, ts in chk:
    r = [x for x in us if x["ticker"] == t and x["ts"] == ts][0]
    d, a, c, _ = load_yahoo(t.replace(".", "-"))
    ds = [str(x) for x in d]
    tny = datetime.fromisoformat(ts).replace(tzinfo=TPE).astimezone(NY)
    i = int(np.searchsorted(d, np.datetime64(tny.date().isoformat())))
    lo = max(0, i - 2)
    print("%-5s ts(TPE)=%s NY=%s spot=%s | closes: %s" % (t, ts, tny.strftime("%a %m-%d %H:%M"), r["spot"],
          ", ".join("%s=%.2f" % (ds[k][5:], c[k]) for k in range(lo, min(len(ds), i + 2)))))
