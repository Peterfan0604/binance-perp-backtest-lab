# -*- coding: utf-8 -*-
import sys, json
from datetime import date
import fxa as F, lib as L

D1, D2 = date(2026, 12, 22), date(2026, 12, 23)
T1, _ = F.T_of(D1)
T2, ses2 = F.T_of(D2)
HIST = F.make_hist(D1)


def Ex(code, msg="x", http=400):
    return (http, json.dumps({"code": code, "msg": msg}))


KINDS = {"-1008(503 過載)": lambda: ("pre", Ex(-1008, "Server is currently overloaded", 503)), "429": lambda: ("pre", Ex(-1003, "Too many requests.", 429)),
         "503 HTML(閘道,沒送達)": lambda: ("pre", (503, "<html>x</html>")), "逾時(沒送達)": lambda: ("pre", TimeoutError("timed out")),
         "-2019(保證金不足)": lambda: ("pre", Ex(-2019, "Margin is insufficient.")), "-4131": lambda: ("pre", Ex(-4131, "PERCENT_PRICE")),
         "418": lambda: ("pre", Ex(-1003, "banned", 418))}
only = sys.argv[1] if len(sys.argv) > 1 else None
for tgt2, word in ((-0.5, "反向"), (0.0, "歸零"), (0.2, "減倉"), (0.8, "加碼")):
    if only and only != word:
        continue
    for name, act in KINDS.items():
        row = []
        for dur in (30, 60, 100, 150, 240, 600, 1800):
            start, end = T1 - 16 * F.MIN, ses2["close_ms"] + 125 * F.MIN

            def hook(fx, m, pth, p, dur=dur, act=act):
                if T2 - 5000 <= fx.now <= T2 + dur * 1000 and m == "POST" and pth == "/fapi/v1/order":
                    return act()
            fx = F.FX(start, end, F.flat_path(45.0), HIST, equity=1000.0, hook=hook)
            rig = F.Rig(fx, targets={D1.isoformat(): 0.5, D2.isoformat(): tgt2}, mem=True)
            r = rig.run()
            dn = [e for e in rig.events("avg_done") if e["date"] == D2.isoformat()]
            d = dn[0] if dn else {}
            want = {k: float(v) for k, v in (d.get("want") or {}).items()}
            got = {s: fx.pos[s][0] for s in F.SIDES}
            ok = bool(dn) and all(abs(got[s] - want.get(s, -1)) < 1e-6 for s in F.SIDES)
            t_done = next((F.hhmm(t)[6:] for t, k in (F.closes(fx) + F.opens(fx))[::-1] if t >= T2), "-")
            row.append(f"{dur}s:{'做到' if ok else '沒做(' + str((d.get('no_cut') or {}).get('LONG') or d.get('no_add')) + ')'}")
            rig.done()
        print(f"目標 {word} | 下單端點連續 {name:20s} → " + "  ".join(row), flush=True)
