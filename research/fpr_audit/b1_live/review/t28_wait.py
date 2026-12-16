# -*- coding: utf-8 -*-
from fx3 import *
BAD = ("pre", E(-4509, "x")); E5 = ("pre", E(-1000, "x", 500))
PATHS["late"] = steps((0, 100), (385, 100), (385.2, 104.5), (410, 105))
for lab, act in (("400", BAD), ("5xx", E5)):
    for dur in (60, 240, 330, 600):
        fx = FX3(PATHS["late"], now=OPEN - 5 * MIN, end=CLOSE + 12 * MIN); fx.advance(OPEN + 350 * MIN - fx.now); a = OPEN + 355 * MIN
        fx.hook = lambda f, m, p, q: act if m == "GET" and a <= f.now < a + dur * 1000 and p.endswith("algoOrder") else None
        rig = Rig3(fx); why = rig.run(); b = rig.b1()
        print(f"等待進場時查單失敗 {lab} {dur:3d}s: last={b.get('last_result')} 成交筆數={len(fx.trades)} cum={b.get('cum_pnl', 0):.3f}/{fx.truth():.3f} 掛單={sum(x['st'] == 'NEW' for x in fx.algos.values())} 推播={[m[10:60] for _, m in rig.pushes if 'B1' in m][2:4]}", flush=True); rig.done()
fx = fresh3("L_close"); done = []
def hook(f, m, p, q):
    if f.pos["LONG"][0] and not done and f.now > OPEN + 372.5 * MIN: done.append(1); f.force_close("LONG", 1.0)
    return BAD if m == "GET" and p.endswith("/order") and f.now < OPEN + 375 * MIN else None
fx.hook = hook; rig = Rig3(fx); rig.run(); b = rig.b1()
print(f"進場後很快整筆消失 + 子單查不到: last={b.get('last_result')} n={b.get('n_closed')} cum={b.get('cum_pnl', 0):.3f}/{fx.truth():.3f} 推播={[m[10:75] for _, m in rig.pushes if 'B1' in m][2:]}"); rig.done()
