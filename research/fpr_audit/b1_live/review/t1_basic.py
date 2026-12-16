# -*- coding: utf-8 -*-
from fx import *


def show(name, fx, rig, why):
    b = rig.b1()
    c = (b.get("closed") or [{}])[-1]
    print(f"== {name}: end={why} last={b.get('last_result')} day={'None' if not b.get('day') else 'OPEN'} pos={fx.pos} algos={sum(a['st'] == 'NEW' for a in fx.algos.values())}"
          f" maxpos={fx.maxpos} naked_max={fx.naked_max / 1000:.0f}s cum={b.get('cum_pnl', 0):.6f} truth={fx.truth():.6f} src={c.get('src')} final={c.get('final')} bad_params={fx.bad_params[:2]}"
          f" max_w/min={max(fx.weights.values())} orders/10s={max(fx.order_count.values(), default=0)} http={fx.n_http}")


for name, p in {
    "做多收盤": steps((0, 100), (30, 100), (31, 104.5), (390, 108)),
    "做空停損": steps((0, 100), (30, 100), (31, 95.5), (60, 95), (70, 104.6), (390, 101)),
    "沒碰到": steps((0, 100), (390, 101)),
    "一分鐘內兩邊都碰到": steps((0, 100), (30, 100), (30.02, 104.6), (30.1, 95.0), (390, 97)),
}.items():
    fx = FX(p); rig = Rig(fx); why = rig.run(); show(name, fx, rig, why)
    if name == "做多收盤":
        for t, m, path, k in fx.reqs:
            if m != "GET":
                print("   ", round((t - OPEN) / 1000, 1), m, path, k)
        print("    推播:", [m for _, m in rig.pushes])
        cl = [t for t, m, path, k in fx.reqs if m == "POST" and path.endswith("/order")]
        print("    平倉送單在收盤後 ms:", [t - CLOSE for t in cl])
    rig.done()
