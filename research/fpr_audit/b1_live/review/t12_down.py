# -*- coding: utf-8 -*-
from t2_sweep import *
D = 86_400_000
def go(name, stop_at, down, keep=True):
    fx = fresh("L_close"); fx.end = stop_at; rig = Rig(fx); rig.run()
    p0 = dict(LONG=fx.pos["LONG"][0], SHORT=fx.pos["SHORT"][0])
    fx.end = 10 ** 15; fx.advance(down) if down <= D else (fx.advance(60_000), setattr(fx, "now", fx.now + down), fx.advance(1000))
    if not keep: os.remove(rig.state_path)
    t = fx.now; fx.end = fx.now + 26 * 3_600_000; n0 = len(rig.pushes)
    why = rig.run(); b = rig.b1(); last = [x["time"] for x in fx.trades if x["time"] >= t]
    c = (b.get("closed") or [{}])[-1]
    print(f"[{name}] 停機前部位={p0} end={why[:70]} last={b.get('last_result')} day={'OPEN' if b.get('day') else None} 部位={fx.pos['LONG'][0]}/{fx.pos['SHORT'][0]} 掛單={sum(a['st']=='NEW' for a in fx.algos.values())}"
          f" 重啟後幾秒平倉={[round((x-t)/1000,1) for x in last]} cum={b.get('cum_pnl', 0):.4f}/{fx.truth():.4f} src={c.get('src')} final={c.get('final')} n={b.get('n_closed')} bad={fx.bad_params[:1]}", flush=True)
    for tt, m in rig.pushes[n0:]:
        if "B1" in m and ("⚠️" in m or "對帳" in m or "估" in m): print("     push", m[:150])
    rig.done()
H = CLOSE - 8 * MIN
go("持倉中停機 20 分(跨收盤)", H, 20 * MIN)
go("持倉中停機 1 天", H, D)
go("持倉中停機 8 天", H, 8 * D)
go("持倉中停機 1 天 + 狀態檔遺失", H, D, False)
go("持倉中停機 8 天 + 狀態檔遺失", H, 8 * D, False)
go("平倉後 20 秒停機 1 天(未對帳)", CLOSE + 20_000, D)
go("平倉後 20 秒停機 8 天(未對帳)", CLOSE + 20_000, 8 * D)
