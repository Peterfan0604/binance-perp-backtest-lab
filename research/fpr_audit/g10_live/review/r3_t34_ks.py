# -*- coding: utf-8 -*-
import sys, json
from datetime import date
import fxa as F, lib as L
import r2_t24_ks as K

D = [date(2026, 12, 22), date(2026, 12, 23), date(2026, 12, 24)]
TS = [F.T_of(d) for d in D]
T1 = TS[0][0]
MIN = F.MIN
utc0 = F.B._utc_ms(D[1])


def run(name, pts, hook=None, end=None, guards=None):
    fx = F.FX(T1 - 16 * MIN, end or (utc0 + 400 * MIN), K.lin(pts), K.HIST, equity=1000.0, hook=hook)
    rig = F.Rig(fx, guards=guards or {}, targets={d.isoformat(): 0.8 for d in D}, mem=True)
    r = rig.run()
    av = rig.avg()
    ks = [L.ev_ms(e) for e in rig.events("kill_switch")]
    cl = [t for t, k in F.closes(fx)]
    ev = [(e["type"].replace("avg_", ""), e.get("reason") or "", F.hhmm(L.ev_ms(e))[6:]) for e in rig.events("kill_switch", "avg_halt", "avg_flat", "avg_ks_unconfirmed")][:6]
    lag = (cl[0] - ks[0]) / 1000 if ks and cl else None
    rq = [v for k, v in fx.req_all.items() if ks and k >= ks[0] // MIN + 1]
    print(f"   {name}: 斷路器事件 → 第一張平倉單 {lag} 秒;事件 {ev};結束:交易所 {fx.pos['LONG'][0]}、掛單 {len(fx.live_algos())}、halt={(av.get('halt') or {}).get('reason')}、"
          f"權益 {fx.equity():.1f}(日始約 {av and rig.state().get('day_start_equity')});之後每分鐘請求 最多 {max(rq or [0])} / 平均 {sum(rq) / max(1, len(rq)):.1f} | {r}", flush=True)
    rig.done()


which = sys.argv[1] if len(sys.argv) > 1 else "a"
up = [(T1 - 20 * MIN, 45.0), (T1 + 30 * MIN, 45.0), (utc0 - 10 * MIN, 47.0), (utc0 + 60 * MIN, 47.0)]
if which == "a":
    for word, t_dn, px in (("慢慢跌(2 小時跌到 40.6)", 180, 40.6), ("快跌(2 分鐘跌到 40.6)", 62, 40.6), ("快跌到離停損 2%(40.1)", 62, 40.1)):
        run("a " + word, up + [(utc0 + t_dn * MIN, px), (utc0 + 2000 * MIN, px)])
elif which == "b":
    for word, tail in (("跳了之後 10 秒內彈回 41.5、之後不再跌", [(utc0 + 2000 * MIN, 41.5)]),
                       ("彈回 41.5,30 分鐘後又跌到 40.8", [(utc0 + 150 * MIN, 41.5), (utc0 + 152 * MIN, 40.8), (utc0 + 2000 * MIN, 40.8)])):
        run("b " + word, up + [(utc0 + 120 * MIN, 41.3), (utc0 + 121 * MIN, 41.05), (utc0 + 121 * MIN + 70_000, 41.05), (utc0 + 121 * MIN + 80_000, 41.5)] + tail)
elif which == "c":
    for word, act in (("逾時", lambda: ("pre", TimeoutError("timed out"))), ("-2015", lambda: ("pre", (401, json.dumps({"code": -2015, "msg": "Invalid API-key, IP, or permissions for action"}))))):
        st = {"n": 0}

        def hook(f, m, pth, p, st=st, act=act):
            if pth == "/fapi/v2/account" and f.now >= utc0 + 60 * MIN:
                e = f.equity()
                if st["n"] or e <= 1035.14 * 0.9:
                    st["n"] += 1
                    if st["n"] > 1:
                        return act()
        run(f"c 斷路器跳了之後帳戶端點一直{word}(3 小時)", up + [(utc0 + 180 * MIN, 40.6), (utc0 + 2000 * MIN, 40.6)], hook=hook, end=utc0 + 400 * MIN)
elif which == "d":
    st = {"n": 0}

    def hook(f, m, pth, p, st=st):
        if pth == "/fapi/v2/account" and f.now >= T1 + 60 * MIN and st["n"] == 0:
            st["n"] = 1
            return ("ret", {})
    run("d 假斷路器(帳戶端點回空物件一次)之後 3 小時", [(T1 - 20 * MIN, 45.0), (T1 + 2000 * MIN, 45.0)], hook=hook, end=T1 + 240 * MIN)
