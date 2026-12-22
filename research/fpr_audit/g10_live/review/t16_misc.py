# -*- coding: utf-8 -*-
import sys, json
from datetime import date
import fxa as F, lib as L

D1, D2 = date(2026, 12, 22), date(2026, 12, 23)
T1, S1 = F.T_of(D1)
T2, S2 = F.T_of(D2)
HIST = F.make_hist(D1)
MIN = F.MIN


def stray(fx, ps="LONG", trig=30.0, qty=1.0, cid="manual-1"):
    fx.nid += 1
    fx.algos[fx.nid] = {"id": fx.nid, "cid": cid, "side": F.EXIT[ps], "ps": ps, "trig": trig, "qty": qty, "st": "NEW", "oid": "", "t": fx.now}


def dry():
    fx = F.FX(T1 - 16 * MIN, T2 + 10 * MIN, F.flat_path(45.0), HIST, equity=1000.0)
    stray(fx)
    rig = F.Rig(fx, guards={"soxl_avg_dry": True}, targets={D1.isoformat(): 0.5, D2.isoformat(): -0.3}, mem=True)
    r = rig.run()
    print(f"[dry a] {r} 寫入 {len(fx.writes)} 筆(應 0){fx.writes[:3]};外來條件單還在 = {len(fx.live_algos())};dry 推播 {len([1 for t, m in rig.pushes if 'dry(不送單)' in m])} 則;last_ok={rig.avg().get('last_ok')}")
    rig.done()
    fx = F.FX(T1 - 16 * MIN, T1 + 10 * MIN, F.flat_path(45.0), HIST, equity=1000.0)
    rig = F.Rig(fx, targets={D1.isoformat(): 0.5, D2.isoformat(): -0.3}, mem=True)
    r = rig.run()
    n0 = len(fx.writes)
    rig.guards["soxl_avg_dry"] = True
    fx.end = T2 + 10 * MIN
    r = rig.run()
    print(f"[dry b] {r} 切成 dry 之後的寫入 {len(fx.writes) - n0} 筆(應 0);部位 {fx.pos['LONG'][0]} 停損 {[(a['trig'], a['qty']) for a in fx.live_algos()]};"
          f"dry 推播 {[m.replace(chr(10), ' | ')[:150] for t, m in rig.pushes if 'dry(不送單)' in m][-1:]}")
    rig.done()


def off():
    fx = F.FX(T1 - 16 * MIN, T1 + 30 * MIN, F.flat_path(45.0), HIST, equity=1000.0)
    stray(fx)
    fx.pos["LONG"] = [1.0, 44.0]
    rig = F.Rig(fx, guards={"soxl_avg": False}, targets={D1.isoformat(): 0.5}, mem=True)
    r = rig.run()
    print(f"[off] {r} 寫入 {len(fx.writes)} 筆(應 0);狀態檔有沒有 avg 段 = {'avg' in rig.state()};推播 {[m[:70] for t, m in rig.pushes if 'SOXL' in m or '對帳' in m]}")
    rig.done()


def sweep():
    fx = F.FX(T1 - 16 * MIN, T1 + 20 * MIN, F.flat_path(45.0), HIST, equity=1000.0)
    rig = F.Rig(fx, targets={D1.isoformat(): 0.5}, mem=True)
    added = []

    def hook(f, m, pth, p):
        if f.now > T1 + 5 * MIN and not added:
            added.append(1)
            stray(f, "LONG", 30.0, 1.0, "manual-1")
            stray(f, "SHORT", 60.0, 1.0, "")
    fx.hook = hook
    r = rig.run()
    print(f"[sweep] {r} 撤單 {[(F.hhmm(t), k) for t, k in F.cancels(fx)]};剩下的條件單 {[(a['cid'][:6], a['trig'], a['qty']) for a in fx.live_algos()]}(應該只剩自己的停損 36.0)")
    rig.done()


def forced():
    for frac, word in ((1.0, "全部"), (0.4, "40%")):
        done = []

        def hook(f, m, pth, p, frac=frac):
            if f.now > T1 + 10 * MIN and not done:
                done.append(f.now)
                f.force_close("LONG", frac)
        fx = F.FX(T1 - 16 * MIN, T1 + 30 * MIN, F.flat_path(45.0), HIST, equity=1000.0, hook=hook)
        rig = F.Rig(fx, targets={D1.isoformat(): 0.5}, mem=True)
        r = rig.run()
        av = rig.avg()
        hp = [(F.hhmm(t), m.replace(chr(10), " ")[:70]) for t, m in rig.pushes if "停機:" in m]
        print(f"[forced {word}] {r} 交易所端平倉 @{F.hhmm(done[0])};停機 {hp[:1]};之後的平倉單 {[(F.hhmm(t), k['quantity']) for t, k in F.closes(fx)]};結束時部位 {fx.pos['LONG'][0]} 掛單 {len(fx.live_algos())} halt={(av.get('halt') or {}).get('reason')}")
        rig.done()


if __name__ == "__main__":
    for k in sys.argv[1:]:
        {"dry": dry, "off": off, "sweep": sweep, "forced": forced}[k]()
