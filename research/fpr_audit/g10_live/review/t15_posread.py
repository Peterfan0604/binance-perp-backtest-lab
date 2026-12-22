# -*- coding: utf-8 -*-
import sys, json
from datetime import date
import fxa as F, lib as L

D1 = date(2026, 12, 22)
T1, S1 = F.T_of(D1)
HIST = F.make_hist(D1)
MIN = F.MIN


def nulls(o):
    return [{k: (None if k in ("positionSide", "positionAmt") else v) for k, v in r.items()} for r in o]


def noside(o):
    return [{k: v for k, v in r.items() if k != "positionSide"} for r in o]


def run(name, lag=0, edit=None, t_from=None, dur=30, act=None):
    t_from = t_from if t_from is not None else T1 + 10 * MIN
    end = max(T1 + 60 * MIN, t_from + (dur + 15) * MIN)

    def hook(fx, m, pth, p):
        if pth == "/fapi/v2/positionRisk" and t_from <= fx.now <= t_from + dur * MIN:
            if edit:
                return ("edit", edit)
            if act:
                return act()
    fx = F.FX(T1 - 16 * MIN, end, F.flat_path(45.0), HIST, equity=1000.0, hook=hook)
    if lag:
        fx.lag["pos"] = lambda f: lag * 1000 if f.now >= T1 - 30_000 else 0
    rig = F.Rig(fx, targets={D1.isoformat(): 0.5}, mem=True)
    r = rig.run()
    av = rig.avg()
    canc = [(F.hhmm(t)) for t, k in F.cancels(fx)]
    halt_push = [(F.hhmm(t), m.replace("\n", " ")[:60]) for t, m in rig.pushes if "停機:" in m]
    real_at_halt = None
    for t, m in rig.pushes:
        if "停機:" in m:
            real_at_halt = L.pos_at(fx, t)
            break
    print(f"{'!!' if fx.naked_max > 300_000 else '  '} {name}: 無停損最長 {fx.naked_max / 1000:.0f}s;撤停損 {canc[:2]};停機推播 {halt_push[:1]};推播當下交易所實際部位 {real_at_halt};"
          f"結束時部位 {fx.pos['LONG'][0]}、掛單 {len(fx.live_algos())}、halt={(av.get('halt') or {}).get('reason')} | {r}", flush=True)
    rig.done()


if __name__ == "__main__":
    for lag in (20, 45, 60, 120, 300, 600):
        run(f"(a) 開倉後部位讀數落後 {lag}s", lag=lag)
    for dur in (2, 10, 30):
        run(f"(b) 持倉中 positionRisk 的列沒有 positionSide,持續 {dur} 分鐘", edit=noside, dur=dur)
    run("(b) 持倉中 positionSide / positionAmt 是 null,持續 10 分鐘", edit=nulls, dur=10)
    run("(c) 對照:回空清單 10 分鐘", act=lambda: ("ret", []), dur=10)
    run("(c) 對照:逾時 10 分鐘", act=lambda: ("pre", TimeoutError("timed out")), dur=10)
    run("(c) 對照:部位真的被交易所平掉(強平)", dur=0)
