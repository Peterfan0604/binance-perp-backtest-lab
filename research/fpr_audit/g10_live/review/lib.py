# -*- coding: utf-8 -*-
import json, math, os
from datetime import datetime, timezone
import numpy as np
import fxa as F

MIN = F.MIN


def rw_path(t0, minutes, px0=45.0, vol_min=0.0005, seed=0, jumps=()):
    rng = np.random.RandomState(seed)
    r = rng.standard_normal(minutes) * vol_min
    for i, x in jumps:
        if 0 <= i < minutes:
            r[int(i)] += x
    p = np.r_[px0, px0 * np.exp(np.cumsum(r))]
    return F.minute_path(t0, p), p


def exp_want(cur, w, E, P, step=0.01, floor=5.0):
    h = (cur["LONG"] - cur["SHORT"]) * P / E
    mv = (w == 0 and h != 0) or w * h < 0 or abs(w - h) > 0.25 * max(abs(w), abs(h), 1e-12)
    want = dict(cur)
    if not mv:
        return want, False
    tgt = "LONG" if w > 0 else "SHORT" if w < 0 else None
    for s in F.SIDES:
        if s != tgt:
            want[s] = 0.0
    if tgt is None:
        return want, True
    need, have = abs(w) * E, cur[tgt] * P
    if need > have:
        add = need - have
        least = round(math.ceil(5.1 / P / step - 1e-9) * step, 8)
        if add >= floor:
            q = round(math.floor(add / P / step + 1e-9) * step, 8)
            if q * P < floor:
                q = least
        elif add >= floor / 2:
            q = least
        else:
            q = 0.0
        want[tgt] = round(cur[tgt] + q, 8)
    else:
        want[tgt] = min(cur[tgt], round(math.floor(need / P / step + 1e-9) * step, 8))
    return want, True


def ev_ms(e):
    return int(datetime.fromisoformat(e["ts"].replace("Z", "+00:00")).timestamp() * 1000)


def pos_at(fx, t):
    L = S = 0.0
    for at, l, s, px, eq in fx.series:
        if at > t:
            break
        L, S = l, s
    return {"LONG": L, "SHORT": S}


def exposure(rig, fx, strict=True, tol=1e-6):
    bad, info = [], []
    decs = rig.events("avg_decision")
    done = {e["date"]: e for e in rig.events("avg_done")}
    for i, d in enumerate(decs):
        t0 = ev_ms(d)
        t1 = ev_ms(decs[i + 1]) if i + 1 < len(decs) else fx.now + 1
        cur = pos_at(fx, t0 - 1001)
        want, mv = exp_want(cur, d["w"], d["E"], d["P"], fx.step, max(5.0, fx.min_notional))
        allow = {s: max(cur[s], want[s]) for s in F.SIDES}
        peak = {s: 0.0 for s in F.SIDES}
        for at, l, s_, px, eq in fx.series:
            if t0 - 1000 <= at < t1:
                peak["LONG"], peak["SHORT"] = max(peak["LONG"], l), max(peak["SHORT"], s_)
        for s in F.SIDES:
            if peak[s] > allow[s] + tol:
                bad.append(f"(a) {d['date']} {s} 部位最高 {peak[s]:g} > 允許 {allow[s]:g}(決策前 {cur[s]:g}、目標 w={d['w']:+.4f} E={d['E']:.2f} P={d['P']:.2f} → want {want[s]:g})")
        end = pos_at(fx, t1 - 1001) if i + 1 < len(decs) else {s: fx.pos[s][0] for s in F.SIDES}
        dn = done.get(d["date"])
        clean = bool(dn) and not dn.get("no_add") and not dn.get("no_cut")
        if strict and clean and any(abs(end[s] - want[s]) > tol for s in F.SIDES):
            bad.append(f"{d['date']} 計畫做完但部位 {end} != 驗收員算的 {want}(決策前 {cur},w={d['w']:+.4f})")
        if any(abs(float(d["want"][s]) - want[s]) > tol for s in F.SIDES):
            bad.append(f"{d['date']} 模組的 want {d['want']} != 驗收員算的 {want}(決策前交易所部位 {cur},w={d['w']:+.4f} E={d['E']:.2f} P={d['P']:.2f})")
        info.append((d["date"], F.hhmm(t0), round(d["w"], 4), cur, want, end, "done" if dn else "NOT-DONE", (dn or {}).get("no_add"), (dn or {}).get("no_cut")))
    return bad, info


def basics(rig, fx, reason, naked_ms=None, expect=("Stop",)):
    bad = []
    if not any(reason.startswith(x) for x in expect):
        bad.append(f"(e) 程序結束:{reason}")
    if fx.bad_params:
        bad.append(f"送出的參數不合格 {fx.bad_params[:2]}")
    by = {}
    for o in fx.orders.values():
        by.setdefault(o["clientOrderId"], []).append(o["orderId"])
    dup = {c: v for c, v in by.items() if len(v) > 1 and not c.startswith("x")}
    if dup:
        bad.append(f"(c) 同一單號被收下兩次 {dup}")
    if fx.both_max > 1e-9:
        bad.append(f"兩側同時有部位(最多 {fx.both_max:g})")
    if naked_ms is not None and fx.naked_max > naked_ms:
        bad.append(f"(b) 該有停損而沒有:最長 {fx.naked_max / 1000:.0f} 秒(到 {F.hhmm(fx.naked_at)})")
    return bad


def stop_sanity(fx, risk=1.0, lo=0.6, hi=1.6):
    bad = []
    for t, ps, side, trig, q, px, eq, pos in fx.stoplog:
        if side != F.EXIT[ps]:
            bad.append(f"停損方向錯 {F.hhmm(t)} {ps} {side}")
        if (ps == "LONG" and trig >= px) or (ps == "SHORT" and trig <= px):
            bad.append(f"停損價在錯的一邊 {F.hhmm(t)} {ps} trig {trig} px {px}")
        if q > pos + 1e-9:
            bad.append(f"停損數量 {q} > 當下部位 {pos}({F.hhmm(t)})")
        loss = q * abs(px - trig) / eq
        if not lo * 0.10 * risk <= loss <= hi * 0.10 * risk:
            bad.append(f"停損打到時的虧損 {loss:.3f} 權益,不像上限 {0.10 * risk:.2f}({F.hhmm(t)} {ps} trig {trig} px {px:.2f} q {q} eq {eq:.1f})")
    return bad


def residual(fx):
    live = fx.live_algos()
    flat = all(fx.pos[s][0] <= 1e-9 for s in F.SIDES)
    return [f"(d) 空手但還有 {len(live)} 張條件單"] if flat and live else []


def show(rig, fx, n=60, pushes=True):
    for t, m, p, k in fx.writes[-n:]:
        kk = {a: b for a, b in k.items() if a in ("side", "quantity", "positionSide", "triggerPrice", "algoId", "leverage", "newClientOrderId", "clientAlgoId")}
        print("  ", F.hhmm(t), m, p.replace("/fapi/v1/", ""), kk)
    if pushes:
        for t, m in rig.pushes[-n:]:
            print("  ", F.hhmm(t), "PUSH", m.replace("\n", " | ")[:260])
