# -*- coding: utf-8 -*-
import sys, json
from datetime import date, timedelta
import fxa as F, lib as L

DAYS = [date(2026, 12, 22), date(2026, 12, 23), date(2026, 12, 24), date(2026, 12, 28), date(2026, 12, 29), date(2026, 12, 30), date(2026, 12, 31)]
HIST = F.make_hist(DAYS[0])


def run(tg, min_on_close=False, path=None, guards=None, end_extra=30, flag_off_after=None, verbose=False, equity=26.0):
    ds = sorted(tg)
    T0, _ = F.T_of(date.fromisoformat(ds[0]))
    T9, _ = F.T_of(date.fromisoformat(ds[-1]))
    start, end = T0 - 16 * F.MIN, T9 + end_extra * F.MIN
    fx = F.FX(start, end, path or F.flat_path(45.0), HIST, equity=equity)
    fx.min_on_close = min_on_close
    rig = F.Rig(fx, targets=tg, guards=guards, mem=True)
    r = rig.run()
    if flag_off_after:
        rig.guards["soxl_avg"] = False
        fx.end = end + flag_off_after * F.MIN
        r = rig.run()
    bad = L.basics(rig, fx, r, naked_ms=300_000) + L.residual(fx)
    b2, info = L.exposure(rig, fx, strict=False)
    return rig, fx, r, bad + b2, info


def seq():
    tg = dict(zip([d.isoformat() for d in DAYS], [0.05, 0.15, 0.25, 0.10, 0.30, -0.15, 0.0]))
    for moc in (False, True):
        rig, fx, r, bad, info = run(tg, min_on_close=moc)
        print(f"== 減倉 / 平倉{'也' if moc else '不'}受最低 5 USDT 限制(交易所行為未知,兩種都測)| {r}")
        for row in info:
            d, hh, w, cur, want, end, st, na, nc = row
            dn = [e for e in rig.events("avg_done") if e["date"] == d]
            note = (dn[0].get("note") if dn else None)
            print(f"   {d} 目標 {w:+.2f}(= {abs(w) * 26:.2f} USDT)決策前 {cur['LONG']:g}/{cur['SHORT']:g} → 驗收員算 {want['LONG']:g}/{want['SHORT']:g};實際 {end['LONG']:g}/{end['SHORT']:g}"
                  f"(名目 {(end['LONG'] + end['SHORT']) * 45:.2f} USDT = {(end['LONG'] + end['SHORT']) * 45 / 26:.0%} 權益){st} note={note} no_add={na} no_cut={nc}")
        print("   停損:", [(F.hhmm(t), ps, trig, q) for t, ps, side, trig, q, px, eq, pos in fx.stoplog])
        print("   違規:", bad or "無", "| 推播(備註 / 警告):", [m.replace("\n", " | ")[-90:] for t, m in rig.pushes if "備註" in m or "⚠️" in m][:6])
        rig.done()


def close4164():
    tg = dict(zip([d.isoformat() for d in DAYS[:4]], [0.15, 0.0, 0.0, 0.0]))
    T0, _ = F.T_of(DAYS[0])
    p = lambda t: 45.0 if t < T0 + 60 * F.MIN else 40.0
    rig, fx, r, bad, info = run(tg, min_on_close=True, path=p)
    print(f"== close4164 | {r} | 最後部位 {fx.pos['LONG'][0]}(名目 {fx.pos['LONG'][0] * fx.px:.2f})停損 {[(a['trig'], a['qty']) for a in fx.live_algos()]} halt={(rig.avg().get('halt') or {}).get('code')} closing={rig.avg().get('closing')}")
    for row in info:
        print("   ", row[0], "w", row[2], "→", row[5], row[6], "no_cut", row[8])
    print("   平倉單次數:", len([1 for t, m, p_, k in fx.writes if p_ == "/fapi/v1/order"]), "| 被 -4164 的平倉嘗試(含被拒):看推播", [m.replace("\n", " | ")[-80:] for t, m in rig.pushes if "沒有減到" in m or "4164" in m][:4])
    print("   違規:", bad or "無")
    rig.done()


def flat4164():
    tg = {DAYS[0].isoformat(): 0.15}
    T0, _ = F.T_of(DAYS[0])
    p = lambda t: 45.0 if t < T0 + 20 * F.MIN else 40.0
    rig, fx, r, bad, info = run(tg, min_on_close=True, path=p, flag_off_after=180)
    n_req = len([1 for t, m, p_, k in fx.writes if p_ == "/fapi/v1/order" and t > T0 + 30 * F.MIN])
    posts = [t for t, m, p_, k in fx.writes]
    av = rig.avg()
    print(f"== flat4164(關旗標後 180 分鐘)| {r} | 部位 {fx.pos['LONG'][0]} 停損 {[(a['trig'], a['qty']) for a in fx.live_algos()]} closing={av.get('closing')} halt={av.get('halt')}")
    print(f"   關旗標後送出的平倉單(交易所有收到請求的){n_req} 張;狀態檔裡的單 {len(av.get('orders') or {})} 張;推播 {len([1 for t, m in rig.pushes if '平倉單被拒' in m])} 次:{[m[-70:] for t, m in rig.pushes if '平倉單被拒' in m][:1]}")
    print("   違規:", bad or "無")
    rig.done()


def open4164():
    tg = {DAYS[0].isoformat(): 0.15, DAYS[1].isoformat(): 0.15}

    def hook(fx, m, pth, p):
        if m == "POST" and pth == "/fapi/v1/order" and fx.now < F.T_of(DAYS[0])[0] + 5 * F.MIN:
            return ("pre", (400, json.dumps({"code": -4164, "msg": "Order's notional must be no smaller than 5 (unless you choose reduce only)."})))
    T0, _ = F.T_of(DAYS[0]); T9, _ = F.T_of(DAYS[1])
    fx = F.FX(T0 - 16 * F.MIN, T9 + 20 * F.MIN, F.flat_path(45.0), HIST, equity=26.0, hook=hook)
    rig = F.Rig(fx, targets=tg, mem=True)
    r = rig.run()
    dn = rig.events("avg_done")
    print(f"== open4164 | {r} | " + " ; ".join(f"{e['date']} no_add={e.get('no_add')} after={e.get('book', {}).get('LONG', {}).get('qty')}" for e in dn), "| 最後部位", fx.pos["LONG"][0])
    rig.done()


if __name__ == "__main__":
    for k in sys.argv[1:]:
        {"seq": seq, "close4164": close4164, "flat4164": flat4164, "open4164": open4164}[k]()
