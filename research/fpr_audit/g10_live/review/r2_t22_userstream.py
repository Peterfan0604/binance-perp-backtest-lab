# -*- coding: utf-8 -*-
import sys, json, time, queue, threading
from datetime import date
import fxa as F, lib as L
import pt_userstream as US
import websocket

D = [date(2026, 12, 22), date(2026, 12, 23), date(2026, 12, 24), date(2026, 12, 28)]
TS = [F.T_of(d) for d in D]
T1 = TS[0][0]
HIST = F.make_hist(D[0])
MIN = F.MIN
PROD = {"userstream": True, "kline_source": "ws", "live_equity_refresh": True, "reserve_untracked_symbols": True, "reserved_symbols": []}
REAL_CONNECT, REAL_INIT, REAL_START, REAL_KA = websocket.create_connection, US.UserStream.__init__, US.UserStream.start, US.UserStream.maybe_keepalive
INST, Q, CONN = [], queue.Queue(), {"mode": "ok", "n": 0}


class FakeWS:
    def settimeout(self, t):
        pass

    def recv(self):
        try:
            return Q.get(timeout=0.02)
        except queue.Empty:
            raise websocket.WebSocketTimeoutException("idle")

    def ping(self):
        pass

    def close(self):
        pass


def fake_connect(url, timeout=None):
    CONN["n"] += 1
    assert url.startswith("wss://fstream.binance.com/ws/fakekey"), url
    if CONN["mode"] != "ok":
        raise OSError("[Errno 11001] getaddrinfo failed(離線)")
    return FakeWS()


def install(rig):
    websocket.create_connection = fake_connect

    def init(self, bx, emit, **kw):
        REAL_INIT(self, bx, emit, **kw)
        INST.append(self)

    def start(self):
        k = REAL_START(self)
        self._last_keepalive = rig.clock.time()
        return k
    US.UserStream.__init__, US.UserStream.start = init, start
    US.UserStream.maybe_keepalive = lambda self, every_s=1800, now=None: REAL_KA(self, every_s, rig.clock.time())


def feed(raw):
    if not INST or CONN["mode"] != "ok":
        return
    inst = INST[-1]
    n0 = len(inst.events)
    Q.put(json.dumps(raw))
    t0 = time.time()
    while len(inst.events) <= n0 and time.time() - t0 < 2.0:
        time.sleep(0.002)


def scenario(us, guards=None, restarts=(), hook=None, end=None, tg=None, pathf=None, conn="ok", mismatch=False):
    del INST[:]
    CONN.update(mode=conn, n=0)
    while not Q.empty():
        Q.get()
    end = end or TS[2][0] + 200 * MIN
    t_up = TS[2][0] + 60 * MIN

    def path(t):
        return 45.0 if t < t_up else min(60.0, 45.0 + (t - t_up) / (20 * MIN) * 15.0)
    fx = F.FX(T1 - 16 * MIN, end, pathf or path, HIST, equity=1000.0, hook=hook)
    g = {**(PROD if us else {"userstream": False, "kline_source": "rest", "reserve_untracked_symbols": True, "reserved_symbols": []}), **(guards or {})}
    rig = F.Rig(fx, guards=g, targets=tg or {D[0].isoformat(): 0.5, D[1].isoformat(): -0.5, D[2].isoformat(): -0.8}, mem=True)
    if us:
        install(rig)
        fx.us_sink = feed
    cuts = sorted(restarts) + [end]
    for c in cuts:
        fx.end = c
        r = rig.run()
        if mismatch and c != end:
            st = rig.state()
            for s in F.SIDES:
                if st["avg"]["book"][s]["qty"] > 0:
                    st["avg"]["book"][s]["qty"] = round(st["avg"]["book"][s]["qty"] - 3.0, 2)
            rig.mem_state[rig.state_path] = json.dumps(st)
    for i in INST:
        i.stop()
    websocket.create_connection, US.UserStream.__init__, US.UserStream.start, US.UserStream.maybe_keepalive = REAL_CONNECT, REAL_INIT, REAL_START, REAL_KA
    return fx, rig, r


class _W(tuple):
    def __eq__(self, o):
        return tuple(self[1:]) == tuple(o[1:]) and abs(self[0] - o[0]) <= 3

    def __ne__(self, o):
        return not self.__eq__(o)
    __hash__ = tuple.__hash__


def writes_key(fx):
    return [_W((round(t / 1000), m, p, k.get("side"), k.get("positionSide"), k.get("quantity"), k.get("triggerPrice"))) for t, m, p, k in fx.writes if "listenKey" not in p]


def report(name, fx, rig, r):
    st = rig.state()
    ev = rig.events()
    n_us = sum(1 for e in ev if e["type"] == "userstream_event")
    soxl_stop_fill = sum(1 for e in ev if e["type"] == "userstream_event" and e.get("symbol") == F.S and e.get("order_type") == "STOP_MARKET" and e.get("status") == "FILLED")
    other = {}
    for e in ev:
        if e["type"].startswith(("userstream", "wsk", "reserved", "startup_reconcile", "orphan", "adopt", "ks_", "cleanup")):
            other[e["type"]] = other.get(e["type"], 0) + 1
    rec = [e for e in ev if e["type"] == "startup_reconcile"]
    bad_rec = [{k: e[k] for k in ("untracked_positions", "orphan_algos", "qty_mismatch")} for e in rec if not e.get("clean")]
    pushes = [m.replace("\n", " ")[:90] for t, m in rig.pushes if any(k in m for k in ("保留", "對帳", "userstream", "WS K", "清理", "未追蹤"))]
    av = st.get("avg") or {}
    print(f"[{name}] end={r} st['pos']={st.get('pos')} 交易所 {fx.pos['LONG'][0]}/{fx.pos['SHORT'][0]} 掛單 {len(fx.live_algos())} halt={(av.get('halt') or {}).get('reason')} last_ok={av.get('last_ok')}"
          f" userstream 事件 {n_us}(SOXL 停損成交 {soxl_stop_fill})連線 {CONN['n']} 次 listenKey {fx.listen_keys} 把;主程式事件 {other};對帳不乾淨 {bad_rec};推播 {pushes}", flush=True)


def same():
    a = scenario(False)
    b = scenario(True)
    report("userstream 關", *a)
    report("userstream 開(正式帳戶設定)", *b)
    wa, wb = writes_key(a[0]), writes_key(b[0])
    print("  寫入筆數", len(wa), len(wb), "→ 完全相同" if wa == wb else "→ 不同!!")
    if wa != wb:
        for x, y in zip(wa, wb):
            if x != y:
                print("    ", x, "|", y)
                break
    for k in ("book", "halt", "last_ok", "stop"):
        va, vb = a[1].avg().get(k), b[1].avg().get(k)
        if k == "halt":
            va, vb = (va or {}).get("reason"), (vb or {}).get("reason")
        if k == "stop":
            va, vb = {s: (g or {}).get("px") for s, g in va.items()}, {s: (g or {}).get("px") for s, g in vb.items()}
        print(f"  avg.{k}: {'相同' if va == vb else '不同!! ' + str((va, vb))}")
    a[1].done(); b[1].done()


def restart():
    rs = [T1 + 30 * MIN, TS[1][0] - 5 * MIN, TS[1][0] + 400 * MIN, TS[2][0] + 30 * MIN]
    a = scenario(False, restarts=rs)
    b = scenario(True, restarts=rs)
    report("重啟 4 次、userstream 關", *a)
    report("重啟 4 次、userstream 開", *b)
    print("  寫入", "完全相同" if writes_key(a[0]) == writes_key(b[0]) else "不同!!", len(writes_key(a[0])), len(writes_key(b[0])))
    a[1].done(); b[1].done()
    tg = {D[0].isoformat(): 0.5, D[1].isoformat(): 0.8, D[2].isoformat(): 0.8}
    c = scenario(True, restarts=[T1 + 30 * MIN], tg=tg, end=TS[1][0] + 30 * MIN, mismatch=True, pathf=F.flat_path(45.0))
    report("帳上少記 3 張時重啟(保留清單開)", *c)
    dn = c[1].events("avg_done")
    print("  第 2 天:", [(e["date"], e.get("no_add"), e.get("book", {}).get("LONG", {}).get("qty")) for e in dn], "改帳", [(e.get("gap"), e.get("how")) for e in c[1].events("avg_position_fix")],
          "保留事件", [e.get("sides") for e in c[1].events("reserved_symbols")])
    c[1].done()


def offline():
    a = scenario(False)
    b = scenario(True, conn="down")
    report("WebSocket 連不上", *b)
    print("  和 userstream 關比:寫入", "完全相同" if writes_key(a[0]) == writes_key(b[0]) else "不同!!")

    def hook(f, m, pth, p):
        if pth == "/fapi/v1/listenKey":
            return ("pre", (401, json.dumps({"code": -2015, "msg": "Invalid API-key, IP, or permissions for action"})))
    c = scenario(True, hook=hook)
    report("listenKey 取不到(-2015)", *c)
    print("  和 userstream 關比:寫入", "完全相同" if writes_key(a[0]) == writes_key(c[0]) else "不同!!")
    a[1].done(); b[1].done(); c[1].done()


def keepalive():
    a = scenario(False)
    for name, err in (("-1125", (400, json.dumps({"code": -1125, "msg": "This listenKey does not exist."}))), ("-2015", (401, json.dumps({"code": -2015, "msg": "Invalid API-key"}))),
                      ("418", (418, json.dumps({"code": -1003, "msg": "Way too many requests; IP banned"}))), ("逾時", TimeoutError("timed out"))):
        def hook(f, m, pth, p, err=err):
            if pth == "/fapi/v1/listenKey" and m == "PUT":
                return ("pre", err)
        b = scenario(True, hook=hook)
        report(f"keepalive 一直 {name}", *b)
        same_w = writes_key(a[0]) == writes_key(b[0])
        print("  和 userstream 關比:寫入", "完全相同" if same_w else f"不同({len(writes_key(a[0]))} vs {len(writes_key(b[0]))});無停損最長 {b[0].naked_max / 1000:.0f}s",
              "| keepalive 事件", sum(1 for e in b[1].events() if e["type"].startswith("userstream_keepalive")), "gate 事件", sum(1 for e in b[1].events() if e["type"].startswith("rate_gate")))
        b[1].done()
    a[1].done()


def direct():
    fed = []

    def hook(f, m, pth, p):
        if f.now > T1 + 30 * MIN and not fed:
            fed.append(1)
            for raw in ({"e": "ORDER_TRADE_UPDATE", "E": f.now, "o": {"s": F.S, "c": "autoclose-123", "S": "SELL", "o": "STOP_MARKET", "x": "TRADE", "X": "FILLED", "ps": "LONG", "z": "11.11", "ap": "30", "rp": "-160"}},
                        {"e": "ORDER_TRADE_UPDATE", "E": f.now, "o": {"s": F.S, "c": "adl_autoclose", "S": "SELL", "o": "LIMIT", "x": "TRADE", "X": "FILLED", "ps": "LONG", "z": "11.11", "ap": "30"}},
                        {"e": "ACCOUNT_UPDATE", "E": f.now, "a": {"m": "ADL", "P": [{"s": F.S, "ps": "LONG", "pa": "0", "ep": "0"}, {"s": F.S, "ps": "SHORT", "pa": "0", "ep": "0"}]}},
                        {"e": "ORDER_TRADE_UPDATE", "E": f.now, "o": {"s": F.S, "c": None, "S": None, "o": "STOP_MARKET", "X": "FILLED", "ps": None, "z": "abc"}},
                        {"e": "ACCOUNT_UPDATE", "E": f.now, "a": None}, {"e": "listenKeyExpired", "E": f.now}):
                feed(raw)
    a = scenario(False, end=T1 + 90 * MIN)
    b = scenario(True, hook=hook, end=T1 + 90 * MIN)
    report("直接餵合成事件", *b)
    print("  和 userstream 關比:寫入", "完全相同" if writes_key(a[0]) == writes_key(b[0]) else "不同!!", "| 事件種類", sorted({e.get("kind") for e in b[1].events("userstream_event")}),
          "| hint 測試:", US.lane_close_hint({"kind": "order", "status": "FILLED", "order_type": "STOP_MARKET", "symbol": F.S, "position_side": "LONG"},
                                           {(v.get("symbol"), v.get("ps") or "BOTH") for v in (b[1].state().get("pos") or {}).values() if isinstance(v, dict)}))
    a[1].done(); b[1].done()


if __name__ == "__main__":
    for k in sys.argv[1:]:
        {"same": same, "restart": restart, "offline": offline, "keepalive": keepalive, "direct": direct}[k]()
