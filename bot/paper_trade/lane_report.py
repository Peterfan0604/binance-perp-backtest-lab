# -*- coding: utf-8 -*-
import argparse, json, os, sys, time
from collections import defaultdict

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)


def load_events(path):
    out = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                out.append(json.loads(line))
            except Exception:
                pass
    return out


def aggregate(evs):
    L = defaultdict(lambda: {"opens": 0, "closes": 0, "wins": 0, "losses": 0,
                             "realized": 0.0, "funding": 0.0, "wsum": 0.0, "lsum": 0.0,
                             "pending": 0, "unknown": 0,
                             "open_now": 0, "last_ts": "", "errors": 0})
    for e in evs:
        sid = e.get("lane")
        if not sid:
            continue
        t = e.get("type")
        d = L[sid]
        d["last_ts"] = e.get("ts", d["last_ts"])
        if t == "open":
            d["opens"] += 1; d["open_now"] += 1
        elif t == "close":
            d["open_now"] = max(0, d["open_now"] - 1)
            if e.get("booked") is False:
                d["pending"] += 1
                continue
            d["closes"] += 1
            _book(d, float(e.get("pnl", e.get("pnl_est", 0)) or 0), float(e.get("funding", 0) or 0))
        elif t == "settle_backfill":
            d["pending"] = max(0, d["pending"] - 1)
            d["closes"] += 1
            _book(d, float(e.get("pnl", 0) or 0), float(e.get("funding", 0) or 0))
        elif t in ("settle_abandoned", "settle_unattributable"):
            d["pending"] = max(0, d["pending"] - 1)
            d["unknown"] += 1
        elif t == "error":
            d["errors"] += 1
    return L


def _book(d, p, fund):
    d["realized"] += p
    d["funding"] += fund
    if p > 0:
        d["wins"] += 1; d["wsum"] += p
    else:
        d["losses"] += 1; d["lsum"] += p


def print_report(L):
    rows = sorted(L.items(), key=lambda kv: kv[1]["realized"], reverse=True)
    print(f"{'策略(lane)':30s}{'平倉':>5}{'勝':>4}{'勝率':>7}{'實現$':>10}{'資金費$':>9}{'均賺$':>8}{'均賠$':>8}{'待對帳':>7}{'未知':>5}{'持倉':>5}")
    print("-" * 108)
    tr = tf = 0.0; tc = tw = tp = tu = 0
    for sid, d in rows:
        c, w = d["closes"], d["wins"]
        wr = f"{w/c*100:.0f}%" if c else "—"
        aw = d["wsum"] / w if w else 0.0
        al = d["lsum"] / d["losses"] if d["losses"] else 0.0
        held = "是" if d["open_now"] > 0 else ""
        p, u = d.get("pending", 0), d.get("unknown", 0)
        print(f"{sid:30s}{c:5d}{w:4d}{wr:>7}{d['realized']:+10.2f}{d['funding']:+9.3f}"
              f"{aw:+8.2f}{al:+8.2f}{p:7d}{u:5d}{held:>5}")
        tr += d["realized"]; tf += d["funding"]; tc += c; tw += w; tp += p; tu += u
    print("-" * 108)
    twr = f"{tw/tc*100:.0f}%" if tc else "—"
    print(f"{'合計':30s}{tc:5d}{tw:4d}{twr:>7}{tr:+10.2f}{tf:+9.3f}{'':16}{tp:7d}{tu:5d}")
    if tp or tu:
        print(f"\n⚠ 有 {tp} 筆待對帳、{tu} 筆永久未知 —— 兩者都**未計入**上面的實現/勝率(算不出來就不假裝知道)。")
    print("\n註:實現 = 交易所已實現損益(對到帳者);舊 log(無 booked 欄位)的紀錄仍可能是 pnl_est 估算值。")
    print("    持倉欄依 log open/close 配對推估,退役 lane 的清倉若未記成 close 事件可能略有出入。")
    print("    帳戶層真值見帳戶權益或 --reconcile。")


def reconcile_usertrades(symbols, since_ms):
    import configparser, hmac, hashlib, urllib.parse, urllib.request
    key = os.environ.get("BINANCE_API_KEY", ""); sec = os.environ.get("BINANCE_API_SECRET", "")
    cfgp = os.path.join(ROOT, "config.ini")
    if (not key or not sec) and os.path.exists(cfgp):
        cp = configparser.ConfigParser()
        try:
            cp.read(cfgp, encoding="utf-8")
            if cp.has_section("binance"):
                key = key or cp.get("binance", "api_key", fallback="")
                sec = sec or cp.get("binance", "api_secret", fallback="")
        except Exception:
            pass
    if not key or not sec:
        print("[reconcile] 找不到 API key/secret(config.ini 或環境變數),略過對帳。")
        return
    FAPI = "https://fapi.binance.com"

    def sget(path, params):
        params["timestamp"] = int(time.time() * 1000); params["recvWindow"] = 5000
        qs = urllib.parse.urlencode(params)
        sig = hmac.new(sec.encode(), qs.encode(), hashlib.sha256).hexdigest()
        req = urllib.request.Request(f"{FAPI}{path}?{qs}&signature={sig}", headers={"X-MBX-APIKEY": key})
        with urllib.request.urlopen(req, timeout=15) as r:
            return json.loads(r.read().decode())

    print("\n=== 帳實對帳:userTrades 真實已實現損益(每標的)===")
    print(f"{'symbol':12s}{'成交筆數':>9}{'真實已實現$':>14}{'手續費$':>11}")
    tot = 0.0
    for sym in sorted(symbols):
        try:
            tr = sget("/fapi/v1/userTrades", {"symbol": sym, "startTime": int(since_ms), "limit": 1000})
        except Exception as e:
            print(f"{sym:12s}  [GET 失敗] {str(e)[:60]}"); continue
        rp = sum(float(t.get("realizedPnl", 0) or 0) for t in tr)
        cm = sum(float(t.get("commission", 0) or 0) for t in tr)
        tot += rp
        print(f"{sym:12s}{len(tr):9d}{rp:+14.4f}{cm:11.4f}")
    print(f"{'合計':12s}{'':9}{tot:+14.4f}")
    print("註:userTrades 只有 symbol、無 lane;同標的多策略在此層無法拆分(每標的合計為準)。")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", default="real")
    ap.add_argument("--log", default="")
    ap.add_argument("--reconcile", action="store_true")
    a = ap.parse_args()
    path = a.log or os.path.join(ROOT, "logs", f"live_{a.mode}_log.jsonl")
    if not os.path.exists(path):
        print("找不到 log:", path); sys.exit(1)
    evs = load_events(path)
    L = aggregate(evs)
    print(f"# lane_report — {path}  ({len(evs)} 事件,{len(L)} 個策略)\n")
    print_report(L)
    if a.reconcile:
        symbols = {e["symbol"] for e in evs if e.get("symbol")}
        ts = [e.get("ts") for e in evs if e.get("ts")]
        import datetime
        since = int(time.time() * 1000) - 30 * 86400000
        if ts:
            try:
                since = int(datetime.datetime.fromisoformat(min(ts)).timestamp() * 1000)
            except Exception:
                pass
        reconcile_usertrades(symbols, since)


if __name__ == "__main__":
    main()
