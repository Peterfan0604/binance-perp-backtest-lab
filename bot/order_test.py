# -*- coding: utf-8 -*-
import configparser, hashlib, hmac, json, os, sys, time, urllib.parse, urllib.request, urllib.error
from decimal import Decimal, ROUND_DOWN, ROUND_HALF_UP

try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "paper_trade"))
import research_path

CONFIG_INI = os.path.join(HERE, "config.ini")
PORT = research_path.research_file("research_out", "stock_portfolio.json")
FAPI = "https://fapi.binance.com"
OUT = os.path.join(HERE, "logs", "order_test_out.txt")
FORCE_HEDGE = True

cp = configparser.ConfigParser(); cp.read(CONFIG_INI, encoding="utf-8")
KEY = cp.get("binance", "api_key", fallback="")
SEC = cp.get("binance", "api_secret", fallback="")

lines = []
def out(s): print(s); lines.append(str(s))
def _rs(v, step, mode=ROUND_DOWN):
    return Decimal(str(v)).quantize(Decimal(str(step)).normalize(), rounding=mode).normalize()
def _fmt(d):
    return format(Decimal(str(d)).normalize(), "f")

def req(method, path, params, signed=True):
    p = dict(params)
    if signed:
        p["timestamp"] = int(time.time()*1000); p["recvWindow"] = 5000
        qs = urllib.parse.urlencode(p)
        sig = hmac.new(SEC.encode(), qs.encode(), hashlib.sha256).hexdigest()
        body = qs + "&signature=" + sig
    else:
        body = urllib.parse.urlencode(p)
    if method == "GET":
        r = urllib.request.Request(f"{FAPI}{path}?{body}", method="GET")
    else:
        r = urllib.request.Request(f"{FAPI}{path}", data=body.encode(), method=method)
    if signed: r.add_header("X-MBX-APIKEY", KEY)
    if method != "GET": r.add_header("Content-Type", "application/x-www-form-urlencoded")
    try:
        with urllib.request.urlopen(r, timeout=15) as resp:
            return json.loads(resp.read().decode() or "{}"), None
    except urllib.error.HTTPError as e:
        try: detail = e.read().decode()
        except Exception: detail = ""
        return None, f"HTTP {e.code}: {detail}"
    except Exception as e:
        return None, f"{type(e).__name__}: {e}"

info, _ = req("GET", "/fapi/v1/exchangeInfo", {}, signed=False)
filt, pricefilt = {}, {}
if info:
    for s in info.get("symbols", []):
        step = minq = tick = mn = 0.0; pmin = pmax = 0.0
        for f in s.get("filters", []):
            ft = f.get("filterType")
            if ft == "LOT_SIZE": step = float(f["stepSize"]); minq = float(f["minQty"])
            elif ft == "PRICE_FILTER":
                tick = float(f["tickSize"]); pmin = float(f.get("minPrice", 0)); pmax = float(f.get("maxPrice", 0))
            elif ft in ("MIN_NOTIONAL", "NOTIONAL"): mn = float(f.get("notional", f.get("minNotional", 0)) or 0)
        filt[s["symbol"]] = (step, minq, tick, mn); pricefilt[s["symbol"]] = (pmin, pmax)

hd, _ = req("GET", "/fapi/v1/positionSide/dual", {})
DETECTED = bool(hd.get("dualSidePosition")) if isinstance(hd, dict) else None
HEDGE = FORCE_HEDGE if FORCE_HEDGE is not None else bool(DETECTED)

lanes = json.load(open(PORT, encoding="utf-8")).get("portfolio", [])
out("API key tail ..." + (KEY[-6:] if KEY else "(empty)"))
out(f"hedge: detected={DETECTED}  used={HEDGE} (FORCE_HEDGE={FORCE_HEDGE})")
out(f"lanes: {len(lanes)}")
out("=" * 78)

passes = fails = 0
for L in lanes:
    sym = L["symbol"]; tf = L["timeframe"]; em = L.get("exit_mode", "fixed")
    if sym not in filt:
        out(f"{sym:11}{tf:4} ✗ 不在 exchangeInfo"); fails += 1; continue
    step, minq, tick, mn = filt[sym]
    px_d, e = req("GET", "/fapi/v1/ticker/price", {"symbol": sym}, signed=False)
    if not px_d: out(f"{sym:11}{tf:4} ✗ 取價失敗 {e}"); fails += 1; continue
    price = float(px_d["price"])
    min_by_notional = float(_rs(Decimal(mn)/Decimal(str(price)), step, ROUND_HALF_UP)) if mn > 0 else 0.0
    q = max(minq, min_by_notional)
    q_str = _fmt(_rs(q, step, ROUND_DOWN))
    if float(q_str)*price < mn:
        q_str = _fmt(_rs(float(q_str)+step, step, ROUND_HALF_UP))

    ep = {"symbol": sym, "side": "BUY", "type": "MARKET", "quantity": q_str}
    if HEDGE: ep["positionSide"] = "LONG"
    else: ep["reduceOnly"] = "false"
    _, e_entry = req("POST", "/fapi/v1/order/test", ep)
    r_entry = "PASS" if e_entry is None else f"FAIL {e_entry}"

    if em == "fixed":
        tp = _fmt(_rs(price * 1.01, tick, ROUND_HALF_UP))
        tpp = {"symbol": sym, "side": "SELL", "type": "LIMIT", "quantity": q_str,
               "price": tp, "timeInForce": "GTC"}
        if HEDGE: tpp["positionSide"] = "LONG"
        else: tpp["reduceOnly"] = "true"
        _, e_tp = req("POST", "/fapi/v1/order/test", tpp)
        tp_ok = e_tp is None
        r_tp = "PASS" if tp_ok else f"FAIL {e_tp}"
    else:
        tp_ok = True
        r_tp = "N/A (trail 無固定止盈)"

    sl = float(_rs(price * 0.97, tick, ROUND_HALF_UP))
    pmin, pmax = pricefilt.get(sym, (0.0, 0.0))
    sl_ok = (sl < price) and (pmin <= 0 or sl >= pmin) and (pmax <= 0 or sl <= pmax)
    r_stop = "LOCAL-OK" if sl_ok else "LOCAL-CHECK-FAIL"

    ok = (e_entry is None) and tp_ok and sl_ok
    passes += int(ok); fails += int(not ok)
    out(f"{sym:11}{tf:4} [{em:5}] qty={q_str:<8} entry:{r_entry}  TP:{r_tp}  STOP:{r_stop}")

out("=" * 78)
out(f"通過 {passes} / {len(lanes)}   (entry+TP 經幣安 /order/test 驗證,不下單;STOP 為本地檢查)")
out("注:STOP 為 algo 單無測試端點,真實行為需一筆小額實單確認;移動停損(改單)亦同。")
os.makedirs(os.path.dirname(OUT), exist_ok=True)
open(OUT, "w", encoding="utf-8").write("\n".join(lines))
out("written -> logs/order_test_out.txt")
