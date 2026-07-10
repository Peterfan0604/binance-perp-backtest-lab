# -*- coding: utf-8 -*-
import configparser, hashlib, hmac, json, os, time, urllib.parse, urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
CONFIG_INI = os.path.join(ROOT, "config.ini")
OUT = os.path.join(ROOT, "logs", "check_balance_out.txt")
FAPI = "https://fapi.binance.com"

cp = configparser.ConfigParser()
cp.read(CONFIG_INI, encoding="utf-8")
key = (cp.get("binance", "api_key", fallback="") or os.environ.get("BINANCE_API_KEY", ""))
secret = (cp.get("binance", "api_secret", fallback="") or os.environ.get("BINANCE_API_SECRET", ""))

lines = []
def out(s):
    print(s); lines.append(str(s))

def req(path):
    p = {"timestamp": int(time.time() * 1000), "recvWindow": 5000}
    qs = urllib.parse.urlencode(p)
    sig = hmac.new(secret.encode(), qs.encode(), hashlib.sha256).hexdigest()
    r = urllib.request.Request(f"{FAPI}{path}?{qs}&signature={sig}")
    r.add_header("X-MBX-APIKEY", key)
    return json.loads(urllib.request.urlopen(r, timeout=15).read().decode())

out("API key tail: ..." + (key[-6:] if key else "(empty)"))
try:
    a = req("/fapi/v2/account")
    out("=== /fapi/v2/account ===")
    for k in ["totalWalletBalance", "totalMarginBalance", "availableBalance",
              "totalUnrealizedProfit", "totalCrossWalletBalance", "maxWithdrawAmount"]:
        out(f"  {k} = {a.get(k)}")
    out(f"  multiAssetsMargin = {a.get('multiAssetsMargin')}")
except Exception as e:
    out(f"account error: {type(e).__name__} {e}")

try:
    b = req("/fapi/v2/balance")
    out("=== /fapi/v2/balance (non-zero) ===")
    for x in b:
        if abs(float(x.get("balance", 0) or 0)) > 1e-9 or abs(float(x.get("availableBalance", 0) or 0)) > 1e-9:
            out(f"  {x.get('asset')}: balance={x.get('balance')} avail={x.get('availableBalance')} cross={x.get('crossWalletBalance')}")
except Exception as e:
    out(f"balance error: {type(e).__name__} {e}")

try:
    pos = req("/fapi/v2/positionRisk")
    openp = [p for p in pos if abs(float(p.get("positionAmt", 0) or 0)) > 0]
    out(f"=== open positions: {len(openp)} ===")
    for p in openp:
        out(f"  {p.get('symbol')} amt={p.get('positionAmt')} entry={p.get('entryPrice')} uPnL={p.get('unRealizedProfit')}")
except Exception as e:
    out(f"position error: {type(e).__name__} {e}")

os.makedirs(os.path.dirname(OUT), exist_ok=True)
open(OUT, "w", encoding="utf-8").write("\n".join(lines))
out("\nwritten to logs/check_balance_out.txt")
