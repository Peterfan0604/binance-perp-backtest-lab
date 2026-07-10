#!/usr/bin/env python3
# -*- coding: utf-8 -*-
import csv
import sys
import os

try:
    import requests
except ImportError:
    sys.exit("請先安裝:pip install requests")

FAPI = "https://fapi.binance.com/fapi/v1/exchangeInfo"

KNOWN = {
    "TSLA": "特斯拉", "META": "Meta", "NVDA": "輝達(NVIDIA)", "GOOGL": "Alphabet/Google",
    "GOOG": "Alphabet/Google", "AAPL": "蘋果", "MSFT": "微軟", "AVGO": "博通(Broadcom)",
    "AMZN": "亞馬遜", "NFLX": "Netflix", "AMD": "AMD", "COIN": "Coinbase",
    "MSTR": "MicroStrategy", "CRCL": "Circle", "PLTR": "Palantir", "HOOD": "Robinhood",
    "MU": "美光(Micron)", "SNDK": "SanDisk", "INTC": "Intel", "ORCL": "Oracle",
    "BABA": "阿里巴巴(美股ADR)", "TSM": "台積電(美股ADR)", "PDD": "拼多多(ADR)",
    "QQQ": "Invesco QQQ ETF", "SPY": "SPDR S&P500 ETF", "IWM": "Russell2000 ETF",
    "GLD": "黃金ETF", "ARKK": "ARK Innovation ETF",
}
TRADFI_TAGS = {"tradfi", "equity", "equities", "stock", "stocks", "etf", "index",
               "commodity", "commodities", "pre-ipo", "preipo", "ipo", "metal", "metals"}
CRYPTO_QUOTES = {"USDT", "USDC", "BUSD", "USD"}


def fetch():
    r = requests.get(FAPI, timeout=25)
    r.raise_for_status()
    return r.json().get("symbols", [])


def classify(s):
    base = (s.get("baseAsset") or "").upper()
    ut = (s.get("underlyingType") or "").upper()
    subs = [str(x).lower() for x in (s.get("underlyingSubType") or [])]
    if base in KNOWN:
        return "stock"
    if any(t in TRADFI_TAGS for t in subs):
        if any(t in ("stock", "stocks", "equity", "equities", "etf", "pre-ipo", "preipo", "ipo") for t in subs):
            return "stock"
        return "tradfi"
    if ut and ut not in ("COIN",):
        return "tradfi"
    return "crypto"


def main():
    try:
        syms = fetch()
    except Exception as e:
        sys.exit(f"抓取幣安 exchangeInfo 失敗:{type(e).__name__} {e}\n"
                 f"(請確認本機連得到 fapi.binance.com)")

    perps = [s for s in syms
             if s.get("contractType") == "PERPETUAL" and s.get("status") == "TRADING"]

    types, subtags = set(), set()
    for s in perps:
        types.add(s.get("underlyingType"))
        for x in (s.get("underlyingSubType") or []):
            subtags.add(x)

    stock, tradfi = [], []
    for s in perps:
        c = classify(s)
        if c == "stock":
            stock.append(s)
        elif c == "tradfi":
            tradfi.append(s)

    def row(s):
        base = (s.get("baseAsset") or "").upper()
        return dict(symbol=s.get("symbol"), base=base, quote=s.get("quoteAsset"),
                    name=KNOWN.get(base, ""), underlyingType=s.get("underlyingType"),
                    subType="|".join(s.get("underlyingSubType") or []),
                    onboard=s.get("onboardDate"))

    stock_rows = sorted((row(s) for s in stock), key=lambda r: r["symbol"])
    tradfi_rows = sorted((row(s) for s in tradfi), key=lambda r: r["symbol"])

    print("=" * 70)
    print(f" 幣安永續合約掃描:共 {len(perps)} 檔在交易")
    print(f" underlyingType 出現值: {sorted(t for t in types if t)}")
    print(f" underlyingSubType 出現值(節錄): {sorted(subtags)[:40]}")
    print("=" * 70)

    print(f"\n【美股 / ETF 永續】{len(stock_rows)} 檔")
    print(f"{'SYMBOL':<14}{'代號':<8}{'名稱':<22}{'類型/標籤'}")
    print("-" * 70)
    for r in stock_rows:
        print(f"{r['symbol']:<14}{r['base']:<8}{r['name']:<22}{r['underlyingType']}/{r['subType']}")

    print(f"\n【其他 TradFi(商品 / 指數 / Pre-IPO 等)】{len(tradfi_rows)} 檔")
    print(f"{'SYMBOL':<14}{'代號':<8}{'類型/標籤'}")
    print("-" * 70)
    for r in tradfi_rows:
        print(f"{r['symbol']:<14}{r['base']:<8}{r['underlyingType']}/{r['subType']}")

    def dump(path, rows):
        if not rows:
            return
        _tmp = path + ".tmp.%d" % os.getpid()
        with open(_tmp, "w", newline="", encoding="utf-8-sig") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)
            f.flush(); os.fsync(f.fileno())
        os.replace(_tmp, path)

    dump("stock_contracts.csv", stock_rows)
    dump("tradfi_all.csv", stock_rows + tradfi_rows)
    dump("all_perps.csv", [row(s) for s in perps])

    syms_line = " ".join(r["symbol"] for r in stock_rows)
    print("\n" + "=" * 70)
    print("已存:stock_contracts.csv / tradfi_all.csv / all_perps.csv")
    print("=" * 70)
    if syms_line:
        print("\n要直接拿這些美股合約做 EV 研究,複製這行:")
        print(f"\n  python research.py --symbols {syms_line} --intervals 1h 4h --days 365\n")
    print("註:股票永續只有交易時段有真實價格波動、夜盤/週末多為橫盤,")
    print("    回測時 1h/4h 較合適,且務必含資金費(本引擎預設已含)。")


if __name__ == "__main__":
    main()
