#!/usr/bin/env python3
# -*- coding: utf-8 -*-
import sys, os, io, re, json, time, math, hashlib, uuid, argparse, csv, gzip
try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass
from datetime import datetime, timedelta, timezone, date
import numpy as np
import pandas as pd
try:
    import requests
except Exception:
    requests = None

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
CACHE = os.path.join(HERE, "spot_cache", "equity_ev")
TRADFI_LIST = os.path.join(HERE, "data_cache", "tradfi_symbols.json")
SCREEN_JSON = os.path.join(HERE, "research_out", "universe_screen_latest.json")

PRICE_START = "2009-01-01"
EVENT_START = "2010-01-01"
END_DATE = "2026-09-30"
GDELT_START = "2017-01-01"
GDELT_CHUNK_YEARS = 10
SEC_UA = "backtst-research admin@backtst.local"
SEC_PACE = 0.12
YAHOO_PACE = 0.5
GDELT_PACE = 10.0
GDELT_BACKOFF = (45, 60, 90, 120, 180, 240)
TRADE_VOL_USDT = 200_000.0
MIN_PRICE_ROWS = 50
EVENT_DEDUP_DAYS = 5

TICKER_ALT = {"BRKB": "BRK-B"}
COLLISION_EXCLUDE = {"CL": "幣安 CL = WTI 原油;SEC 的 CL 是 Colgate-Palmolive",
                     "BZ": "幣安 BZ = Brent 原油;SEC 的 BZ 是 Kanzhun",
                     "BYD": "幣安 BYD = 比亞迪(港股);SEC 的 BYD 是 Boyd Gaming"}
TITLE_EXCLUDE_RE = re.compile(r"\bETF\b|\bTRUST\b", re.I)
HEADLINE_EXCLUDE_RE = re.compile(
    r"^\d+\s+(stocks|biggest)|52-week\s+(high|low)|biggest\s+movers|stocks\s+moving|stocks\s+to\s+watch|"
    r"earnings\s+scheduled|pre-market\s+(session|movers|losers|gainers)|mid-day\s+(session|movers|losers|gainers)|"
    r"mid-afternoon|after-hours\s+(session|movers)|market\s+open|top\s+\d+|stocks\s+that\s+hit|"
    r"^(\d+|a few|several)\s+\w+\s+stocks|option\s+alert|unusual\s+options|options\s+activity|"
    r"analyst\s+ratings\s+for|recap:|shares\s+of\s+\d+|^\w+\s+(gainers|losers)",
    re.I)

GDELT_QUERY = {
    "AAOI": '"Applied Optoelectronics"', "AAPL": '"Apple Inc"', "ADBE": '"Adobe"', "AGPU": '"Axe Compute"',
    "ALAB": '"Astera Labs"', "AMAT": '"Applied Materials"', "AMC": '"AMC Entertainment"',
    "AMD": '"Advanced Micro Devices"', "AMZN": '("Amazon.com" OR "Amazon Web Services" OR "Amazon Inc")',
    "ANET": '"Arista Networks"', "APLD": '"Applied Digital"', "APP": '"AppLovin"', "ARM": '"Arm Holdings"',
    "ASML": '"ASML Holding"', "ASTS": '"AST SpaceMobile"', "AVGO": '"Broadcom"', "AXTI": '"AXT Inc"', "BABA": '"Alibaba"',
    "BE": '"Bloom Energy"', "BMNR": '"Bitmine"', "BNC": '"CEA Industries"', "BOT": '"RoboStrategy"',
    "BRKB": '"Berkshire Hathaway"', "BSP": '"Bending Spoons"', "BX": '"Blackstone"', "CAT": '"Caterpillar Inc"',
    "CBRS": '"Cerebras"', "CIEN": '"Ciena"', "COHR": '"Coherent Corp"', "COIN": '"Coinbase"', "COST": '"Costco"',
    "CRCL": '"Circle Internet"', "CRDO": '"Credo Technology"', "CRM": '"Salesforce"', "CRWD": '"CrowdStrike"',
    "CRWV": '"CoreWeave"', "CSCO": '"Cisco"', "CVNA": '"Carvana"', "CYPH": '"Cypherpunk Technologies"',
    "DDOG": '"Datadog"', "DELL": '"Dell Technologies"', "DIS": '"Walt Disney"', "DJT": '"Trump Media"',
    "DKNG": '"DraftKings"', "EBAY": '"eBay Inc"', "FLEX": '"Flex Ltd"', "FLNC": '"Fluence Energy"',
    "FWDI": '"Forward Industries"', "GEV": '"GE Vernova"', "GLW": '"Corning Inc"', "GME": '"GameStop"',
    "GOOGL": '("Alphabet Inc" OR "Google")', "GPRO": '"GoPro"', "GS": '"Goldman Sachs"', "GTLB": '"GitLab"',
    "HD": '"Home Depot"', "HIMS": '"Hims & Hers"', "HOOD": '"Robinhood"', "HPE": '"Hewlett Packard Enterprise"',
    "HUT": '("Hut 8 Corp" OR "Hut 8 Mining")', "IBM": '("International Business Machines" OR "IBM Corp")', "INTC": '"Intel Corp"', "IONQ": '"IonQ Inc"',
    "IREN": '("IREN Ltd" OR "Iris Energy")', "JPM": '("JPMorgan" OR "JP Morgan")', "KLAC": '"KLA Corp"', "KO": '"Coca-Cola"',
    "LITE": '"Lumentum"', "LLY": '"Eli Lilly"', "LRCX": '"Lam Research"', "MARA": '("Marathon Digital" OR "MARA Holdings")',
    "MDB": '"MongoDB"', "META": '"Meta Platforms"', "MRK": '"Merck"', "MRNA": '"Moderna"', "MRVL": '"Marvell"',
    "MSFT": '"Microsoft"', "MSTR": '("MicroStrategy" OR "Strategy Inc")', "MU": '"Micron"', "NBIS": '"Nebius"',
    "NET": '"Cloudflare"', "NFLX": '"Netflix"', "NOK": '"Nokia"', "NOW": '"ServiceNow"', "NVDA": '"Nvidia"',
    "NVO": '"Novo Nordisk"', "OKLO": '"Oklo Inc"', "ONDS": '"Ondas"', "ORCL": '"Oracle Corp"', "OURA": '"Oura Ring"',
    "PANW": '"Palo Alto Networks"', "PATH": '"UiPath"', "PAYP": '"PayPay"', "PDD": '("PDD Holdings" OR "Pinduoduo")',
    "PENG": '"Penguin Solutions"', "PLTR": '"Palantir"', "PYPL": '"PayPal"', "QCOM": '"Qualcomm"', "RDDT": '"Reddit"',
    "RIVN": '"Rivian"', "RKLB": '"Rocket Lab"', "RUM": '"Rumble"', "SHAZ": '"SharonAI"', "SHOP": '"Shopify"',
    "SKHY": '"SK hynix"', "SMCI": '("Super Micro Computer" OR "Supermicro")', "SNDK": '"SanDisk"', "SNOW": '"Snowflake Inc"',
    "SOFI": '"SoFi Technologies"', "SONY": '("Sony Group" OR "Sony Corp")', "SPCX": '"SpaceX"', "TEAM": '"Atlassian"', "TEM": '"Tempus AI"', "TER": '"Teradyne"',
    "TSLA": '"Tesla"', "TSM": '("Taiwan Semiconductor" OR "TSMC Ltd")', "TTWO": '"Take-Two"', "TWST": '"Twist Bioscience"',
    "TXN": '"Texas Instruments"', "UBER": '"Uber Technologies"', "USAR": '"USA Rare Earth"', "V": '"Visa Inc"', "VRT": '"Vertiv"',
    "VST": '"Vistra"', "WDC": '"Western Digital"', "WEN": '"Wendy\'s"', "WMT": '"Walmart"', "XOM": '("Exxon Mobil" OR "ExxonMobil")',
    "ZM": '("Zoom Video" OR "Zoom Communications")', "ZS": '"Zscaler"',
}

FNSPID_URL = "https://huggingface.co/datasets/Zihan1004/FNSPID/resolve/main/Stock_news/All_external.csv"
GDELT_URL = "https://api.gdeltproject.org/api/v2/doc/doc"
LM_CSV_CANDIDATES = [os.path.join(os.environ.get("APPDATA", ""), "Python", "Python310", "site-packages", "pysentiment2", "static", "LM.csv")]


def log(msg):
    print("[%s] %s" % (datetime.now().strftime("%H:%M:%S"), msg), flush=True)


def _atomic_write_text(path, text):
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    tmp = "%s.tmp.%d.%s" % (path, os.getpid(), uuid.uuid4().hex)
    try:
        with open(tmp, "w", encoding="utf-8", newline="\n") as f:
            f.write(text)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
    finally:
        if os.path.exists(tmp):
            try:
                os.remove(tmp)
            except OSError:
                pass


def _atomic_write_json(path, obj):
    _atomic_write_text(path, json.dumps(obj, ensure_ascii=False, indent=1))


def _atomic_write_df(path, df):
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    tmp = "%s.tmp.%d.%s" % (path, os.getpid(), uuid.uuid4().hex)
    try:
        df.to_csv(tmp, index=False, lineterminator="\n")
        os.replace(tmp, path)
    finally:
        if os.path.exists(tmp):
            try:
                os.remove(tmp)
            except OSError:
                pass


def _atomic_savez(path, **arrays):
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    tmp = "%s.tmp.%d.%s.npz" % (path, os.getpid(), uuid.uuid4().hex)
    try:
        np.savez(tmp, **arrays)
        os.replace(tmp, path)
    finally:
        if os.path.exists(tmp):
            try:
                os.remove(tmp)
            except OSError:
                pass


def sha256_file(path, block=1 << 20):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            b = f.read(block)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def resolve_universe(bases, company_tickers, perp_vol=None):
    t2 = {}
    for k in sorted(company_tickers.keys(), key=lambda x: int(x)):
        v = company_tickers[k]
        t = str(v["ticker"]).upper()
        if t not in t2:
            t2[t] = dict(cik=int(v["cik_str"]), title=str(v["title"]), order=int(k))
    rows, excl = [], []
    seen_cik = {}
    for b in bases:
        b = str(b).upper()
        if b in COLLISION_EXCLUDE:
            excl.append(dict(base=b, reason="collision:" + COLLISION_EXCLUDE[b]))
            continue
        t = TICKER_ALT.get(b, b)
        if t not in t2:
            excl.append(dict(base=b, reason="not_in_sec_company_tickers"))
            continue
        info = t2[t]
        if TITLE_EXCLUDE_RE.search(info["title"]):
            excl.append(dict(base=b, reason="etf_or_trust:" + info["title"]))
            continue
        rows.append(dict(base=b, ticker=t, cik=info["cik"], title=info["title"], order=info["order"],
                         gdelt_query=GDELT_QUERY.get(b),
                         perp_vol=float(perp_vol.get(b + "USDT", float("nan"))) if perp_vol else float("nan")))
    rows.sort(key=lambda r: (r["cik"], r["order"]))
    out = []
    for r in rows:
        if r["cik"] in seen_cik:
            excl.append(dict(base=r["base"], reason="duplicate_cik_of:" + seen_cik[r["cik"]]))
            continue
        seen_cik[r["cik"]] = r["base"]
        if r["gdelt_query"] is None:
            excl.append(dict(base=r["base"], reason="no_gdelt_query(表未登記)"))
            continue
        out.append(r)
    out.sort(key=lambda r: r["base"])
    for r in out:
        r["trade"] = bool(np.isfinite(r["perp_vol"]) and r["perp_vol"] >= TRADE_VOL_USDT)
    return out, excl


def load_perp_vol():
    if not os.path.exists(SCREEN_JSON):
        return {}
    with open(SCREEN_JSON, encoding="utf-8") as f:
        d = json.load(f)
    return {r["symbol"]: float(r.get("med_hourly_usdt_vol") or float("nan")) for r in d.get("rows", [])}


def load_bases():
    with open(TRADFI_LIST, encoding="utf-8") as f:
        syms = json.load(f)["symbols"]
    return sorted(s[:-4] for s in syms if s.endswith("USDT"))


def _nth_sunday(year, month, n):
    d = date(year, month, 1)
    first_sun = d + timedelta(days=(6 - d.weekday()) % 7)
    return first_sun + timedelta(days=7 * (n - 1))


def us_dst_active(dt_utc):
    y = dt_utc.year
    start = datetime.combine(_nth_sunday(y, 3, 2), datetime.min.time()) + timedelta(hours=7)
    end = datetime.combine(_nth_sunday(y, 11, 1), datetime.min.time()) + timedelta(hours=6)
    return start <= dt_utc.replace(tzinfo=None) < end


def utc_to_et(dt_utc):
    naive = dt_utc.replace(tzinfo=None)
    return naive - timedelta(hours=4 if us_dst_active(naive) else 5)


def parse_acceptance(s):
    s = str(s).strip().replace("Z", "")
    return datetime.strptime(s[:19], "%Y-%m-%dT%H:%M:%S")


def event_day(acc_utc, tdays):
    et = utc_to_et(acc_utc)
    day = np.datetime64(et.date().isoformat(), "D")
    minutes = et.hour * 60 + et.minute
    i = int(np.searchsorted(tdays, day))
    on_tday = i < len(tdays) and tdays[i] == day
    if not on_tday:
        return (i if i < len(tdays) else None), "post"
    if minutes < 9 * 60 + 30:
        return i, "pre"
    if minutes < 16 * 60:
        return i, "intraday"
    return (i + 1 if i + 1 < len(tdays) else None), "post"


def dedupe_events(ev, gap=EVENT_DEDUP_DAYS):
    if len(ev) == 0:
        return ev
    ev = ev.sort_values(["base", "d0", "acc_utc"]).reset_index(drop=True)
    keep = []
    last = {}
    for i, r in ev.iterrows():
        b, d = r["base"], int(r["d0"])
        if b in last and d - last[b] <= gap:
            continue
        last[b] = d
        keep.append(i)
    return ev.loc[keep].reset_index(drop=True)


def _sec_get(url, session=None, retries=4):
    if requests is None:
        raise RuntimeError("requests 不可用")
    for k in range(retries):
        r = (session or requests).get(url, headers={"User-Agent": SEC_UA, "Accept-Encoding": "gzip, deflate"}, timeout=60)
        if r.status_code == 200:
            time.sleep(SEC_PACE)
            return r
        time.sleep(2.0 * (k + 1))
    raise RuntimeError("SEC %s → HTTP %s" % (url, r.status_code))


def fetch_sec(cache=CACHE, session=None):
    sec_dir = os.path.join(cache, "sec")
    os.makedirs(sec_dir, exist_ok=True)
    ct_path = os.path.join(sec_dir, "company_tickers.json")
    r = _sec_get("https://www.sec.gov/files/company_tickers.json", session)
    _atomic_write_text(ct_path, r.text)
    ct = json.loads(r.text)
    bases = load_bases()
    uni, excl = resolve_universe(bases, ct, load_perp_vol())
    log("universe %d 家(排除 %d)" % (len(uni), len(excl)))
    rows = []
    for k, u in enumerate(uni):
        cik = u["cik"]
        sub_path = os.path.join(sec_dir, "CIK%010d.json" % cik)
        r = _sec_get("https://data.sec.gov/submissions/CIK%010d.json" % cik, session)
        _atomic_write_text(sub_path, r.text)
        sub = json.loads(r.text)
        chunks = [sub["filings"]["recent"]]
        for f in sub["filings"].get("files", []):
            p = os.path.join(sec_dir, f["name"])
            rr = _sec_get("https://data.sec.gov/submissions/" + f["name"], session)
            _atomic_write_text(p, rr.text)
            chunks.append(json.loads(rr.text))
        n = 0
        for rec in chunks:
            forms, items = rec.get("form", []), rec.get("items", [])
            acc, fd, rd, an = rec.get("acceptanceDateTime", []), rec.get("filingDate", []), rec.get("reportDate", []), rec.get("accessionNumber", [])
            for i in range(len(forms)):
                if forms[i] == "8-K" and "2.02" in (items[i] or "") and acc[i]:
                    rows.append(dict(base=u["base"], cik=cik, accession=an[i], acc_utc=acc[i], filing_date=fd[i],
                                     report_date=rd[i], items=items[i]))
                    n += 1
        log("  %-6s cik %-8d 8-K 2.02 %3d 筆(%d 份檔) %s" % (u["base"], cik, n, len(chunks), u["title"][:40]))
    ev = pd.DataFrame(rows)
    _atomic_write_df(os.path.join(cache, "events_raw.csv"), ev)
    _atomic_write_json(os.path.join(cache, "universe.json"), dict(fetched_utc=_now(), universe=uni, excluded=excl))
    return uni, ev


def _now():
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def fetch_prices(cache=CACHE, tickers=None, session=None):
    from spot_ingest import yahoo_fetch_daily, to_canonical, qa_spot_df
    pdir = os.path.join(cache, "prices")
    os.makedirs(pdir, exist_ok=True)
    uni = load_universe(cache)
    want = ["SPY"] + [u["ticker"] for u in uni]
    if tickers:
        want = [t for t in want if t in set(tickers)]
    state = {}
    for t in want:
        try:
            res = yahoo_fetch_daily(t, session)
            df = to_canonical(res)
            ok, issues = qa_spot_df(df)
            if not ok:
                state[t] = dict(ok=False, issues=issues, rows=int(len(df)))
                log("  %-6s QA 失敗 %s" % (t, issues))
            else:
                _atomic_write_df(os.path.join(pdir, "%s_1d.csv" % t), df)
                state[t] = dict(ok=True, rows=int(len(df)), first=_ms_day(df["open_time"].iloc[0]), last=_ms_day(df["open_time"].iloc[-1]))
                log("  %-6s %5d 列 %s ~ %s" % (t, len(df), state[t]["first"], state[t]["last"]))
        except Exception as e:
            state[t] = dict(ok=False, issues=[type(e).__name__ + ":" + str(e)[:120]])
            log("  %-6s 失敗 %s" % (t, state[t]["issues"]))
        time.sleep(YAHOO_PACE)
    _atomic_write_json(os.path.join(cache, "prices_state.json"), dict(fetched_utc=_now(), state=state))
    return state


def _ms_day(ms):
    return datetime.fromtimestamp(int(ms) / 1000.0, tz=timezone.utc).strftime("%Y-%m-%d")


def load_universe(cache=CACHE):
    p = os.path.join(cache, "universe.json")
    with open(p, encoding="utf-8") as f:
        return json.load(f)["universe"]


_WORD_RE = re.compile(r"[a-z]+(?:'[a-z]+)?")


def load_lm_words(cache=CACHE):
    p = os.path.join(cache, "lm_words.json")
    if os.path.exists(p):
        with open(p, encoding="utf-8") as f:
            d = json.load(f)
        return set(d["positive"]), set(d["negative"]), d
    src = None
    for c in LM_CSV_CANDIDATES:
        if c and os.path.exists(c):
            src = c
            break
    if src is None:
        try:
            import pysentiment2
            src = os.path.join(os.path.dirname(pysentiment2.__file__), "static", "LM.csv")
        except Exception:
            raise RuntimeError("找不到 LM.csv(pip install --user pysentiment2)")
    df = pd.read_csv(src)
    pos = sorted(set(df.loc[df["Positive"] > 0, "Word"].str.lower()))
    neg = sorted(set(df.loc[df["Negative"] > 0, "Word"].str.lower()))
    d = dict(source=src, source_sha256=sha256_file(src), positive=pos, negative=neg, n_pos=len(pos), n_neg=len(neg))
    _atomic_write_json(p, d)
    return set(pos), set(neg), d


def score_headline(title, pos, neg):
    words = _WORD_RE.findall(str(title).lower())
    p = sum(1 for w in words if w in pos)
    n = sum(1 for w in words if w in neg)
    if p + n == 0:
        return float("nan"), 0
    return (p - n) / float(p + n), p + n


def is_list_headline(title):
    return bool(HEADLINE_EXCLUDE_RE.search(str(title)))


def download_resumable(url, path, chunk=1 << 22, log_every=200 << 20):
    if requests is None:
        raise RuntimeError("requests 不可用")
    part = path + ".part"
    have = os.path.getsize(part) if os.path.exists(part) else 0
    headers = {"User-Agent": "backtst-research/1.0"}
    if have:
        headers["Range"] = "bytes=%d-" % have
    with requests.get(url, headers=headers, stream=True, timeout=120, allow_redirects=True) as r:
        if r.status_code == 416:
            os.replace(part, path)
            return os.path.getsize(path)
        r.raise_for_status()
        total = r.headers.get("Content-Range", "").split("/")[-1] or r.headers.get("Content-Length")
        mode = "ab" if (have and r.status_code == 206) else "wb"
        if mode == "wb":
            have = 0
        done = have
        nxt = done + log_every
        with open(part, mode) as f:
            for b in r.iter_content(chunk_size=chunk):
                if b:
                    f.write(b)
                    done += len(b)
                    if done >= nxt:
                        log("  下載 %.1f GB / %s" % (done / 1e9, (("%.1f GB" % (int(total) / 1e9)) if total else "?")))
                        nxt += log_every
    os.replace(part, path)
    return os.path.getsize(path)


def filter_fnspid(raw_path, bases, out_path, chunksize=50_000):
    want = set(b.upper() for b in bases)
    alt = {v: k for k, v in TICKER_ALT.items()}
    n_all, n_keep = 0, 0
    parts = []
    usecols = ["Date", "Article_title", "Stock_symbol", "Publisher"]
    for ch in pd.read_csv(raw_path, usecols=usecols, chunksize=chunksize, dtype=str, keep_default_na=False,
                          encoding="utf-8", on_bad_lines="skip", engine="c"):
        n_all += len(ch)
        sym = ch["Stock_symbol"].str.upper().str.strip().map(lambda s: alt.get(s, s))
        m = sym.isin(want)
        if m.any():
            sub = ch.loc[m, ["Date", "Article_title", "Publisher"]].copy()
            sub.insert(1, "base", sym[m].values)
            parts.append(sub)
            n_keep += int(m.sum())
        if n_all % (chunksize * 10) == 0:
            log("  FNSPID 掃描 %.1fM 列,留 %d" % (n_all / 1e6, n_keep))
    df = pd.concat(parts, ignore_index=True) if parts else pd.DataFrame(columns=["Date", "base", "Article_title", "Publisher"])
    df = df.rename(columns={"Date": "date_utc", "Article_title": "title", "Publisher": "publisher"})
    df = df.drop_duplicates(["date_utc", "base", "title"]).sort_values(["base", "date_utc"]).reset_index(drop=True)
    _atomic_write_df(out_path, df)
    return n_all, n_keep, df


def daily_tone_from_headlines(df, pos, neg):
    if len(df) == 0:
        return pd.DataFrame(columns=["base", "day", "tone", "n_scored", "n_total"])
    d = df.copy()
    d["day"] = d["date_utc"].astype(str).str.slice(0, 10)
    d = d[~d["title"].map(is_list_headline)]
    sc = d["title"].map(lambda t: score_headline(t, pos, neg))
    d["tone"] = [s[0] for s in sc]
    d["hit"] = [s[1] > 0 for s in sc]
    g = d.groupby(["base", "day"])
    out = g.agg(tone=("tone", "mean"), n_scored=("hit", "sum"), n_total=("tone", "size")).reset_index()
    out["tone"] = out["tone"].astype(float)
    return out


def fetch_fnspid(cache=CACHE, keep_raw=False):
    fdir = os.path.join(cache, "fnspid")
    os.makedirs(fdir, exist_ok=True)
    raw = os.path.join(fdir, "All_external.csv")
    uni = load_universe(cache)
    bases = [u["base"] for u in uni]
    if not os.path.exists(raw):
        log("下載 FNSPID All_external.csv(約 5.7 GB)…")
        download_resumable(FNSPID_URL, raw)
    size = os.path.getsize(raw)
    log("原檔 %.2f GB,算 sha256…" % (size / 1e9))
    raw_sha = sha256_file(raw)
    log("過濾…")
    n_all, n_keep, df = filter_fnspid(raw, bases, os.path.join(fdir, "headlines.csv"))
    pos, neg, lm = load_lm_words(cache)
    daily = daily_tone_from_headlines(df, pos, neg)
    _atomic_write_df(os.path.join(fdir, "daily_tone.csv"), daily)
    meta = dict(fetched_utc=_now(), url=FNSPID_URL, raw_bytes=size, raw_sha256=raw_sha, rows_all=int(n_all), rows_kept=int(n_keep),
                headlines_sha256=sha256_file(os.path.join(fdir, "headlines.csv")), n_daily=int(len(daily)),
                first_day=str(daily["day"].min()) if len(daily) else None, last_day=str(daily["day"].max()) if len(daily) else None,
                lm_source_sha256=lm["source_sha256"], n_pos=lm["n_pos"], n_neg=lm["n_neg"])
    _atomic_write_json(os.path.join(fdir, "meta.json"), meta)
    if not keep_raw:
        os.remove(raw)
        log("原檔已刪(sha256 記在 meta.json)")
    return meta


def chunk_key(s, e):
    return "%s_%s" % (s[:8], e[:8])


def chunks_cover(chunks, start=GDELT_START, end=END_DATE):
    segs = []
    for k, v in (chunks or {}).items():
        if v.get("ok") and "_" in k:
            a, b = k.split("_")
            segs.append((a, b))
    segs.sort()
    cur = start.replace("-", "")
    endk = end.replace("-", "")
    for a, b in segs:
        if a > cur:
            if (datetime.strptime(a, "%Y%m%d") - datetime.strptime(cur, "%Y%m%d")).days > 1:
                return False
        if b >= cur:
            nxt = (datetime.strptime(b, "%Y%m%d") + timedelta(days=1)).strftime("%Y%m%d")
            cur = max(cur, nxt)
        if cur > endk:
            return True
    return cur > endk


def gdelt_chunks(start=GDELT_START, end=END_DATE, years=GDELT_CHUNK_YEARS):
    y0, y1 = int(start[:4]), int(end[:4])
    out = []
    y = y0
    while y <= y1:
        ye = min(y + years - 1, y1)
        s = "%04d0101000000" % y
        e = ("%04d1231235959" % ye) if ye < y1 else end.replace("-", "") + "235959"
        out.append((s, e))
        y = ye + 1
    return out


def parse_gdelt_timeline(j):
    tl = (j or {}).get("timeline") or []
    if not tl:
        return pd.DataFrame(columns=["day", "tone"])
    rows = []
    for p in tl[0].get("data", []):
        d = str(p.get("date", ""))[:8]
        v = p.get("value")
        if len(d) == 8 and v is not None:
            v = float(v)
            rows.append(("%s-%s-%s" % (d[:4], d[4:6], d[6:8]), v if v != 0.0 else float("nan")))
    return pd.DataFrame(rows, columns=["day", "tone"])


def gdelt_get(query, s, e, session=None, pace=GDELT_PACE, backoff=GDELT_BACKOFF):
    if requests is None:
        raise RuntimeError("requests 不可用")
    params = dict(query="%s sourcelang:english" % query, mode="timelinetone", format="json", startdatetime=s, enddatetime=e)
    last = "no response"
    for k in range(len(backoff) + 1):
        try:
            r = (session or requests).get(GDELT_URL, params=params, headers={"User-Agent": "Mozilla/5.0 backtst-research"}, timeout=180)
        except Exception as e:
            last = "%s: %s" % (type(e).__name__, str(e)[:80])
            if k < len(backoff):
                time.sleep(backoff[k])
            continue
        last = "HTTP %s %s" % (r.status_code, r.text[:120])
        if r.status_code == 200:
            time.sleep(pace)
            try:
                return parse_gdelt_timeline(r.json()), r.text
            except Exception:
                return None, r.text[:200]
        if r.status_code != 429:
            return None, last
        if k < len(backoff):
            time.sleep(backoff[k])
    return None, last


def fetch_gdelt(cache=CACHE, bases=None, session=None, max_minutes=None):
    gdir = os.path.join(cache, "gdelt")
    os.makedirs(gdir, exist_ok=True)
    uni = load_universe(cache)
    if bases:
        uni = [u for u in uni if u["base"] in set(bases)]
    t0 = time.time()
    n_done = n_fail = 0

    def _fetch_one(u, st, s, e, p):
        key = chunk_key(s, e)
        df, raw = gdelt_get(u["gdelt_query"], s, e, session)
        if df is None:
            st["chunks"][key] = dict(ok=False, err=str(raw)[:200], at=_now())
            log("  %-6s %s 失敗 %s" % (u["base"], key, str(raw)[:80]))
            ok = False
        else:
            st["chunks"][key] = dict(ok=True, n=int(len(df)), n_finite=int(df["tone"].notna().sum()), at=_now(),
                                     data=[[d, (None if not np.isfinite(t) else round(float(t), 4))] for d, t in zip(df["day"], df["tone"])])
            log("  %-6s %s %d 天(有值 %d)" % (u["base"], key, len(df), int(df["tone"].notna().sum())))
            ok = True
        _atomic_write_json(p, st)
        return ok

    for u in uni:
        u = dict(u, gdelt_query=GDELT_QUERY.get(u["base"], u["gdelt_query"]))
        p = os.path.join(gdir, "%s.json" % u["base"])
        st = dict(base=u["base"], query=u["gdelt_query"], chunks={})
        if os.path.exists(p):
            with open(p, encoding="utf-8") as f:
                st = json.load(f)
            if st.get("query") != u["gdelt_query"]:
                st = dict(base=u["base"], query=u["gdelt_query"], chunks={})
        if chunks_cover(st["chunks"]):
            continue
        if max_minutes and (time.time() - t0) / 60.0 > max_minutes:
            log("達時間上限,停止(可續跑)")
            return n_done, n_fail
        full = gdelt_chunks()
        ok_full = False
        for s, e in full:
            if st["chunks"].get(chunk_key(s, e), {}).get("ok"):
                ok_full = True
                continue
            ok_full = _fetch_one(u, st, s, e, p)
        if not ok_full and not chunks_cover(st["chunks"]):
            for s, e in gdelt_chunks(years=1):
                key = chunk_key(s, e)
                if st["chunks"].get(key, {}).get("ok"):
                    continue
                err = str(st["chunks"].get(chunk_key(*full[0]), {}).get("err", ""))
                if "phrase is too short" in err:
                    break
                _fetch_one(u, st, s, e, p)
        if chunks_cover(st["chunks"]):
            n_done += 1
        else:
            n_fail += 1
    return n_done, n_fail


def load_gdelt_daily(cache=CACHE):
    gdir = os.path.join(cache, "gdelt")
    rows = []
    status = {}
    if not os.path.isdir(gdir):
        return pd.DataFrame(columns=["base", "day", "tone"]), status
    for fn in sorted(os.listdir(gdir)):
        if not fn.endswith(".json"):
            continue
        with open(os.path.join(gdir, fn), encoding="utf-8") as f:
            st = json.load(f)
        ok = chunks_cover(st["chunks"])
        status[st["base"]] = dict(complete=bool(ok), n_chunks_ok=sum(1 for c in st["chunks"].values() if c.get("ok")))
        seen = set()
        for k in sorted(st["chunks"], key=lambda x: (len(x) < 18, x)):
            c = st["chunks"][k]
            if c.get("ok"):
                for d, t in c["data"]:
                    if (st["base"], d) not in seen:
                        seen.add((st["base"], d))
                        rows.append((st["base"], d, float("nan") if t is None else float(t)))
    return pd.DataFrame(rows, columns=["base", "day", "tone"]), status


def load_price_csv(path):
    df = pd.read_csv(path)
    days = pd.to_datetime(df["open_time"], unit="ms", utc=True).dt.strftime("%Y-%m-%d").values.astype("datetime64[D]")
    return days, df


def align_news_to_tdays(news, tdays, value_col="tone", count_col=None):
    out = {}
    if len(news) == 0:
        return out
    n = news.copy()
    nd = n["day"].astype(str).values.astype("datetime64[D]")
    idx = np.searchsorted(tdays, nd, side="left")
    n["ti"] = idx
    n = n[(n["ti"] >= 0) & (n["ti"] < len(tdays))]
    for b, g in n.groupby("base"):
        gg = g.groupby("ti")
        v = gg[value_col].mean()
        c = gg[count_col].sum() if count_col else gg[value_col].size()
        out[b] = (v.index.values.astype(int), v.values.astype(float), c.values.astype(float))
    return out


def build_panel(cache=CACHE, start=PRICE_START, end=END_DATE):
    uni = load_universe(cache)
    pdir = os.path.join(cache, "prices")
    spy_days, spy = load_price_csv(os.path.join(pdir, "SPY_1d.csv"))
    lo, hi = np.datetime64(start, "D"), np.datetime64(end, "D")
    m = (spy_days >= lo) & (spy_days <= hi)
    tdays = spy_days[m]
    T = len(tdays)
    mkt_close = spy["close"].values.astype(float)[m]
    keep, missing = [], []
    for u in uni:
        p = os.path.join(pdir, "%s_1d.csv" % u["ticker"])
        if os.path.exists(p):
            keep.append(u)
        else:
            missing.append(u["base"])
    N = len(keep)
    close = np.full((T, N), np.nan); high = np.full((T, N), np.nan); low = np.full((T, N), np.nan); vol = np.full((T, N), np.nan)
    first_bar = np.full(N, -1, dtype=np.int64)
    qa = dict(price_missing=missing, dup_days=[], off_calendar_rows={}, nonpositive=[])
    for j, u in enumerate(keep):
        d, df = load_price_csv(os.path.join(pdir, "%s_1d.csv" % u["ticker"]))
        pos = np.searchsorted(tdays, d)
        ok = (pos < T)
        ok[ok] &= tdays[pos[ok]] == d[ok]
        off = int((~ok).sum() - int((d < lo).sum()) - int((d > hi).sum()))
        if off > 0:
            qa["off_calendar_rows"][u["base"]] = off
        c = df["close"].values.astype(float)
        if (c[ok] <= 0).any():
            qa["nonpositive"].append(u["base"])
        close[pos[ok], j] = c[ok]
        high[pos[ok], j] = df["high"].values.astype(float)[ok]
        low[pos[ok], j] = df["low"].values.astype(float)[ok]
        vol[pos[ok], j] = df["volume"].values.astype(float)[ok]
        fb = np.where(np.isfinite(close[:, j]))[0]
        first_bar[j] = int(fb[0]) if len(fb) else -1
        all_first = d.min() if len(d) else None
        u["_first_bar_any"] = str(all_first) if all_first is not None else None
    bases = [u["base"] for u in keep]
    bidx = {b: j for j, b in enumerate(bases)}
    evr = pd.read_csv(os.path.join(cache, "events_raw.csv"), dtype=str) if os.path.exists(os.path.join(cache, "events_raw.csv")) else pd.DataFrame()
    ev_rows = []
    n_ev_dropped = dict(no_price=0, out_of_range=0, no_d0=0)
    for _, r in evr.iterrows():
        b = r["base"]
        if b not in bidx:
            n_ev_dropped["no_price"] += 1
            continue
        acc = parse_acceptance(r["acc_utc"])
        if acc.date().isoformat() < EVENT_START or acc.date().isoformat() > end:
            n_ev_dropped["out_of_range"] += 1
            continue
        i, timing = event_day(acc, tdays)
        if i is None:
            n_ev_dropped["no_d0"] += 1
            continue
        ev_rows.append(dict(base=b, j=bidx[b], d0=int(i), timing=timing, acc_utc=r["acc_utc"], accession=r["accession"]))
    ev = dedupe_events(pd.DataFrame(ev_rows)) if ev_rows else pd.DataFrame(columns=["base", "j", "d0", "timing", "acc_utc", "accession"])
    tone_fn = np.full((T, N), np.nan); n_fn = np.zeros((T, N))
    fn_meta = {}
    fpath = os.path.join(cache, "fnspid", "daily_tone.csv")
    if os.path.exists(fpath):
        fd = pd.read_csv(fpath, dtype={"base": str, "day": str})
        fd = fd[fd["n_scored"] > 0]
        al = align_news_to_tdays(fd.rename(columns={"tone": "v"}), tdays, value_col="v", count_col="n_scored")
        for b, (ti, v, c) in al.items():
            if b in bidx:
                tone_fn[ti, bidx[b]] = v
                n_fn[ti, bidx[b]] = c
        with open(os.path.join(cache, "fnspid", "meta.json"), encoding="utf-8") as f:
            fn_meta = json.load(f)
    tone_gd = np.full((T, N), np.nan)
    gd, gstatus = load_gdelt_daily(cache)
    if len(gd):
        al = align_news_to_tdays(gd.dropna(subset=["tone"]), tdays, value_col="tone")
        for b, (ti, v, c) in al.items():
            if b in bidx:
                tone_gd[ti, bidx[b]] = v
    gd_complete = [b for b, s in gstatus.items() if s["complete"] and b in bidx]
    panel = dict(days=tdays, symbols=np.array(bases, dtype=object), close=close, high=high, low=low, volume=vol,
                 mkt_close=mkt_close, first_bar=first_bar,
                 ev_j=ev["j"].values.astype(np.int64) if len(ev) else np.zeros(0, dtype=np.int64),
                 ev_d0=ev["d0"].values.astype(np.int64) if len(ev) else np.zeros(0, dtype=np.int64),
                 ev_timing=np.array(ev["timing"].values.astype(str) if len(ev) else [], dtype=object),
                 ev_acc=np.array(ev["acc_utc"].values.astype(str) if len(ev) else [], dtype=object),
                 tone_fn=tone_fn, n_fn=n_fn, tone_gd=tone_gd,
                 trade=np.array([bool(u.get("trade")) for u in keep]),
                 cik=np.array([int(u["cik"]) for u in keep], dtype=np.int64),
                 first_bar_any=np.array([u.get("_first_bar_any") or "" for u in keep], dtype=object))
    qa.update(n_events=int(len(ev)), n_events_raw=int(len(evr)), ev_dropped=n_ev_dropped,
              ev_timing=ev["timing"].value_counts().to_dict() if len(ev) else {},
              n_symbols_with_events=int(ev["j"].nunique()) if len(ev) else 0,
              fnspid_days_with_tone=int(np.isfinite(tone_fn).sum()), fnspid_symbols=int(np.isfinite(tone_fn).any(axis=0).sum()),
              gdelt_days_with_tone=int(np.isfinite(tone_gd).sum()), gdelt_symbols=int(np.isfinite(tone_gd).any(axis=0).sum()),
              gdelt_complete_symbols=len(gd_complete), n_trade=int(panel["trade"].sum()),
              price_rows=int(np.isfinite(close).sum()))
    meta = save_panel(panel, qa, dict(fnspid=fn_meta, gdelt_status=gstatus, universe_n=len(uni), n_price_missing=len(missing)), cache)
    return panel, meta


def panel_hash(panel):
    h = hashlib.sha256()
    h.update(np.ascontiguousarray(panel["days"]).tobytes())
    h.update("|".join(str(s) for s in panel["symbols"]).encode("utf-8"))
    for k in ("close", "high", "low", "mkt_close", "tone_fn", "n_fn", "tone_gd"):
        h.update(np.ascontiguousarray(np.nan_to_num(panel[k], nan=-9.0)).tobytes())
    for k in ("ev_j", "ev_d0"):
        h.update(np.ascontiguousarray(panel[k]).tobytes())
    h.update("|".join(str(s) for s in panel["ev_timing"]).encode("utf-8"))
    h.update(np.ascontiguousarray(panel["trade"]).tobytes())
    return h.hexdigest()


def save_panel(panel, qa, meta_extra=None, cache=CACHE):
    path = os.path.join(cache, "panel.npz")
    _atomic_savez(path, days=panel["days"], symbols=np.array([str(s) for s in panel["symbols"]]),
                  close=panel["close"], high=panel["high"], low=panel["low"], volume=panel["volume"],
                  mkt_close=panel["mkt_close"], first_bar=panel["first_bar"], ev_j=panel["ev_j"], ev_d0=panel["ev_d0"],
                  ev_timing=np.array([str(s) for s in panel["ev_timing"]]), ev_acc=np.array([str(s) for s in panel["ev_acc"]]),
                  tone_fn=panel["tone_fn"], n_fn=panel["n_fn"], tone_gd=panel["tone_gd"], trade=panel["trade"],
                  cik=panel["cik"], first_bar_any=np.array([str(s) for s in panel["first_bar_any"]]))
    meta = dict(built_utc=_now(), sha256=panel_hash(panel), n_days=int(len(panel["days"])), n_symbols=int(len(panel["symbols"])),
                first_day=str(panel["days"][0]), last_day=str(panel["days"][-1]), qa=qa)
    meta.update(meta_extra or {})
    _atomic_write_json(os.path.join(cache, "panel_meta.json"), meta)
    return meta


def load_panel(cache=CACHE):
    path = os.path.join(cache, "panel.npz")
    if not os.path.exists(path):
        raise RuntimeError("找不到面板 %s(先跑 --fetch-* 與 --build)" % path)
    with np.load(path, allow_pickle=False) as z:
        p = {k: z[k].copy() for k in z.files}
    for k in ("symbols", "ev_timing", "ev_acc", "first_bar_any"):
        p[k] = p[k].astype(object)
    return p


def load_meta(cache=CACHE):
    with open(os.path.join(cache, "panel_meta.json"), encoding="utf-8") as f:
        return json.load(f)


def status(cache=CACHE):
    out = {}
    for name in ("universe.json", "events_raw.csv", "prices_state.json", "fnspid/meta.json", "panel_meta.json"):
        p = os.path.join(cache, name)
        out[name] = (os.path.getsize(p) if os.path.exists(p) else None)
    gd, gs = load_gdelt_daily(cache)
    out["gdelt_complete"] = sum(1 for s in gs.values() if s["complete"])
    out["gdelt_started"] = len(gs)
    print(json.dumps(out, ensure_ascii=False, indent=1))
    if os.path.exists(os.path.join(cache, "panel_meta.json")):
        m = load_meta(cache)
        print(json.dumps({k: m[k] for k in ("sha256", "n_days", "n_symbols", "first_day", "last_day", "qa")}, ensure_ascii=False, indent=1))


def print_universe():
    with open(TRADFI_LIST, encoding="utf-8") as f:
        pass
    ct_path = os.path.join(CACHE, "sec", "company_tickers.json")
    if not os.path.exists(ct_path):
        raise RuntimeError("先跑 --fetch-sec(需要 company_tickers.json)")
    with open(ct_path, encoding="utf-8") as f:
        ct = json.load(f)
    uni, excl = resolve_universe(load_bases(), ct, load_perp_vol())
    print("| base | SEC 代號 | CIK | 名稱 | GDELT 查詢 | 永續每小時成交額(千 USDT) | U_trade |")
    print("|---|---|---|---|---|---|---|")
    for u in uni:
        pv = u["perp_vol"]
        print("| %s | %s | %d | %s | `%s` | %s | %s |" % (u["base"], u["ticker"], u["cik"], u["title"].replace("|", "/"),
                                                     u["gdelt_query"].replace("|", "/"), ("%.0f" % (pv / 1000)) if np.isfinite(pv) else "—",
                                                     "✓" if u["trade"] else ""))
    print()
    print("排除(%d):" % len(excl))
    for e in excl:
        print("- %s:%s" % (e["base"], e["reason"]))


def _fake_company_tickers():
    rows = [("0000320193", "AAPL", "Apple Inc."), ("0000884394", "SPY", "SPDR S&P 500 ETF TRUST"), ("0001050446", "MSTR", "Strategy Inc"),
            ("0001050446", "STRC", "Strategy Inc"), ("0000021665", "CL", "COLGATE PALMOLIVE CO"), ("0001067983", "BRK-B", "BERKSHIRE HATHAWAY INC"),
            ("0001045810", "NVDA", "NVIDIA CORP"), ("0001415311", "UVXY", "ProShares Trust II")]
    return {str(i): dict(cik_str=int(c), ticker=t, title=n) for i, (c, t, n) in enumerate(rows)}


def selftest():
    fails = []
    n_total = [0]

    def check(name, cond):
        n_total[0] += 1
        print(("  ok   " if cond else "  FAIL ") + name)
        if not cond:
            fails.append(name)

    uni, excl = resolve_universe(["AAPL", "SPY", "MSTR", "STRC", "CL", "BRKB", "NVDA", "UVXY", "ZZZZ"], _fake_company_tickers(),
                                 {"AAPLUSDT": 633_000.0, "NVDAUSDT": 2_233_144.0, "MSTRUSDT": 100.0})
    got = [u["base"] for u in uni]
    check("universe 保留 AAPL/BRKB/MSTR/NVDA", got == ["AAPL", "BRKB", "MSTR", "NVDA"])
    reasons = {e["base"]: e["reason"] for e in excl}
    check("ETF/信託排除", reasons.get("SPY", "").startswith("etf_or_trust") and reasons.get("UVXY", "").startswith("etf_or_trust"))
    check("同 CIK 第二證券排除", reasons.get("STRC", "").startswith("duplicate_cik_of:MSTR"))
    check("撞名排除", reasons.get("CL", "").startswith("collision"))
    check("不在 SEC 表排除", reasons.get("ZZZZ") == "not_in_sec_company_tickers")
    check("BRKB → BRK-B", [u for u in uni if u["base"] == "BRKB"][0]["ticker"] == "BRK-B")
    tr = {u["base"]: u["trade"] for u in uni}
    check("U_trade 門檻 20 萬", tr == {"AAPL": True, "BRKB": False, "MSTR": False, "NVDA": True})
    check("DST:7 月 UTC 20:21 → ET 16:21", utc_to_et(datetime(2026, 8, 26, 20, 21)) == datetime(2026, 8, 26, 16, 21))
    check("標準時間:2 月 UTC 21:31 → ET 16:31", utc_to_et(datetime(2026, 2, 25, 21, 31)) == datetime(2026, 2, 25, 16, 31))
    check("DST 邊界:2026-03-08 06:59 UTC 仍是標準時間", utc_to_et(datetime(2026, 3, 8, 6, 59)) == datetime(2026, 3, 8, 1, 59))
    check("DST 邊界:2026-03-08 07:00 UTC 起日光", utc_to_et(datetime(2026, 3, 8, 7, 0)) == datetime(2026, 3, 8, 3, 0))
    check("DST 結束:2026-11-01 06:00 UTC 起標準", utc_to_et(datetime(2026, 11, 1, 6, 0)) == datetime(2026, 11, 1, 1, 0))
    td = np.array(["2026-08-24", "2026-08-25", "2026-08-26", "2026-08-27", "2026-08-28", "2026-08-31"], dtype="datetime64[D]")
    check("收盤後 → 下一交易日", event_day(datetime(2026, 8, 26, 20, 21), td) == (3, "post"))
    check("開盤前 → 當天", event_day(datetime(2026, 8, 26, 11, 0), td) == (2, "pre"))
    check("盤中 → 當天 intraday", event_day(datetime(2026, 8, 26, 15, 0), td) == (2, "intraday"))
    check("週五收盤後 → 週一", event_day(datetime(2026, 8, 28, 21, 0), td) == (5, "post"))
    check("週六 → 週一", event_day(datetime(2026, 8, 29, 12, 0), td) == (5, "post"))
    check("超出日曆 → None", event_day(datetime(2026, 8, 31, 21, 0), td)[0] is None)
    check("parse_acceptance", parse_acceptance("2026-08-26T20:21:19.000Z") == datetime(2026, 8, 26, 20, 21, 19))
    ev = pd.DataFrame(dict(base=["A", "A", "A", "B"], d0=[10, 12, 40, 12], acc_utc=["x", "y", "z", "w"]))
    dd = dedupe_events(ev)
    check("5 日內重複去掉", list(dd["d0"]) == [10, 40, 12])
    pos, neg = {"strong", "beat", "beats", "gains", "profit"}, {"loss", "losses", "weak", "litigation", "decline"}
    t, n = score_headline("Nvidia beats estimates on strong demand despite litigation", pos, neg)
    check("tone = (2−1)/3", abs(t - 1 / 3) < 1e-12 and n == 3)
    check("無字典字 → nan", math.isnan(score_headline("Shares of XYZ moved today", pos, neg)[0]))
    check("清單型標題排除", is_list_headline("46 Stocks Moving In Friday's Mid-Day Session") and is_list_headline("Stocks That Hit 52-Week Highs On Friday")
          and not is_list_headline("Apple raises guidance after record quarter"))
    hd = pd.DataFrame(dict(date_utc=["2020-06-05 06:30:54 UTC", "2020-06-05 10:00:00 UTC", "2020-06-05 11:00:00 UTC", "2020-06-06 01:00:00 UTC"],
                           base=["A", "A", "A", "A"], title=["Stocks That Hit 52-Week Highs", "A beats on strong profit", "A faces loss", "A sees gains"], publisher=["x"] * 4))
    dt = daily_tone_from_headlines(hd, pos, neg)
    check("每日 tone 彙總(清單型不計)", len(dt) == 2 and abs(float(dt.loc[dt["day"] == "2020-06-05", "tone"].iloc[0]) - 0.0) < 1e-12
          and int(dt.loc[dt["day"] == "2020-06-05", "n_scored"].iloc[0]) == 2 and int(dt.loc[dt["day"] == "2020-06-05", "n_total"].iloc[0]) == 2)
    tdays = np.array(["2020-06-05", "2020-06-08", "2020-06-09"], dtype="datetime64[D]")
    news = pd.DataFrame(dict(base=["A"] * 4, day=["2020-06-05", "2020-06-06", "2020-06-07", "2020-06-08"], tone=[1.0, 0.0, 0.5, 1.0]))
    al = align_news_to_tdays(news, tdays)
    ti, v, c = al["A"]
    check("對齊:週五歸週五、週六~週一歸週一", list(ti) == [0, 1] and abs(v[1] - 0.5) < 1e-12 and c[1] == 3)
    j = {"timeline": [{"series": "Average Tone", "data": [{"date": "20230101T000000Z", "value": -0.86}, {"date": "20230102T000000Z", "value": 0}]}]}
    g = parse_gdelt_timeline(j)
    check("GDELT 0 → NaN", len(g) == 2 and math.isnan(g["tone"].iloc[1]) and g["day"].iloc[0] == "2023-01-01")
    cov = chunks_cover({"20170101_20261231": dict(ok=True)}, "2017-01-01", "2026-09-30")
    cov2 = chunks_cover({"20170101_20181231": dict(ok=True), "20190101_20201231": dict(ok=True), "20210101_20261231": dict(ok=True)}, "2017-01-01", "2026-09-30")
    cov3 = chunks_cover({"20170101_20181231": dict(ok=True), "20210101_20261231": dict(ok=True)}, "2017-01-01", "2026-09-30")
    cov4 = chunks_cover({"20170101_20261231": dict(ok=False)}, "2017-01-01", "2026-09-30")
    check("GDELT 覆蓋判定:整段 / 分段相接 = 齊;有缺年 / 失敗 = 不齊", cov and cov2 and not cov3 and not cov4)
    ch = gdelt_chunks("2017-01-01", "2026-09-30", 2)
    check("GDELT 區段 5 段、尾段到 20260930", len(ch) == 5 and ch[0] == ("20170101000000", "20181231235959") and ch[-1] == ("20250101000000", "20260930235959"))
    check("GDELT 查詢表涵蓋 130 家、片語都 ≥ 5 字元", len(GDELT_QUERY) == 130 and all(q.startswith(('"', '(')) for q in GDELT_QUERY.values())
          and all(len(ph) >= 5 for q in GDELT_QUERY.values() for ph in re.findall(r'"([^"]+)"', q)))
    pnl = dict(days=np.array(["2020-01-02", "2020-01-03"], dtype="datetime64[D]"), symbols=np.array(["A"], dtype=object),
               close=np.array([[1.0], [1.1]]), high=np.array([[1.0], [1.2]]), low=np.array([[0.9], [1.0]]), mkt_close=np.array([3.0, 3.1]),
               tone_fn=np.array([[np.nan], [0.5]]), n_fn=np.zeros((2, 1)), tone_gd=np.full((2, 1), np.nan),
               ev_j=np.array([0]), ev_d0=np.array([1]), ev_timing=np.array(["post"], dtype=object), trade=np.array([True]))
    h1 = panel_hash(pnl)
    pnl["tone_fn"][1, 0] = 0.6
    check("panel_hash 對語調敏感", panel_hash(pnl) != h1)
    import tempfile
    with tempfile.TemporaryDirectory() as td_:
        raw = os.path.join(td_, "raw.csv")
        with open(raw, "w", encoding="utf-8", newline="") as f:
            w = csv.writer(f)
            w.writerow(["Date", "Article_title", "Stock_symbol", "Url", "Publisher", "Author", "Article", "Lsa_summary", "Luhn_summary", "Textrank_summary", "Lexrank_summary"])
            w.writerow(["2020-06-05 06:30:54 UTC", "A beats", "A", "u", "Benzinga", "", "long\ntext, with comma", "", "", "", ""])
            w.writerow(["2020-06-05 06:30:54 UTC", "A beats", "A", "u", "Benzinga", "", "dup", "", "", "", ""])
            w.writerow(["2020-06-05 07:30:54 UTC", "ZZ loss", "ZZ", "u", "Benzinga", "", "", "", "", "", ""])
            w.writerow(["2020-06-05 07:30:54 UTC", "BRK loss", "BRK-B", "u", "Benzinga", "", "", "", "", "", ""])
        n_all, n_keep, df = filter_fnspid(raw, ["A", "BRKB"], os.path.join(td_, "out.csv"), chunksize=2)
        check("FNSPID 過濾:4 列留 3、去重後 2、BRK-B → BRKB", n_all == 4 and n_keep == 3 and len(df) == 2 and set(df["base"]) == {"A", "BRKB"})
    print("selftest: %d 項失敗" % len(fails))
    print("equity_panel: %d/%d 通過" % (n_total[0] - len(fails), n_total[0]))
    return len(fails) == 0


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--list-universe", action="store_true")
    ap.add_argument("--fetch-sec", action="store_true")
    ap.add_argument("--fetch-prices", action="store_true")
    ap.add_argument("--fetch-fnspid", action="store_true")
    ap.add_argument("--keep-raw", action="store_true")
    ap.add_argument("--fetch-gdelt", action="store_true")
    ap.add_argument("--gdelt-minutes", type=float, default=None)
    ap.add_argument("--bases", type=str, default=None)
    ap.add_argument("--build", action="store_true")
    ap.add_argument("--status", action="store_true")
    a = ap.parse_args(argv)
    if a.selftest:
        return 0 if selftest() else 1
    if a.list_universe:
        print_universe()
    if a.fetch_sec:
        fetch_sec()
    if a.fetch_prices:
        fetch_prices()
    if a.fetch_fnspid:
        fetch_fnspid(keep_raw=a.keep_raw)
    if a.fetch_gdelt:
        fetch_gdelt(bases=a.bases.split(",") if a.bases else None, max_minutes=a.gdelt_minutes)
    if a.build:
        p, m = build_panel()
        print(json.dumps({k: m[k] for k in ("sha256", "n_days", "n_symbols", "first_day", "last_day", "qa")}, ensure_ascii=False, indent=1))
    if a.status:
        status()
    return 0


if __name__ == "__main__":
    sys.exit(main())
