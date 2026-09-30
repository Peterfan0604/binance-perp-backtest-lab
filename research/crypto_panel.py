#!/usr/bin/env python3
# -*- coding: utf-8 -*-
import sys

try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass

import argparse
import hashlib
import io
import json
import os
import re
import time
import uuid
import zipfile
from datetime import datetime, timezone

import numpy as np
import pandas as pd

try:
    import requests
except Exception:
    requests = None

HERE = os.path.dirname(os.path.abspath(__file__))
CACHE = os.path.join(HERE, "spot_cache", "crypto_xs")
FAPI = "https://fapi.binance.com"
S3 = "https://s3-ap-northeast-1.amazonaws.com/data.binance.vision"
VISION = "https://data.binance.vision"
ARCHIVE_PREFIX = "data/futures/um/monthly/klines/"
DAY_MS = 86_400_000
HOUR_MS = 3_600_000
KL_COLS = ["open_time", "open", "high", "low", "close", "volume", "close_time", "quote_volume"]
FUND_COLS = ["fundingTime", "fundingRate"]
KL_PACE = 0.35
FUND_PACE = 0.65
FRESH_MS = 12 * HOUR_MS
FUND_TOP_K = 100

STABLE_BASES = {"USDC", "BUSD", "TUSD", "FDUSD", "USDP", "DAI", "USDE", "USD1", "PYUSD", "XUSD", "BFUSD", "RLUSD", "U", "EUR", "EURI", "AEUR"}
GOLD_TOKEN_BASES = {"PAXG", "XAUT"}
OLD_INDEX = {"DEFIUSDT", "BTCDOMUSDT", "FOOTBALLUSDT", "BLUEBIRDUSDT", "DOTECOUSDT"}


def _now_ms():
    return int(time.time() * 1000)


def _day_str(day):
    return datetime.fromtimestamp(int(day) * 86400, tz=timezone.utc).strftime("%Y-%m-%d")


def _atomic_write_bytes(path, data):
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    tmp = "%s.tmp.%d.%s" % (path, os.getpid(), uuid.uuid4().hex)
    try:
        with open(tmp, "wb") as f:
            f.write(data)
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
    _atomic_write_bytes(path, json.dumps(obj, ensure_ascii=False, indent=1).encode("utf-8"))


def _atomic_write_df(path, df):
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    tmp = "%s.tmp.%d.%s" % (path, os.getpid(), uuid.uuid4().hex)
    try:
        df.to_csv(tmp, index=False)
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
        np.savez_compressed(tmp, **arrays)
        os.replace(tmp, path)
    finally:
        if os.path.exists(tmp):
            try:
                os.remove(tmp)
            except OSError:
                pass


def safe_name(symbol):
    if re.fullmatch(r"[A-Za-z0-9_]+", symbol):
        return symbol
    return "hex_" + symbol.encode("utf-8").hex()


_RE_PREFIX = re.compile(r"<CommonPrefixes><Prefix>([^<]+)</Prefix></CommonPrefixes>")
_RE_NEXT = re.compile(r"<NextMarker>([^<]+)</NextMarker>")
_RE_SETTLED = re.compile(r"(_?SETTLED)+$")


def parse_s3_listing(xml_text):
    names = [p.rstrip("/").split("/")[-1] for p in _RE_PREFIX.findall(xml_text)]
    truncated = "<IsTruncated>true</IsTruncated>" in xml_text
    m = _RE_NEXT.search(xml_text)
    if truncated and not m:
        raise RuntimeError("S3 listing 截斷但沒有 NextMarker(不可繼續,fail-loud)")
    return names, (m.group(1) if truncated else None)


def list_archive_symbols(http_text):
    out, marker = [], ""
    for _ in range(50):
        names, marker = parse_s3_listing(http_text(S3, {"delimiter": "/", "prefix": ARCHIVE_PREFIX, "marker": marker or ""}))
        out += names
        if marker is None:
            return sorted(set(out))
    raise RuntimeError("S3 listing 超過 50 頁(異常,fail-loud)")


def base_symbol(name):
    return _RE_SETTLED.sub("", name)


def classify(name, info):
    base = base_symbol(name)
    if "_" in base or not base.endswith("USDT") or len(base) <= 4:
        return "other"
    meta = info.get(name) or info.get(base)
    if meta:
        if meta.get("quoteAsset") != "USDT":
            return "other"
        ct, ut = meta.get("contractType"), meta.get("underlyingType")
        if ct == "TRADIFI_PERPETUAL":
            return "tradfi"
        if ct != "PERPETUAL":
            return "other"
        if ut == "INDEX":
            return "index"
        if ut != "COIN":
            return "tradfi"
    elif base in OLD_INDEX:
        return "index"
    if base in OLD_INDEX:
        return "index"
    b = base[:-4]
    if b in STABLE_BASES:
        return "stable"
    if b in GOLD_TOKEN_BASES:
        return "gold_token"
    return "crypto"


def build_roster(archive_names, ex_symbols):
    info = {s["symbol"]: s for s in ex_symbols}
    rows = []
    for nm in sorted(set(archive_names) | set(info)):
        meta = info.get(nm) or {}
        rows.append(dict(name=nm, base=base_symbol(nm), cls=classify(nm, info),
                         status=meta.get("status"), onboard=meta.get("onboardDate")))
    return rows


class InvalidSymbol(Exception):
    pass


INVALID_CODES = (-1121, -1122)


def http_json(url, params, retries=6, pause=1.5, session=None, sleep=time.sleep):
    last = None
    for a in range(retries):
        try:
            r = (session or requests).get(url, params=params, timeout=25)
        except Exception as e:
            last = type(e).__name__
            sleep(pause * (a + 1))
            continue
        if r.status_code == 200:
            return r.json()
        if r.status_code == 400:
            try:
                j = r.json()
            except Exception:
                j = {}
            if j.get("code") in INVALID_CODES:
                raise InvalidSymbol(str((params or {}).get("symbol")))
            last = "HTTP400 %s" % str(j)[:80]
            break
        if r.status_code in (418, 429):
            try:
                wait = float(r.headers.get("Retry-After") or 0)
            except Exception:
                wait = 0.0
            sleep(min(wait or pause * (a + 1) * 4, 120))
            last = "HTTP%d" % r.status_code
            continue
        if r.status_code >= 500:
            sleep(pause * (a + 1))
            last = "HTTP%d" % r.status_code
            continue
        last = "HTTP%d" % r.status_code
        break
    raise RuntimeError("請求失敗 %s %s (%s)" % (url, (params or {}).get("symbol", ""), last))


class Pacer:

    def __init__(self, getter, clock=time.time, sleep=time.sleep):
        self.getter, self.clock, self.sleep, self.last = getter, clock, sleep, {}

    @staticmethod
    def interval_for(url):
        if url.endswith("/klines"):
            return KL_PACE
        if url.endswith("/fundingRate"):
            return FUND_PACE
        return 0.0

    def __call__(self, url, params):
        gap = self.interval_for(url)
        if gap > 0:
            wait = self.last.get(url, -1e18) + gap - self.clock()
            if wait > 0:
                self.sleep(wait)
        try:
            return self.getter(url, params)
        finally:
            self.last[url] = self.clock()


def _http_text(url, params):
    r = requests.get(url, params=params, timeout=40)
    r.raise_for_status()
    return r.text


def fetch_klines_pages(symbol, start_ms, now_ms, getter, pace=0.0, sleep=time.sleep):
    rows, cur = [], max(1, int(start_ms))
    for _ in range(60):
        d = getter(FAPI + "/fapi/v1/klines", {"symbol": symbol, "interval": "1d", "startTime": cur, "limit": 1500})
        if not d:
            break
        rows += d
        cur = int(d[-1][0]) + DAY_MS
        if len(d) < 1500 or cur >= now_ms:
            break
        if pace:
            sleep(pace)
    return rows


def rows_to_kl_df(rows, now_ms):
    if not rows:
        return pd.DataFrame(columns=KL_COLS)
    a = [(int(r[0]), float(r[1]), float(r[2]), float(r[3]), float(r[4]), float(r[5]), int(r[6]), float(r[7])) for r in rows]
    df = pd.DataFrame(a, columns=KL_COLS)
    df = df.drop_duplicates("open_time", keep="last").sort_values("open_time").reset_index(drop=True)
    return df[df["close_time"] <= int(now_ms)].reset_index(drop=True)


def fetch_funding_pages(symbol, start_ms, now_ms, getter, pace=0.0, sleep=time.sleep, end_ms=None):
    rows, cur = [], max(1, int(start_ms))
    stop = int(now_ms) if end_ms is None else min(int(now_ms), int(end_ms) + 1)
    for _ in range(400):
        params = {"symbol": symbol, "startTime": cur, "limit": 1000}
        if end_ms is not None:
            params["endTime"] = int(end_ms)
        d = getter(FAPI + "/fapi/v1/fundingRate", params)
        if not d:
            break
        rows += d
        cur = int(d[-1]["fundingTime"]) + 1
        if len(d) < 1000 or cur >= stop:
            break
        if pace:
            sleep(pace)
    return rows


def parse_funding_archive_csv(text):
    out = []
    for ln in text.splitlines():
        parts = [x.strip() for x in ln.split(",")]
        if len(parts) < 3 or not parts[0].isdigit():
            continue
        out.append(dict(fundingTime=int(parts[0]), fundingRate=float(parts[2])))
    return out


def _month_range(first_ms, last_ms):
    a = datetime.fromtimestamp(int(first_ms) / 1000, tz=timezone.utc)
    b = datetime.fromtimestamp(int(last_ms) / 1000, tz=timezone.utc)
    y, m = a.year, a.month
    while (y, m) <= (b.year, b.month):
        yield y, m
        y, m = (y + 1, 1) if m == 12 else (y, m + 1)


def fetch_funding_archive(base, first_ms, last_ms, http_bytes, pace=0.0, sleep=time.sleep):
    rows = []
    for y, m in _month_range(first_ms, last_ms):
        url = "%s/data/futures/um/monthly/fundingRate/%s/%s-fundingRate-%04d-%02d.zip" % (VISION, base, base, y, m)
        b = http_bytes(url)
        if b is None:
            continue
        with zipfile.ZipFile(io.BytesIO(b)) as z:
            for nm in z.namelist():
                rows += parse_funding_archive_csv(z.read(nm).decode("utf-8", errors="replace"))
        if pace:
            sleep(pace)
    return [r for r in rows if int(first_ms) <= r["fundingTime"] <= int(last_ms)]


def _http_bytes(url):
    r = requests.get(url, timeout=40)
    if r.status_code == 404:
        return None
    r.raise_for_status()
    return r.content


def rows_to_fund_df(rows):
    if not rows:
        return pd.DataFrame(columns=FUND_COLS)
    df = pd.DataFrame([(int(r["fundingTime"]), float(r["fundingRate"])) for r in rows], columns=FUND_COLS)
    return df.drop_duplicates("fundingTime", keep="last").sort_values("fundingTime").reset_index(drop=True)


def _read_csv(path, cols):
    try:
        df = pd.read_csv(path)
        return df[cols] if all(c in df.columns for c in cols) else None
    except Exception:
        return None


def is_final(df, now_ms, min_idle_days=5):
    if df is None or not len(df):
        return False
    v = df["volume"].values > 0
    if not v.any():
        return (int(now_ms) - int(df["open_time"].iloc[-1])) >= min_idle_days * DAY_MS
    last_alive = int(df["open_time"].values[v][-1])
    return (int(now_ms) - last_alive) >= (min_idle_days + 1) * DAY_MS


def update_klines(symbol, now_ms, getter, state, cache=CACHE, pace=0.0, sleep=time.sleep):
    path = os.path.join(cache, "kl_1d", safe_name(symbol) + ".csv")
    st = state.setdefault(symbol, {})
    old = _read_csv(path, KL_COLS) if os.path.exists(path) else None
    if st.get("invalid"):
        return None, "invalid(cached)"
    if old is not None and len(old):
        if st.get("final"):
            return old, "final(cached)"
        if int(now_ms) - int(st.get("fetch_ms") or 0) < FRESH_MS:
            return old, "fresh(cached)"
    start = int(old["open_time"].iloc[-1]) if (old is not None and len(old)) else 1
    try:
        rows = fetch_klines_pages(symbol, start, now_ms, getter, pace=pace, sleep=sleep)
    except InvalidSymbol:
        st.update(invalid=True, fetch_ms=int(now_ms))
        return None, "invalid"
    new = rows_to_kl_df(rows, now_ms)
    if old is not None and len(old):
        df = pd.concat([old, new], ignore_index=True).drop_duplicates("open_time", keep="last") \
            .sort_values("open_time").reset_index(drop=True)
    else:
        df = new
    if not len(df):
        st.update(fetch_ms=int(now_ms))
        return None, "empty"
    _atomic_write_df(path, df)
    st.update(fetch_ms=int(now_ms), final=bool(is_final(df, now_ms)))
    return df, "fetched"


def update_funding(symbol, first_ms, now_ms, getter, state, kl_final=False, cache=CACHE, pace=0.0, sleep=time.sleep, last_ms=None,
                   archive_bytes=None):
    path = os.path.join(cache, "fund", safe_name(symbol) + ".csv")
    st = state.setdefault("fund:" + symbol, {})
    old = _read_csv(path, FUND_COLS) if os.path.exists(path) else None
    if old is not None and len(old):
        if st.get("final"):
            return old, "final(cached)"
        if int(now_ms) - int(st.get("fetch_ms") or 0) < FRESH_MS:
            return old, "fresh(cached)"
    start = (int(old["fundingTime"].iloc[-1]) + 1) if (old is not None and len(old)) else max(1, int(first_ms))
    via = "fetched"
    try:
        rows = fetch_funding_pages(symbol, start, now_ms, getter, pace=pace, sleep=sleep)
    except InvalidSymbol:
        rows = []
    base = base_symbol(symbol)
    if not rows and base != symbol and last_ms is not None and not (old is not None and len(old)):
        try:
            rows = fetch_funding_pages(base, max(1, int(first_ms)), now_ms, getter, pace=pace, sleep=sleep,
                                       end_ms=int(last_ms) + DAY_MS)
            via = "fetched(base)"
        except InvalidSymbol:
            rows = []
        if not rows and archive_bytes is not None:
            rows = fetch_funding_archive(base, max(1, int(first_ms)), int(last_ms) + DAY_MS, archive_bytes, pace=0.2 if pace else 0.0, sleep=sleep)
            via = "fetched(archive)"
    new = rows_to_fund_df(rows)
    if old is not None and len(old):
        df = pd.concat([old, new], ignore_index=True).drop_duplicates("fundingTime", keep="last") \
            .sort_values("fundingTime").reset_index(drop=True)
    else:
        df = new
    if not len(df):
        st.update(fetch_ms=int(now_ms))
        return None, "empty"
    _atomic_write_df(path, df)
    st.update(fetch_ms=int(now_ms), final=bool(kl_final), via=via)
    return df, via


def trim_alive(df):
    if df is None or not len(df):
        return pd.DataFrame(columns=KL_COLS), 0
    v = df["volume"].values > 0
    if not v.any():
        return df.iloc[0:0], 0
    i0 = int(np.argmax(v))
    i1 = len(v) - 1 - int(np.argmax(v[::-1]))
    return df.iloc[i0:i1 + 1].reset_index(drop=True), int((~v[i0:i1 + 1]).sum())


def round_hour(t_ms):
    return ((np.asarray(t_ms, dtype="int64") + HOUR_MS // 2) // HOUR_MS) * HOUR_MS


def fund_day_index(t_ms):
    return (round_hour(t_ms) - 1) // DAY_MS


def funding_daily(fund_df):
    if fund_df is None or not len(fund_df):
        return pd.Series(dtype=float)
    d = fund_day_index(fund_df["fundingTime"].values)
    return pd.Series(fund_df["fundingRate"].values.astype(float)).groupby(d).sum()


def build_panel_arrays(kl_by_symbol, fund_by_symbol):
    trimmed, qa = {}, dict(interior_zero_volume={}, empty=[], fund_gap_days={}, big_moves=[])
    for s in sorted(kl_by_symbol):
        sub, nz = trim_alive(kl_by_symbol[s])
        if not len(sub):
            qa["empty"].append(s)
            continue
        trimmed[s] = sub
        if nz:
            qa["interior_zero_volume"][s] = nz
    symbols = sorted(trimmed)
    if not symbols:
        raise RuntimeError("面板沒有任何存活符號(fail-loud)")
    d0 = min(int(trimmed[s]["open_time"].iloc[0]) // DAY_MS for s in symbols)
    d1 = max(int(trimmed[s]["open_time"].iloc[-1]) // DAY_MS for s in symbols)
    days = np.arange(d0, d1 + 1, dtype="int64")
    T, N = len(days), len(symbols)
    close = np.full((T, N), np.nan)
    qvol = np.full((T, N), np.nan)
    alive = np.zeros((T, N), dtype=bool)
    fund = np.full((T, N), np.nan)
    for j, s in enumerate(symbols):
        sub = trimmed[s]
        idx = (sub["open_time"].values // DAY_MS - d0).astype(int)
        close[idx, j] = sub["close"].values
        qvol[idx, j] = sub["quote_volume"].values
        alive[idx, j] = sub["volume"].values > 0
        f = fund_by_symbol.get(s)
        if f is not None and len(f):
            fd = funding_daily(f)
            a0, a1 = int(idx[0]), int(idx[-1])
            fi = (fd.index.values - d0).astype(int)
            keep = (fi >= a0) & (fi <= a1)
            col = np.full(T, np.nan)
            if keep.any():
                lo, hi = int(fi[keep].min()), int(fi[keep].max())
                col[fi[keep]] = fd.values[keep]
                gaps = int((hi - lo + 1) - keep.sum())
                if gaps:
                    qa["fund_gap_days"][s] = gaps
            fund[:, j] = col
        with np.errstate(divide="ignore", invalid="ignore"):
            r = close[1:, j] / close[:-1, j] - 1.0
        bad = np.where(np.isfinite(r) & (np.abs(r) > 5.0))[0]
        for i in bad:
            qa["big_moves"].append([s, _day_str(days[i + 1]), float(r[i])])
    return dict(days=days, symbols=np.array(symbols, dtype=object), close=close, qvol=qvol, alive=alive, fund=fund), qa


def panel_hash(panel):
    h = hashlib.sha256()
    h.update(np.ascontiguousarray(panel["days"]).tobytes())
    h.update("|".join(str(s) for s in panel["symbols"]).encode("utf-8"))
    for k in ("close", "qvol", "fund"):
        h.update(np.ascontiguousarray(np.nan_to_num(panel[k], nan=-9.0)).tobytes())
    h.update(np.ascontiguousarray(panel["alive"]).tobytes())
    return h.hexdigest()


def rolling_median_alive(qvol, alive, win, min_periods):
    x = pd.DataFrame(np.where(alive, qvol, np.nan))
    return x.rolling(int(win), min_periods=int(min_periods)).median().values


def universe_mask(panel, top_n=50, min_hist=60, vol_win=30):
    alive = panel["alive"]
    T, N = alive.shape
    hist = np.cumsum(alive, axis=0)
    med = rolling_median_alive(panel["qvol"], alive, vol_win, max(1, vol_win // 2))
    elig = alive & (hist >= int(min_hist)) & np.isfinite(med)
    score = np.where(elig, med, -np.inf)
    order = np.argsort(-score, axis=1, kind="stable")
    ranks = np.empty((T, N), dtype=int)
    ranks[np.arange(T)[:, None], order] = np.arange(N)[None, :]
    return elig & (ranks < int(top_n))


def save_panel(panel, qa, meta_extra=None, cache=CACHE):
    path = os.path.join(cache, "panel.npz")
    _atomic_savez(path, days=panel["days"], symbols=np.array([str(s) for s in panel["symbols"]]),
                  close=panel["close"], qvol=panel["qvol"], alive=panel["alive"], fund=panel["fund"])
    meta = dict(built_utc=datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
                sha256=panel_hash(panel), n_days=int(len(panel["days"])), n_symbols=int(len(panel["symbols"])),
                first_day=_day_str(panel["days"][0]), last_day=_day_str(panel["days"][-1]),
                n_with_funding=int(np.isfinite(panel["fund"]).any(axis=0).sum()), qa=qa)
    meta.update(meta_extra or {})
    _atomic_write_json(os.path.join(cache, "panel_meta.json"), meta)
    return meta


def load_panel(cache=CACHE):
    path = os.path.join(cache, "panel.npz")
    if not os.path.exists(path):
        raise RuntimeError("找不到面板 %s(先跑 python crypto_panel.py --fetch)" % path)
    with np.load(path, allow_pickle=False) as z:
        return dict(days=z["days"].copy(), symbols=z["symbols"].astype(object), close=z["close"].copy(), qvol=z["qvol"].copy(),
                    alive=z["alive"].copy(), fund=z["fund"].copy())


def load_meta(cache=CACHE):
    p = os.path.join(cache, "panel_meta.json")
    with open(p, encoding="utf-8") as f:
        return json.load(f)


def _load_state(cache):
    p = os.path.join(cache, "fetch_state.json")
    if os.path.exists(p):
        try:
            with open(p, encoding="utf-8") as f:
                return json.load(f)
        except Exception:
            return {}
    return {}


def _load_cached(cache, names, sub, cols):
    out = {}
    for s in names:
        p = os.path.join(cache, sub, safe_name(s) + ".csv")
        if os.path.exists(p):
            df = _read_csv(p, cols)
            if df is not None and len(df):
                out[s] = df
    return out


def run_fetch(cache=CACHE, fund_top_k=FUND_TOP_K, log=print, limit=None):
    if requests is None:
        raise RuntimeError("requests 不可用——抓取需本機連網")
    os.makedirs(cache, exist_ok=True)
    now = _now_ms()
    log("[1/4] 符號清單:歸檔目錄 + exchangeInfo")
    archive = list_archive_symbols(_http_text)
    ex = http_json(FAPI + "/fapi/v1/exchangeInfo", None)["symbols"]
    roster = build_roster(archive, ex)
    by_cls = {}
    for r in roster:
        by_cls.setdefault(r["cls"], []).append(r["name"])
    _atomic_write_json(os.path.join(cache, "symbols.json"),
                       dict(fetched_utc=datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
                            n_archive=len(archive), n_exchange_info=len(ex), roster=roster))
    log("      歸檔 %d、exchangeInfo %d;分類 %s" % (len(archive), len(ex), {k: len(v) for k, v in sorted(by_cls.items())}))
    crypto = sorted(by_cls.get("crypto", []))
    if limit:
        crypto = crypto[:int(limit)]
    state = _load_state(cache)
    paced = Pacer(http_json)
    log("[2/4] 日 K 線:%d 檔(每次請求間隔 %.2f 秒)" % (len(crypto), KL_PACE))
    kl, acts, errors = {}, {}, []
    for i, s in enumerate(crypto):
        try:
            df, act = update_klines(s, now, paced, state, cache=cache)
        except RuntimeError as e:
            df, act = None, "error"
            errors.append([s, str(e)[-120:]])
        acts[act] = acts.get(act, 0) + 1
        if df is not None and len(df):
            kl[s] = df
        if (i + 1) % 50 == 0 or i + 1 == len(crypto):
            _atomic_write_json(os.path.join(cache, "fetch_state.json"), state)
            log("      %d / %d  %s" % (i + 1, len(crypto), acts))
    if len(errors) > max(5, len(crypto) // 100):
        raise RuntimeError("K 線抓取失敗 %d 檔(> 1%%),面板不可信,fail-loud:%s" % (len(errors), errors[:8]))
    panel0, _ = build_panel_arrays(kl, {})
    ever = universe_mask(panel0, top_n=fund_top_k).any(axis=0)
    need = [str(s) for s, e in zip(panel0["symbols"], ever) if e]
    log("[3/4] 資金費:曾進成交額前 %d 名者 %d 檔(每次間隔 %.2f 秒)" % (fund_top_k, len(need), FUND_PACE))
    facts, ferrors = {}, []
    for i, s in enumerate(need):
        sub, _ = trim_alive(kl[s])
        first, last = int(sub["open_time"].iloc[0]), int(sub["open_time"].iloc[-1])
        try:
            _, act = update_funding(s, first, now, paced, state, kl_final=bool(state.get(s, {}).get("final")), cache=cache, last_ms=last,
                                    archive_bytes=_http_bytes)
        except RuntimeError as e:
            act = "error"
            ferrors.append([s, str(e)[-120:]])
        facts[act] = facts.get(act, 0) + 1
        if (i + 1) % 25 == 0 or i + 1 == len(need):
            _atomic_write_json(os.path.join(cache, "fetch_state.json"), state)
            log("      %d / %d  %s" % (i + 1, len(need), facts))
    if ferrors:
        raise RuntimeError("資金費抓取失敗 %d 檔(carry 訊號不可缺),fail-loud;重跑 --fetch 會續抓:%s" % (len(ferrors), ferrors[:8]))
    if facts.get("empty"):
        log("      ⚠ 資金費查無資料 %d 檔(xs_lab 會檢查 universe 成員的覆蓋率,不足 99%% 即 fail-loud)" % facts["empty"])
    log("[4/4] 建面板")
    return run_build(cache=cache, log=log, roster_summary={k: len(v) for k, v in sorted(by_cls.items())},
                     fetch_errors=errors)


def run_build(cache=CACHE, log=print, roster_summary=None, fetch_errors=None):
    with open(os.path.join(cache, "symbols.json"), encoding="utf-8") as f:
        roster = json.load(f)["roster"]
    crypto = [r["name"] for r in roster if r["cls"] == "crypto"]
    kl = _load_cached(cache, crypto, "kl_1d", KL_COLS)
    fund = _load_cached(cache, crypto, "fund", FUND_COLS)
    panel, qa = build_panel_arrays(kl, fund)
    excluded = {}
    for r in roster:
        if r["cls"] != "crypto":
            excluded.setdefault(r["cls"], []).append(r["name"])
    meta = save_panel(panel, qa, meta_extra=dict(
        roster_summary=roster_summary or {}, n_crypto_roster=len(crypto), n_crypto_with_klines=len(kl),
        kline_fetch_errors=fetch_errors or [],
        excluded_counts={k: len(v) for k, v in sorted(excluded.items())},
        excluded_index=sorted(excluded.get("index", [])), excluded_stable=sorted(excluded.get("stable", [])),
        excluded_gold_token=sorted(excluded.get("gold_token", []))), cache=cache)
    log("      面板 %d 日 × %d 檔(%s ~ %s),有資金費 %d 檔,sha256 %s" % (
        meta["n_days"], meta["n_symbols"], meta["first_day"], meta["last_day"], meta["n_with_funding"], meta["sha256"][:12]))
    return meta


def status(cache=CACHE):
    panel = load_panel(cache)
    meta = load_meta(cache)
    print("面板:%d 日 × %d 檔,%s ~ %s,sha256 %s,建於 %s" % (
        meta["n_days"], meta["n_symbols"], meta["first_day"], meta["last_day"], meta["sha256"][:12], meta["built_utc"]))
    for top in (30, 50, 100):
        u = universe_mask(panel, top_n=top)
        cnt = u.sum(axis=1)
        hit = cnt >= min(20, top)
        first = _day_str(panel["days"][int(np.argmax(hit))]) if hit.any() else "未達"
        print("  前 %3d 名 universe:每日檔數 中位 %d、最大 %d;首次 ≥ %d 檔 = %s;曾入選 %d 檔" % (
            top, int(np.median(cnt[cnt > 0])) if (cnt > 0).any() else 0, int(cnt.max()), min(20, top),
            first, int(u.any(axis=0).sum())))
    last_alive = np.array([np.where(panel["alive"][:, j])[0][-1] for j in range(len(panel["symbols"]))])
    dead = int((last_alive < len(panel["days"]) - 8).sum())
    print("  已下市(末筆有量距面板末日 > 7 天):%d 檔;區間內零量日 %d 檔;資金費缺日 %d 檔;單日 |報酬| > 500%%:%d 筆" % (
        dead, len(meta["qa"]["interior_zero_volume"]), len(meta["qa"]["fund_gap_days"]), len(meta["qa"]["big_moves"])))


def _kl_rows(day0, closes, vols, step=DAY_MS):
    rows = []
    for i, (c, v) in enumerate(zip(closes, vols)):
        ot = (day0 + i) * DAY_MS
        rows.append([ot, str(c), str(c * 1.01), str(c * 0.99), str(c), str(v), ot + step - 1, str(v * c), 1, "0", "0", "0"])
    return rows


def selftest():
    import tempfile
    res = []

    def check(name, ok, detail=""):
        res.append(bool(ok))
        print("  %s %s%s" % ("✅" if ok else "❌", name, (" — %s" % (detail,)) if (detail != "" and not ok) else ""))

    page1 = ("<ListBucketResult><IsTruncated>true</IsTruncated><NextMarker>data/futures/um/monthly/klines/BBBUSDT/</NextMarker>"
             "<CommonPrefixes><Prefix>data/futures/um/monthly/klines/AAAUSDT/</Prefix></CommonPrefixes>"
             "<CommonPrefixes><Prefix>data/futures/um/monthly/klines/BBBUSDT/</Prefix></CommonPrefixes></ListBucketResult>")
    page2 = ("<ListBucketResult><IsTruncated>false</IsTruncated>"
             "<CommonPrefixes><Prefix>data/futures/um/monthly/klines/CCCUSDTSETTLED/</Prefix></CommonPrefixes></ListBucketResult>")
    n1, m1 = parse_s3_listing(page1)
    check("S3 listing:目錄名與下一頁 marker", n1 == ["AAAUSDT", "BBBUSDT"] and m1.endswith("BBBUSDT/"), (n1, m1))
    n2, m2 = parse_s3_listing(page2)
    check("S3 listing:最後一頁 marker = None", n2 == ["CCCUSDTSETTLED"] and m2 is None)
    try:
        parse_s3_listing("<IsTruncated>true</IsTruncated>")
        check("S3 listing:截斷卻沒有 NextMarker → fail-loud", False)
    except RuntimeError:
        check("S3 listing:截斷卻沒有 NextMarker → fail-loud", True)
    calls = []

    def fake_text(url, params):
        calls.append(params["marker"])
        return page1 if not params["marker"] else page2
    check("list_archive_symbols:分頁帶 marker、去重排序", list_archive_symbols(fake_text) == ["AAAUSDT", "BBBUSDT", "CCCUSDTSETTLED"]
          and calls == ["", "data/futures/um/monthly/klines/BBBUSDT/"], calls)

    check("base_symbol:SETTLED 尾綴(含重複與底線)", base_symbol("AERGOUSDTSETTLEDSETTLED") == "AERGOUSDT"
          and base_symbol("ICPUSDT_SETTLED") == "ICPUSDT" and base_symbol("BTCUSDT") == "BTCUSDT")
    info = {
        "BTCUSDT": dict(symbol="BTCUSDT", quoteAsset="USDT", contractType="PERPETUAL", underlyingType="COIN"),
        "XAUUSDT": dict(symbol="XAUUSDT", quoteAsset="USDT", contractType="TRADIFI_PERPETUAL", underlyingType="COMMODITY"),
        "BTCDOMUSDT": dict(symbol="BTCDOMUSDT", quoteAsset="USDT", contractType="PERPETUAL", underlyingType="INDEX"),
        "USDCUSDT": dict(symbol="USDCUSDT", quoteAsset="USDT", contractType="PERPETUAL", underlyingType="COIN"),
        "PAXGUSDT": dict(symbol="PAXGUSDT", quoteAsset="USDT", contractType="PERPETUAL", underlyingType="COIN"),
        "BTCUSDC": dict(symbol="BTCUSDC", quoteAsset="USDC", contractType="PERPETUAL", underlyingType="COIN"),
        "ETHUSDT_261225": dict(symbol="ETHUSDT_261225", quoteAsset="USDT", contractType="CURRENT_QUARTER", underlyingType="COIN"),
        "SPACEXUSDT": dict(symbol="SPACEXUSDT", quoteAsset="USDT", contractType="PERPETUAL", underlyingType="PREMARKET"),
        "PUMPUSDT": dict(symbol="PUMPUSDT", quoteAsset="USDT", contractType="PERPETUAL", underlyingType="COIN"),
    }
    table = [("BTCUSDT", "crypto"), ("XAUUSDT", "tradfi"), ("BTCDOMUSDT", "index"), ("USDCUSDT", "stable"),
             ("PAXGUSDT", "gold_token"), ("BTCUSDC", "other"), ("ETHUSDT_261225", "other"), ("SPACEXUSDT", "tradfi"),
             ("LUNAUSDT", "crypto"), ("FOOTBALLUSDT", "index"), ("PUMPUSDTSETTLED", "crypto"), ("AERGOUSDTSETTLEDSETTLED", "crypto"),
             ("ICPUSDT_SETTLED", "crypto"), ("BTCBUSD", "other"), ("BTCUSDT_210326", "other"), ("USDT", "other")]
    got = [(n, classify(n, info)) for n, _ in table]
    check("classify 決策表(16 列)", got == table, [g for g, t in zip(got, table) if g != t])
    ros = build_roster(["LUNAUSDT", "BTCUSDT", "FOOTBALLUSDT"], list(info.values()))
    check("build_roster:歸檔 ∪ exchangeInfo、只有 crypto 進面板", sorted(r["name"] for r in ros if r["cls"] == "crypto") == ["BTCUSDT", "LUNAUSDT", "PUMPUSDT"]
          and len(ros) == len(set(["LUNAUSDT", "BTCUSDT", "FOOTBALLUSDT"]) | set(info)))

    class R:
        def __init__(self, code, js=None, headers=None):
            self.status_code, self._js, self.headers = code, js, headers or {}

        def json(self):
            if self._js is None:
                raise ValueError("no json")
            return self._js

    class Sess:
        def __init__(self, seq):
            self.seq, self.n = list(seq), 0

        def get(self, url, params=None, timeout=None):
            self.n += 1
            x = self.seq.pop(0)
            if isinstance(x, Exception):
                raise x
            return x
    slept = []
    try:
        http_json("u", {"symbol": "AERGOUSDT"}, session=Sess([R(400, {"code": -1121, "msg": "Invalid symbol."})]), sleep=slept.append)
        check("http_json:-1121 → InvalidSymbol(不重試)", False)
    except InvalidSymbol:
        check("http_json:-1121 → InvalidSymbol(不重試)", slept == [])
    try:
        http_json("u", {"symbol": "GAIBUSDT"}, session=Sess([R(400, {"code": -1122, "msg": "Invalid symbol status."})]), sleep=slept.append)
        check("http_json:-1122(尚未開始交易)→ InvalidSymbol", False)
    except InvalidSymbol:
        check("http_json:-1122(尚未開始交易)→ InvalidSymbol", True)
    s = Sess([R(429, None, {"Retry-After": "3"}), ConnectionError("x"), R(503), R(200, [1, 2])])
    check("http_json:429(Retry-After)/ 連線錯 / 5xx 重試後成功", http_json("u", {}, session=s, sleep=slept.append) == [1, 2] and s.n == 4 and slept[0] == 3.0, slept)
    try:
        http_json("u", {"symbol": "X"}, session=Sess([R(403)]), sleep=slept.append)
        check("http_json:其他 4xx → fail-loud", False)
    except RuntimeError:
        check("http_json:其他 4xx → fail-loud", True)

    clk = [100.0]
    waits = []

    def fake_sleep(x):
        waits.append(round(x, 3))
        clk[0] += x
    pc = Pacer(lambda url, params: url, clock=lambda: clk[0], sleep=fake_sleep)
    pc(FAPI + "/fapi/v1/klines", {})
    pc(FAPI + "/fapi/v1/klines", {})
    clk[0] += 10
    pc(FAPI + "/fapi/v1/klines", {})
    pc(FAPI + "/fapi/v1/fundingRate", {})
    pc(FAPI + "/fapi/v1/fundingRate", {})
    pc(FAPI + "/fapi/v1/exchangeInfo", {})
    pc(FAPI + "/fapi/v1/exchangeInfo", {})
    check("Pacer:每次請求都隔開(klines 0.35 / fundingRate 0.65),跨符號也算", waits == [KL_PACE, FUND_PACE], waits)

    now = 20000 * DAY_MS + 5 * HOUR_MS
    full = _kl_rows(17000, [1.0 + 0.001 * i for i in range(3000)], [10.0] * 3000)
    seen = []

    def kl_getter(url, params):
        seen.append(dict(params))
        st = params["startTime"]
        return [r for r in full if r[0] >= st][:1500]
    rows = fetch_klines_pages("X", 0, now, kl_getter)
    check("fetch_klines_pages:startTime 不為 0、滿頁續抓、空頁停", seen[0]["startTime"] == 1 and len(seen) == 3 and len(rows) == 3000
          and seen[1]["startTime"] == full[1499][0] + DAY_MS, [p["startTime"] for p in seen])
    part = _kl_rows(19990, [1.0] * 11, [5.0] * 11)
    df = rows_to_kl_df(part + part[:2], now)
    check("rows_to_kl_df:去重、丟掉未收盤的最後一根", len(df) == 10 and int(df["open_time"].iloc[-1]) == 19999 * DAY_MS, len(df))

    raw = rows_to_kl_df(_kl_rows(19000, [1, 1, 2, 3, 3, 4, 4, 4], [0, 5, 5, 0, 5, 5, 0, 0]), now)
    sub, nz = trim_alive(raw)
    check("trim_alive:首尾零量根裁掉、區間內零量根計數", len(sub) == 5 and nz == 1 and int(sub["open_time"].iloc[0]) == 19001 * DAY_MS, (len(sub), nz))
    check("trim_alive:全無成交 → 空", len(trim_alive(rows_to_kl_df(_kl_rows(19000, [1, 1], [0, 0]), now))[0]) == 0)
    check("is_final:末筆有量距今 ≥ 6 天 → 已下市;近期有量 → 否", is_final(raw, 19005 * DAY_MS + 8 * DAY_MS) and not is_final(raw, 19005 * DAY_MS + 2 * DAY_MS))

    d = 19500
    ts = np.array([d * DAY_MS + 6, d * DAY_MS + 8 * HOUR_MS, d * DAY_MS + 16 * HOUR_MS - 3, (d + 1) * DAY_MS, (d + 1) * DAY_MS + 4 * HOUR_MS + 12])
    got = fund_day_index(ts).tolist()
    check("fund_day_index:00:00(含毫秒抖動)歸前一天、08:00 / 16:00 歸當天", got == [d - 1, d, d, d, d + 1], got)
    fdf = pd.DataFrame({"fundingTime": ts, "fundingRate": [0.001, 0.0002, 0.0003, 0.0004, -0.002]})
    fd = funding_daily(fdf)
    check("funding_daily:同日加總(8h 與 4h 間隔都適用)", abs(fd[d] - 0.0009) < 1e-12 and abs(fd[d - 1] - 0.001) < 1e-12 and abs(fd[d + 1] + 0.002) < 1e-12)

    kA = rows_to_kl_df(_kl_rows(19000, [10 + i for i in range(200)], [100.0] * 200), now)
    kB = rows_to_kl_df(_kl_rows(19050, [5.0] * 100 + [5.0] * 30, [50.0] * 100 + [0.0] * 30), now)
    kC = rows_to_kl_df(_kl_rows(19100, [2.0] * 100, [300.0] * 100), now)
    fA = pd.DataFrame({"fundingTime": [(19000 + i) * DAY_MS + h * HOUR_MS for i in range(200) for h in (8, 16, 24)],
                       "fundingRate": [0.0001] * 600})
    panel, qa = build_panel_arrays({"AAA": kA, "BBB": kB, "CCC": kC}, {"AAA": fA})
    jA, jB, jC = [list(panel["symbols"]).index(x) for x in ("AAA", "BBB", "CCC")]
    check("面板:形狀、日序連續", panel["close"].shape == (200, 3) and int(panel["days"][0]) == 19000 and int(panel["days"][-1]) == 19199)
    check("面板:下市後的零量平盤根不算存活", panel["alive"][:, jB].sum() == 100 and not panel["alive"][150:, jB].any() and np.isnan(panel["close"][150:, jB]).all())
    check("面板:資金費依歸日規則加總、沒抓的符號 = NaN", abs(panel["fund"][10, jA] - 0.0003) < 1e-12 and np.isnan(panel["fund"][:, jC]).all()
          and abs(np.nansum(panel["fund"][:, jA]) - 0.06) < 1e-9, float(np.nansum(panel["fund"][:, jA])))
    fgap = fA[(fA["fundingTime"] < 19100 * DAY_MS) | (fA["fundingTime"] > 19103 * DAY_MS)]
    p2, qa2 = build_panel_arrays({"AAA": kA}, {"AAA": fgap})
    check("面板:資金費覆蓋區間內缺日 → NaN 並計數(不補 0)", qa2["fund_gap_days"].get("AAA", 0) >= 2 and np.isnan(p2["fund"][101, 0])
          and np.isfinite(p2["fund"][99, 0]) and np.isfinite(p2["fund"][104, 0]), qa2["fund_gap_days"])
    kD = rows_to_kl_df(_kl_rows(19000, [1.0, 1.0, 9.0, 9.0], [1.0] * 4), now)
    _, qa3 = build_panel_arrays({"DDD": kD}, {})
    check("面板 QA:單日 |報酬| > 500% 列出", len(qa3["big_moves"]) == 1 and qa3["big_moves"][0][0] == "DDD")
    check("panel_hash:決定性、改一格就變", panel_hash(panel) == panel_hash(build_panel_arrays({"AAA": kA, "BBB": kB, "CCC": kC}, {"AAA": fA})[0])
          and panel_hash(panel) != panel_hash(dict(panel, close=np.where(np.arange(200)[:, None] == 7, panel["close"] + 1, panel["close"]))))

    u = universe_mask(panel, top_n=2, min_hist=60, vol_win=30)
    check("universe:歷史不足 60 天不入選", not u[:59, jA].any() and u[59, jA])
    check("universe:每日最多 top_n 檔、下市後不入選", int(u.sum(axis=1).max()) == 2 and not u[150:, jB].any())
    check("universe:依成交額中位數排名(A、C 贏過 B)", u[165, jA] and u[165, jC] and not u[165, jB] and u[120, jA] and u[120, jB])
    cut = 140
    pc = dict(panel, close=panel["close"][:cut], qvol=panel["qvol"][:cut], alive=panel["alive"][:cut], fund=panel["fund"][:cut], days=panel["days"][:cut])
    check("universe:無未來函數(截斷後的結果 = 全段結果的前綴)", np.array_equal(universe_mask(pc, top_n=2), u[:cut]))

    with tempfile.TemporaryDirectory() as td:
        state = {}
        n_call = [0]

        def g1(url, params):
            n_call[0] += 1
            st = params["startTime"]
            return [r for r in full[:100] if r[0] >= st][:1500]
        t0 = (17000 + 100) * DAY_MS + HOUR_MS
        df1, a1 = update_klines("X", t0, g1, state, cache=td, pace=0)
        df1b, a1b = update_klines("X", t0 + HOUR_MS, g1, state, cache=td, pace=0)
        check("update_klines:首次全抓、12 小時內直接用快取", a1 == "fetched" and len(df1) == 100 and a1b == "fresh(cached)" and n_call[0] == 1, (a1, a1b, n_call[0]))

        def g2(url, params):
            n_call[0] += 1
            st = params["startTime"]
            return [r for r in full[:130] if r[0] >= st][:1500]
        t1 = (17000 + 130) * DAY_MS + HOUR_MS
        df2, a2 = update_klines("X", t1, g2, state, cache=td, pace=0)
        check("update_klines:過期後只抓缺口並合併", a2 == "fetched" and len(df2) == 130 and df2["open_time"].is_unique, (a2, len(df2)))
        t2 = t1 + 30 * DAY_MS
        df3, a3 = update_klines("X", t2, g2, state, cache=td, pace=0)
        calls_before = n_call[0]
        df4, a4 = update_klines("X", t2 + 40 * DAY_MS, g2, state, cache=td, pace=0)
        check("update_klines:判定已下市後不再打 API", state["X"].get("final") is True and a4 == "final(cached)" and n_call[0] == calls_before, (a3, a4))

        def g_inv(url, params):
            raise InvalidSymbol("AERGOUSDT")
        dfi, ai = update_klines("AERGOUSDT", t0, g_inv, state, cache=td, pace=0)
        dfi2, ai2 = update_klines("AERGOUSDT", t0 + 99 * DAY_MS, g_inv, state, cache=td, pace=0)
        check("update_klines:-1121 記為 invalid、之後不重試", dfi is None and ai == "invalid" and ai2 == "invalid(cached)")
        frows = [dict(symbol="X", fundingTime=17000 * DAY_MS + i * 8 * HOUR_MS, fundingRate="0.0001") for i in range(2500)]
        fseen = []

        def gf(url, params):
            fseen.append(params["startTime"])
            return [r for r in frows if r["fundingTime"] >= params["startTime"]][:1000]
        fdf1, fa1 = update_funding("X", 0, frows[-1]["fundingTime"] + 1, gf, state, cache=td, pace=0)
        check("update_funding:startTime ≥ 1、分頁抓完", fa1 == "fetched" and len(fdf1) == 2500 and fseen[0] == 1 and len(fseen) == 3, fseen)
        old_rows = [dict(symbol="BNXUSDT", fundingTime=18000 * DAY_MS + i * 8 * HOUR_MS, fundingRate="0.0002") for i in range(900)]
        qseen = []

        def gs(url, params):
            qseen.append((params["symbol"], params.get("endTime")))
            if params["symbol"] != "BNXUSDT":
                return []
            return [r for r in old_rows if params["startTime"] <= r["fundingTime"] <= params.get("endTime", 10 ** 18)][:1000]
        f_old, a_old = update_funding("BNXUSDTSETTLED", 18000 * DAY_MS, 19000 * DAY_MS, gs, state, kl_final=True, cache=td, pace=0,
                                      last_ms=18000 * DAY_MS + 99 * DAY_MS)
        check("update_funding:…SETTLED 查不到 → 用原名 + 存活時間窗再查", a_old == "fetched(base)" and len(f_old) == 301
              and qseen[0][0] == "BNXUSDTSETTLED" and qseen[1] == ("BNXUSDT", 18100 * DAY_MS)
              and int(f_old["fundingTime"].iloc[-1]) <= 18100 * DAY_MS, (a_old, None if f_old is None else len(f_old), qseen))
        def mkzip(y, m, n=5, header=True):
            t0 = int(datetime(y, m, 1, tzinfo=timezone.utc).timestamp() * 1000)
            body = ("calc_time,funding_interval_hours,last_funding_rate\n" if header else "") + "".join(
                "%d,8,0.0001\n" % (t0 + i * 8 * HOUR_MS + 7) for i in range(n))
            bio = io.BytesIO()
            with zipfile.ZipFile(bio, "w") as z:
                z.writestr("LITUSDT-fundingRate-%04d-%02d.csv" % (y, m), body)
            return bio.getvalue()
        urls = []

        def ab(url):
            urls.append(url.rsplit("/", 1)[-1])
            if "2021-03" in url:
                return None
            y, m = int(url[-11:-7]), int(url[-6:-4])
            return mkzip(y, m, header=(m != 4))
        t_a = int(datetime(2021, 2, 18, tzinfo=timezone.utc).timestamp() * 1000)
        t_b = int(datetime(2021, 5, 1, 8, tzinfo=timezone.utc).timestamp() * 1000)
        f_ar, a_ar = update_funding("LITUSDTSETTLED", t_a, 19000 * DAY_MS, lambda u, p_: [], state, kl_final=True, cache=td, pace=0,
                                    last_ms=t_b - DAY_MS, archive_bytes=ab)
        check("update_funding:API 兩種名稱都查不到 → 歸檔月檔(逐月、404 跳過、有無表頭皆可、只留時間窗內)",
              a_ar == "fetched(archive)" and urls == ["LITUSDT-fundingRate-2021-0%d.zip" % k for k in (2, 3, 4, 5)]
              and len(f_ar) == 5 + 1 and int(f_ar["fundingTime"].iloc[-1]) <= t_b, (a_ar, urls, None if f_ar is None else len(f_ar)))
        check("parse_funding_archive_csv:表頭 / 空行略過", parse_funding_archive_csv("calc_time,funding_interval_hours,last_funding_rate\n\n1654041600000,8,0.0001\n")
              == [dict(fundingTime=1654041600000, fundingRate=0.0001)])
        f_none, a_none = update_funding("XYZUSDT", 18000 * DAY_MS, 19000 * DAY_MS, gs, state, cache=td, pace=0, last_ms=18100 * DAY_MS)
        check("update_funding:一般符號查不到 → empty(不拿別的符號頂替)", f_none is None and a_none == "empty")
        meta = save_panel(panel, qa, cache=td)
        back = load_panel(td)
        check("save / load 面板往返:雜湊一致", panel_hash(back) == meta["sha256"] == load_meta(td)["sha256"])

    ok = all(res)
    print("crypto_panel: %d/%d 通過" % (sum(res), len(res)))
    return ok


def main(argv=None):
    ap = argparse.ArgumentParser(description="幣安 USDT-M 加密永續日線面板(含已下市)")
    ap.add_argument("--fetch", action="store_true", help="抓清單 + K 線 + 資金費 + 建面板")
    ap.add_argument("--build", action="store_true", help="只用快取重建面板")
    ap.add_argument("--status", action="store_true")
    ap.add_argument("--fund-top", type=int, default=FUND_TOP_K)
    ap.add_argument("--limit", type=int, default=None, help="只抓前 N 檔(除錯用)")
    ap.add_argument("--cache-dir", default=CACHE)
    ap.add_argument("--selftest", action="store_true")
    a = ap.parse_args(argv)
    if a.selftest:
        return 0 if selftest() else 1
    if a.fetch:
        run_fetch(cache=a.cache_dir, fund_top_k=a.fund_top, limit=a.limit)
        status(a.cache_dir)
        return 0
    if a.build:
        run_build(cache=a.cache_dir)
        status(a.cache_dir)
        return 0
    if a.status:
        status(a.cache_dir)
        return 0
    ap.print_help()
    return 0


if __name__ == "__main__":
    sys.exit(main())
