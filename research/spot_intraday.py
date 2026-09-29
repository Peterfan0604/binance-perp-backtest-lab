#!/usr/bin/env python3
# -*- coding: utf-8 -*-
import sys

try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass

import argparse
import io
import json
import os
import re
import shutil
import tempfile
import time
import uuid
import zipfile
from datetime import datetime, timezone

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

SPOT_ROOT = os.path.join(HERE, "spot_cache")
INTRADAY_DIR = os.path.join(SPOT_ROOT, "intraday")
RAW_HD_DIR = os.path.join(SPOT_ROOT, "raw_histdata")
CANON_COLS = ["open_time", "open", "high", "low", "close", "volume", "close_time"]
STEP_MS = {"15m": 900_000, "1h": 3_600_000, "4h": 14_400_000, "1d": 86_400_000}
INTERVALS = ("15m", "1h")
DAY_MS = 86_400_000
HD_TZ_OFFSET_MS = 5 * 3_600_000
HD_TZ_OFFSET_SUMMER_MS = 4 * 3_600_000
MAX_GAP_DAYS = 14
HD_PAGE = "https://www.histdata.com/download-free-forex-historical-data/?/ascii/1-minute-bar-quotes/{pair}/{period}"
HD_POST = "https://www.histdata.com/get.php"
BN_SPOT_KLINES = "https://api.binance.com/api/v3/klines"

PROXIES = {
    "HD_XAUUSD":   dict(source="histdata", pair="XAUUSD", perp="XAUUSDT", start_year=2009,
                        session="~23h×5d(OTC 黃金,紐約 17:00 休市)", note="黃金現貨 OTC 報價"),
    "HD_XAGUSD":   dict(source="histdata", pair="XAGUSD", perp="XAGUSDT", start_year=2009,
                        session="~23h×5d(OTC 白銀)", note="白銀現貨 OTC 報價"),
    "HD_WTIUSD":   dict(source="histdata", pair="WTIUSD", perp="CLUSDT", start_year=2010,
                        session="~23h×5d(WTI CFD)", note="WTI 原油 CFD(換月可能留跳空,見 QA PRICE_ANOMALY)"),
    "HD_BCOUSD":   dict(source="histdata", pair="BCOUSD", perp="BZUSDT", start_year=2010,
                        session="~22h×5d(Brent CFD)", note="Brent 原油 CFD(換月可能留跳空,見 QA PRICE_ANOMALY)"),
    "HD_NSXUSD":   dict(source="histdata", pair="NSXUSD", perp="QQQUSDT", start_year=2010,
                        session="~23h×5d(那斯達克100 指數 CFD)", note="QQQ 追蹤那斯達克100,報酬近似"),
    "BN_PAXGUSDT": dict(source="binance_spot", pair="PAXGUSDT", perp="XAUUSDT", start_ms=1_598_572_800_000,
                        session="24/7(與永續同為全天候,含週末)", note="幣安現貨 PAXG(1 顆 = 1 盎司倫敦金)"),
}


def _last_sunday(year, month):
    import calendar
    import datetime as _dt
    last = _dt.date(year, month, calendar.monthrange(year, month)[1])
    return last - _dt.timedelta(days=(last.weekday() + 1) % 7)


def hd_utc_offset_ms(local_dt):
    d = pd.DatetimeIndex(local_dt).normalize()
    years = sorted(set(d.year.tolist()))
    start = {y: pd.Timestamp(_last_sunday(y, 3)) for y in years}
    end = {y: pd.Timestamp(_last_sunday(y, 10)) for y in years}
    st = pd.DatetimeIndex([start[y] for y in d.year])
    en = pd.DatetimeIndex([end[y] for y in d.year])
    summer = (d >= st) & (d < en)
    return np.where(summer, HD_TZ_OFFSET_SUMMER_MS, HD_TZ_OFFSET_MS).astype("int64")


def parse_histdata_m1(text):
    if not text or not text.strip():
        return pd.DataFrame(columns=["open_time", "open", "high", "low", "close", "volume"])
    df = pd.read_csv(io.StringIO(text), sep=";", header=None,
                     names=["ts", "open", "high", "low", "close", "vol"], dtype={"ts": str})
    local = pd.to_datetime(df["ts"], format="%Y%m%d %H%M%S")
    ms = (local.values.astype("datetime64[ms]").astype("int64")) + hd_utc_offset_ms(local)
    out = pd.DataFrame(dict(open_time=ms, open=df["open"].astype(float), high=df["high"].astype(float),
                            low=df["low"].astype(float), close=df["close"].astype(float), volume=0.0))
    return out


def resample_bars(m1, interval, merge_sunday=True):
    step = STEP_MS[interval]
    if m1 is None or not len(m1):
        return pd.DataFrame(columns=CANON_COLS)
    d = m1.sort_values("open_time", kind="mergesort").drop_duplicates("open_time", keep="last")
    key = (d["open_time"].values.astype("int64") // step) * step
    if interval == "1d" and merge_sunday:
        wd = ((key // DAY_MS) + 3) % 7
        key = np.where(wd == 6, key + DAY_MS, key)
    g = d.groupby(key, sort=True)
    out = pd.DataFrame(dict(open=g["open"].first(), high=g["high"].max(), low=g["low"].min(),
                            close=g["close"].last(), volume=g["volume"].sum().astype(float)))
    out.index.name = "open_time"
    out = out.reset_index()
    out["open_time"] = out["open_time"].astype("int64")
    out["close_time"] = out["open_time"] + step - 1
    return out[CANON_COLS]


def split_segments(df, max_gap_days=MAX_GAP_DAYS):
    if df is None or not len(df):
        return []
    t = df["open_time"].values.astype("int64")
    cuts = np.where(np.diff(t) > int(max_gap_days * 86_400_000))[0] + 1
    bounds = [0] + cuts.tolist() + [len(df)]
    return [(bounds[i], bounds[i + 1]) for i in range(len(bounds) - 1)]


def longest_segment(df, max_gap_days=MAX_GAP_DAYS):
    segs = split_segments(df, max_gap_days)
    if not segs:
        return df, dict(segments=[], kept=None)
    info = []
    for a, b in segs:
        info.append(dict(first=pd.Timestamp(int(df["open_time"].iloc[a]), unit="ms").strftime("%Y-%m-%d"),
                         last=pd.Timestamp(int(df["open_time"].iloc[b - 1]), unit="ms").strftime("%Y-%m-%d"),
                         rows=int(b - a)))
    k = max(range(len(segs)), key=lambda i: (segs[i][1] - segs[i][0], i))
    a, b = segs[k]
    return df.iloc[a:b].reset_index(drop=True), dict(segments=info, kept=int(k))


def hd_periods(start_year, now_utc):
    out = []
    for y in range(int(start_year), now_utc.year):
        out.append((y, str(y), True))
    for m in range(1, now_utc.month + 1):
        out.append((now_utc.year, "%d%02d" % (now_utc.year, m), m < now_utc.month))
    return out


def parse_hd_form(html):
    form = dict(re.findall(r'<input type="hidden" name="([^"]+)" id="[^"]*" value="([^"]*)"', html or ""))
    return form if form.get("tk") else None


def daily_break_hours(df_1h):
    if df_1h is None or len(df_1h) < 500:
        return dict(winter=None, summer=None)
    ot = pd.to_datetime(df_1h["open_time"].values, unit="ms", utc=True)
    have = set(df_1h["open_time"].values.astype("int64").tolist())
    first, last = ot.min().normalize(), ot.max().normalize()
    res = {}
    for season, months in (("winter", (11, 12, 1, 2)), ("summer", (5, 6, 7, 8, 9))):
        cnt = {}
        n_days = 0
        for day in pd.date_range(first, last, freq="D", tz="UTC"):
            if day.month not in months or day.weekday() >= 4:
                continue
            n_days += 1
            base = int(day.value // 1_000_000)
            for h in range(24):
                if base + h * 3_600_000 not in have:
                    cnt[h] = cnt.get(h, 0) + 1
        if not cnt or not n_days:
            res[season] = None
            continue
        h, c = max(cnt.items(), key=lambda kv: (kv[1], -kv[0]))
        res[season] = dict(hour_utc=int(h), frac_days=round(c / n_days, 3), n_days=n_days)
    return res


def bars_per_week(df):
    if df is None or len(df) < 2:
        return 0.0
    span_w = (int(df["open_time"].iloc[-1]) - int(df["open_time"].iloc[0])) / (7 * 86_400_000)
    return round(len(df) / span_w, 1) if span_w > 0 else 0.0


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


def _atomic_write_json(path, obj):
    _atomic_write_bytes(path, json.dumps(obj, ensure_ascii=False, indent=1).encode("utf-8"))


def _hd_raw_path(pair, period, raw_dir=None):
    return os.path.join(raw_dir or RAW_HD_DIR, "%s_%s.zip" % (pair, period))


def hd_download(pair, period, session, raw_dir=None, refresh=False, log=print):
    path = _hd_raw_path(pair, period, raw_dir)
    if os.path.exists(path) and not refresh:
        return path
    year = period[:4]
    page_period = year if len(period) == 4 else "%s/%d" % (year, int(period[4:]))
    page = HD_PAGE.format(pair=pair.lower(), period=page_period)
    try:
        r = session.get(page, timeout=60)
        form = parse_hd_form(r.text) if r.status_code == 200 else None
        if not form:
            log("    [HD] %s %s:下載頁無表單(該期可能尚未提供)" % (pair, period))
            return None
        p = session.post(HD_POST, data=form, headers={"Referer": page}, timeout=180)
        data = p.content
        zf = zipfile.ZipFile(io.BytesIO(data))
        if not [n for n in zf.namelist() if n.lower().endswith(".csv")]:
            log("    [HD] %s %s:zip 內無 csv" % (pair, period))
            return None
    except zipfile.BadZipFile:
        log("    [HD] %s %s:回應不是 zip(該期可能尚未提供)" % (pair, period))
        return None
    except Exception as e:
        log("    [HD] %s %s:%s: %s" % (pair, period, type(e).__name__, str(e)[:120]))
        return None
    _atomic_write_bytes(path, data)
    return path


def read_hd_zip(path):
    with zipfile.ZipFile(path) as zf:
        name = [n for n in zf.namelist() if n.lower().endswith(".csv")][0]
        return parse_histdata_m1(zf.read(name).decode("utf-8", errors="replace"))


def load_hd_m1(pair, start_year, now_utc, session=None, offline=False, raw_dir=None, log=print):
    frames, used, missing = [], [], []
    for year, period, is_final in hd_periods(start_year, now_utc):
        path = _hd_raw_path(pair, period, raw_dir)
        if offline:
            path = path if os.path.exists(path) else None
        else:
            path = hd_download(pair, period, session, raw_dir=raw_dir, refresh=not is_final, log=log)
            time.sleep(0.5)
        if not path:
            missing.append(period)
            continue
        try:
            frames.append(read_hd_zip(path))
            used.append(period)
        except Exception as e:
            log("    [HD] %s %s:解析失敗 %s" % (pair, period, type(e).__name__))
            missing.append(period)
    if not frames:
        return pd.DataFrame(columns=["open_time", "open", "high", "low", "close", "volume"]), used, missing
    m1 = pd.concat(frames, ignore_index=True)
    return m1, used, missing


def fetch_binance_spot(symbol, interval, start_ms, now_ms=None, existing=None, getter=None, limit=1000, log=print):
    step = STEP_MS[interval]
    now_ms = int(now_ms or time.time() * 1000)
    if getter is None:
        import qr_data
        getter = qr_data._get
    start = int(start_ms)
    if existing is not None and len(existing) >= 2:
        start = int(existing["open_time"].iloc[-1])
    rows = []
    while start < now_ms:
        batch = getter(BN_SPOT_KLINES, dict(symbol=symbol, interval=interval, startTime=start, limit=limit))
        if not batch:
            break
        rows.extend(batch)
        last_open = int(batch[-1][0])
        if last_open + step <= start or len(batch) < limit:
            break
        start = last_open + step
    new = pd.DataFrame([dict(open_time=int(b[0]), open=float(b[1]), high=float(b[2]), low=float(b[3]),
                             close=float(b[4]), volume=float(b[5]), close_time=int(b[6])) for b in rows],
                       columns=CANON_COLS)
    if existing is not None and len(existing):
        new = pd.concat([existing[CANON_COLS], new], ignore_index=True)
    new = new.drop_duplicates("open_time", keep="last").sort_values("open_time").reset_index(drop=True)
    new = new[new["close_time"] <= now_ms].reset_index(drop=True)
    new["open_time"] = new["open_time"].astype("int64")
    new["close_time"] = new["open_time"] + step - 1
    return new[CANON_COLS]


def intraday_path(name, interval, root=None):
    return os.path.join(root or INTRADAY_DIR, "%s_%s.csv" % (name, interval))


def load_intraday(name, interval, root=None):
    p = intraday_path(name, interval, root)
    if not os.path.exists(p):
        return None
    df = pd.read_csv(p)
    if list(df.columns) != CANON_COLS:
        return None
    df["open_time"] = df["open_time"].astype("int64")
    df["close_time"] = df["close_time"].astype("int64")
    for c in ("open", "high", "low", "close", "volume"):
        df[c] = df[c].astype(float)
    return df


def load_intraday_full(name, root=None):
    p = os.path.join(root or INTRADAY_DIR, "%s_1h.full.csv" % name)
    if os.path.exists(p):
        df = pd.read_csv(p)
        if list(df.columns) == CANON_COLS:
            df["open_time"] = df["open_time"].astype("int64")
            df["close_time"] = df["close_time"].astype("int64")
            return df
    return load_intraday(name, "1h", root)


def qa_bars(df, interval):
    import spot_ingest
    import qr_dataqa
    ok, issues = spot_ingest.qa_spot_df(df)
    k = qr_dataqa.check_klines(df, interval) if df is not None and len(df) else dict(code="EMPTY", severity="FAIL")
    if k.get("severity") == "FAIL":
        ok = False
        issues = list(issues) + ["dataqa:%s" % k.get("code")]
    return dict(ok=bool(ok), issues=issues, dataqa_code=k.get("code"), dataqa_severity=k.get("severity"),
                n_price_anomaly=k.get("n_price_anomaly"), missing_bars=k.get("missing_bars"))


def build_proxy(name, spec, session=None, offline=False, root=None, raw_dir=None, now_utc=None, getter=None, log=print,
                intervals=None):
    now_utc = now_utc or datetime.now(timezone.utc)
    root = root or INTRADAY_DIR
    ivs = tuple(intervals or INTERVALS)
    for _iv in ivs:
        if _iv not in STEP_MS:
            raise ValueError("unknown interval %r(支援 %s)" % (_iv, sorted(STEP_MS)))
    summ = dict(name=name, source=spec["source"], pair=spec["pair"], perp=spec["perp"], intervals={})
    if spec["source"] == "histdata":
        m1, used, missing = load_hd_m1(spec["pair"], spec["start_year"], now_utc, session=session,
                                       offline=offline, raw_dir=raw_dir, log=log)
        summ.update(periods_used=used, periods_missing=missing, n_m1=int(len(m1)))
        full = {itv: resample_bars(m1, itv) for itv in ivs}
        bars = {}
        full_path = os.path.join(root, "%s_1h.full.csv" % name)
        for itv in ivs:
            bars[itv], seg = longest_segment(full[itv])
            summ.setdefault("segments", {})[itv] = seg
        if "1h" in ivs:
            if len((summ["segments"]["1h"] or {}).get("segments") or []) > 1:
                _atomic_write_df(full_path, full["1h"])
                summ["full_1h_for_alignment"] = os.path.basename(full_path)
            elif os.path.exists(full_path):
                os.remove(full_path)
    elif spec["source"] == "binance_spot":
        if offline:
            log("    [%s] offline:幣安現貨不重建(沿用既有檔)" % name)
            return dict(summ, skipped="offline")
        bars = {}
        for itv in ivs:
            bars[itv] = fetch_binance_spot(spec["pair"], itv, spec["start_ms"], existing=load_intraday(name, itv, root),
                                           getter=getter, log=log)
    else:
        raise ValueError("unknown source %r" % spec["source"])
    for itv, df in bars.items():
        qa = qa_bars(df, itv)
        info = dict(rows=int(len(df)), bars_per_week=bars_per_week(df), qa=qa)
        if len(df):
            info["first_utc"] = pd.Timestamp(int(df["open_time"].iloc[0]), unit="ms").strftime("%Y-%m-%d %H:%M")
            info["last_utc"] = pd.Timestamp(int(df["open_time"].iloc[-1]), unit="ms").strftime("%Y-%m-%d %H:%M")
            info["years"] = round((int(df["open_time"].iloc[-1]) - int(df["open_time"].iloc[0])) / (365.25 * 86_400_000), 2)
        if itv == "1h" and spec["source"] == "histdata":
            info["daily_break"] = daily_break_hours(df)
        if qa["ok"]:
            _atomic_write_df(intraday_path(name, itv, root), df)
            info["written"] = True
        else:
            info["written"] = False
            log("    [QA-FAIL] %s %s:%s → 不落檔(fail-closed)" % (name, itv, qa["issues"]))
        summ["intervals"][itv] = info
    prov = dict(summ, session=spec["session"], note=spec["note"],
                tz_rule=("HistData 本地 → UTC:歐洲冬令 +5h、歐洲夏令(3 月最後週日~10 月最後週日)+4h(實測;官方「固定 EST」不成立)"
                         if spec["source"] == "histdata" else "UTC(幣安)"),
                volume_rule=("HistData 無成交量 → 0.0(策略不讀 volume;universe_gate 在代理研究關閉)"
                             if spec["source"] == "histdata" else "幣安現貨 base 成交量"),
                governance="研究輔助(閘門 A:型態 edge 存在性);不餵排名/晉升;Champion/qr_core/CONFIG 未動",
                built_utc=now_utc.strftime("%Y-%m-%dT%H:%M:%SZ"))
    prov_path = os.path.join(root, "%s.provenance.json" % name)
    try:
        with open(prov_path, encoding="utf-8") as f:
            old = json.load(f)
        merged_iv = dict(old.get("intervals") or {})
        merged_iv.update(prov["intervals"])
        merged_seg = dict(old.get("segments") or {})
        merged_seg.update(prov.get("segments") or {})
        prov = dict(prov, intervals=merged_iv, segments=merged_seg)
        if "full_1h_for_alignment" in old and "1h" not in ivs:
            prov["full_1h_for_alignment"] = old["full_1h_for_alignment"]
    except Exception:
        pass
    _atomic_write_json(prov_path, prov)
    return summ


def print_summary(summ):
    n = summ["name"]
    if summ.get("skipped"):
        print("  %-12s 略過(%s)" % (n, summ["skipped"]))
        return
    for itv, info in summ["intervals"].items():
        qa = info["qa"]
        print("  %-12s %-3s rows=%-7d %s → %s  %.1f 年  %6.1f bar/週  QA=%s%s%s" % (
            n, itv, info["rows"], info.get("first_utc", "-"), info.get("last_utc", "-"), info.get("years", 0.0),
            info["bars_per_week"], qa["dataqa_code"],
            (" 價格異常 %s 根" % qa["n_price_anomaly"]) if qa.get("n_price_anomaly") else "",
            "" if info["written"] else "  ✗ 未寫檔"))
        db = info.get("daily_break")
        if db:
            w, s = db.get("winter"), db.get("summer")
            print("  %-12s     每日休市(UTC):冬令 %s、夏令 %s(紐約 17:00 休市 → 應為 22 / 21)" % (
                "", "%02d:00(%.0f%%)" % (w["hour_utc"], w["frac_days"] * 100) if w else "-",
                "%02d:00(%.0f%%)" % (s["hour_utc"], s["frac_days"] * 100) if s else "-"))
    if summ.get("periods_missing"):
        print("  %-12s     缺期:%s" % ("", ", ".join(summ["periods_missing"])))
    _segs = summ.get("segments") or {}
    seg = _segs.get("1h") or (next(iter(_segs.values())) if _segs else {})
    if len(seg.get("segments") or []) > 1:
        print("  %-12s     資料有空洞 → 研究只用最長連續段 %s;各段:%s" % (
            "", seg["segments"][seg["kept"]]["first"] + " ~ " + seg["segments"][seg["kept"]]["last"],
            "、".join("%s~%s(%d)" % (x["first"], x["last"], x["rows"]) for x in seg["segments"])))


def _hd_text(start_local, n_min, p0=1500.0, seed=3, skip=None):
    rng = np.random.default_rng(seed)
    t = pd.Timestamp(start_local)
    lines, p = [], p0
    for i in range(n_min):
        ts = t + pd.Timedelta(minutes=i)
        if skip and skip(ts):
            continue
        o = p
        c = max(1.0, o * (1 + rng.normal(0, 0.0005)))
        h = max(o, c) * 1.0002
        l = min(o, c) * 0.9998
        lines.append("%s;%.6f;%.6f;%.6f;%.6f;0" % (ts.strftime("%Y%m%d %H%M%S"), o, h, l, c))
        p = c
    return "\n".join(lines) + "\n"


def selftest():
    results = []

    def check(name, ok, detail=""):
        results.append((name, bool(ok)))
        print(("  ✓ " if ok else "  ✗ ") + name + (("  " + str(detail)) if detail and not ok else ""))

    m1 = parse_histdata_m1("20120102 180300;1568.55;1568.55;1568.54;1568.54;0\n20120102 180400;1568.51;1568.54;1567.96;1568.01;0\n")
    exp0 = int(pd.Timestamp("2012-01-02 23:03:00", tz="UTC").value // 1_000_000)
    check("HistData 時區:EST 18:03 → UTC 23:03(+5h)", int(m1["open_time"].iloc[0]) == exp0, m1["open_time"].iloc[0])
    check("HistData volume 恆 0.0、OHLC float", float(m1["volume"].sum()) == 0.0 and m1["close"].dtype == float)
    m1s = parse_histdata_m1("20120715 120000;1.0;1.0;1.0;1.0;0\n")
    check("歐洲夏令期間 +4h(實測規則)",
          int(m1s["open_time"].iloc[0]) == int(pd.Timestamp("2012-07-15 16:00", tz="UTC").value // 1_000_000))

    def _off(s_):
        got = int(parse_histdata_m1(s_ + ";1;1;1;1;0\n")["open_time"].iloc[0])
        return (got - int(pd.Timestamp(s_[:8] + " " + s_[9:], tz="UTC").value // 1_000_000)) // 3_600_000
    offs = [_off(x) for x in ("20260327 100000", "20260330 100000", "20261023 100000", "20261026 100000")]
    check("邊界:2026-03-27(美夏令/歐冬令)+5h、03-30 +4h、10-23 +4h、10-26 +5h", offs == [5, 4, 4, 5], offs)
    check("_last_sunday:2026-03 → 29、2026-10 → 25、2012-03 → 25",
          (_last_sunday(2026, 3).day, _last_sunday(2026, 10).day, _last_sunday(2012, 3).day) == (29, 25, 25))
    fixed = int(pd.Timestamp("2012-07-15 12:00", tz="UTC").value // 1_000_000) + HD_TZ_OFFSET_MS
    check("失敗注入:固定 +5h 的換算在夏令必與規則不同", int(m1s["open_time"].iloc[0]) != fixed)
    check("空字串 → 空 df", len(parse_histdata_m1("")) == 0)

    txt = _hd_text("2012-01-02 18:00:00", 240)
    m = parse_histdata_m1(txt)
    b1 = resample_bars(m, "1h")
    b15 = resample_bars(m, "15m")
    check("1h:240 分鐘 → 4 根", len(b1) == 4, len(b1))
    check("15m:240 分鐘 → 16 根", len(b15) == 16, len(b15))
    first = m[m["open_time"] < int(b1["open_time"].iloc[0]) + 3_600_000]
    check("1h O/H/L/C = first/max/min/last",
          abs(b1["open"].iloc[0] - first["open"].iloc[0]) < 1e-12 and abs(b1["high"].iloc[0] - first["high"].max()) < 1e-12
          and abs(b1["low"].iloc[0] - first["low"].min()) < 1e-12 and abs(b1["close"].iloc[0] - first["close"].iloc[-1]) < 1e-12)
    check("close_time = open_time + step − 1", (b1["close_time"] - b1["open_time"] == 3_600_000 - 1).all())
    check("open_time 對齊整點(UTC)", (b1["open_time"] % 3_600_000 == 0).all())
    shuffled = m.sample(frac=1.0, random_state=1)
    dup = pd.concat([shuffled, m.iloc[[5]].assign(close=m["close"].iloc[5] * 1.01)], ignore_index=True)
    b1d = resample_bars(dup, "1h")
    check("亂序 + 重複分鐘 → 排序去重(保留最後一筆)後同樣 4 根", len(b1d) == 4)
    gap = parse_histdata_m1(_hd_text("2012-01-02 16:00:00", 180, skip=lambda ts: ts.hour == 17))
    bg = resample_bars(gap, "1h")
    check("休市一小時 → 不補空棒(只 2 根)", len(bg) == 2, len(bg))
    check("canonical schema", list(b1.columns) == CANON_COLS)
    wk = parse_histdata_m1(_hd_text("2012-01-05 00:00:00", 60 * 24 * 1))
    b4 = resample_bars(wk, "4h")
    check("4h:對齊 UTC 4 小時格、OHLC 合法", (b4["open_time"] % STEP_MS["4h"] == 0).all()
          and (b4["high"] >= b4[["open", "close"]].max(axis=1)).all() and len(b4) == 7, len(b4))
    sun = parse_histdata_m1(_hd_text("2012-01-08 17:00:00", 60 * 26))
    d1 = resample_bars(sun, "1d")
    d1_raw = resample_bars(sun, "1d", merge_sunday=False)
    mon0 = int(pd.Timestamp("2012-01-09", tz="UTC").value // 1_000_000)
    check("1d:週日殘段併入週一(1 根、open_time = 週一 00:00Z、開盤 = 週日第一筆)",
          len(d1) == 1 and int(d1["open_time"].iloc[0]) == mon0 and abs(d1["open"].iloc[0] - sun["open"].iloc[0]) < 1e-12,
          (len(d1), list(d1["open_time"])))
    check("1d:merge_sunday=False → 2 根(失敗注入對照)", len(d1_raw) == 2, len(d1_raw))
    check("1d:併入後 high/low 涵蓋兩天", abs(d1["high"].iloc[0] - sun["high"].max()) < 1e-12
          and abs(d1["low"].iloc[0] - sun["low"].min()) < 1e-12)

    t_ = np.array([0, 1, 2, 10, 11, 40, 41, 42], dtype="int64") * 86_400_000
    dseg = pd.DataFrame(dict(open_time=t_))
    check("split_segments(門檻 7 天):8 天與 29 天兩洞 → 3 段", split_segments(dseg, 7) == [(0, 3), (3, 5), (5, 8)],
          split_segments(dseg, 7))
    check("split_segments(預設 14 天):8 天小洞保留、29 天洞切 → 2 段", split_segments(dseg) == [(0, 5), (5, 8)], split_segments(dseg))
    lg, inf = longest_segment(dseg, 7)
    check("longest_segment:同長取較新(第 3 段)", inf["kept"] == 2 and len(lg) == 3, inf)
    check("無空洞 → 單段、原樣", longest_segment(dseg.iloc[:3])[1]["kept"] == 0 and len(longest_segment(dseg.iloc[:3])[0]) == 3)
    check("預設門檻:最長段 = 前 5 列(含 8 天小洞)", longest_segment(dseg)[1]["kept"] == 0 and len(longest_segment(dseg)[0]) == 5)

    per = hd_periods(2024, datetime(2026, 3, 15, tzinfo=timezone.utc))
    check("hd_periods:完整年 + 當年月檔(上月 final、當月非 final)",
          [p for _, p, _ in per] == ["2024", "2025", "202601", "202602", "202603"]
          and [f for _, _, f in per] == [True, True, True, True, False], per)
    html = ('<input type="hidden" name="tk" id="tk" value="abc123" /><input type="hidden" name="date" id="d" value="2012" />'
            '<input type="hidden" name="fxpair" id="f" value="XAUUSD" />')
    f = parse_hd_form(html)
    check("parse_hd_form 取 tk/date/fxpair", f and f["tk"] == "abc123" and f["fxpair"] == "XAUUSD")
    check("parse_hd_form 無 tk → None", parse_hd_form("<html></html>") is None)

    rows = []
    t0 = pd.Timestamp("2021-01-04", tz="UTC")
    for d in range(365):
        day = t0 + pd.Timedelta(days=d)
        if day.weekday() >= 5:
            continue
        dst = 3 <= day.month <= 10
        brk = 21 if dst else 22
        for h in range(24):
            if h == brk:
                continue
            ot = int((day + pd.Timedelta(hours=h)).value // 1_000_000)
            rows.append((ot, 1.0, 1.0, 1.0, 1.0, 0.0, ot + 3_599_999))
    dfb = pd.DataFrame(rows, columns=CANON_COLS)
    db = daily_break_hours(dfb)
    check("daily_break:冬令 22Z、夏令 21Z", db["winter"]["hour_utc"] == 22 and db["summer"]["hour_utc"] == 21, db)
    check("bars_per_week ≈ 23×5", 110 < bars_per_week(dfb) < 120, bars_per_week(dfb))

    step = STEP_MS["1h"]
    base = 1_600_000_000_000 - (1_600_000_000_000 % step)
    now_ms = base + 2500 * step + 10
    server_now = [now_ms]

    def fake_get(url, params):
        assert url == BN_SPOT_KLINES and params["limit"] == 1000
        s = int(params["startTime"])
        s = s + (-s % step)
        out = []
        t = s
        while t + step - 1 <= server_now[0] and len(out) < 1000:
            out.append([t, "1", "1.1", "0.9", "1.05", "10", t + step - 1])
            t += step
        return out
    d1 = fetch_binance_spot("PAXGUSDT", "1h", base, now_ms=now_ms, getter=fake_get)
    check("幣安分頁:2500 根已收盤(未收盤末根剔除)", len(d1) == 2500 and d1["open_time"].is_monotonic_increasing, len(d1))
    server_now[0] = now_ms + 5 * step
    d2 = fetch_binance_spot("PAXGUSDT", "1h", base, now_ms=server_now[0], existing=d1, getter=fake_get)
    check("續抓:從末根接續、無重複", len(d2) == 2505 and not d2["open_time"].duplicated().any(), len(d2))

    tmp = tempfile.mkdtemp(prefix="spot_intraday_")
    try:
        raw = os.path.join(tmp, "raw")
        root = os.path.join(tmp, "intraday")
        os.makedirs(raw)
        for period, start in (("2024", "2024-03-04 00:00:00"), ("202601", "2026-01-05 00:00:00")):
            buf = io.BytesIO()
            with zipfile.ZipFile(buf, "w") as zf:
                zf.writestr("DAT_ASCII_TESTUSD_M1_%s.csv" % period, _hd_text(start, 60 * 24 * 4, seed=int(period[:4])))
            with open(_hd_raw_path("TESTUSD", period, raw), "wb") as fh:
                fh.write(buf.getvalue())
        spec = dict(source="histdata", pair="TESTUSD", perp="XAUUSDT", start_year=2024, session="test", note="test")
        logs = []
        s = build_proxy("HD_TEST", spec, offline=True, root=root, raw_dir=raw,
                        now_utc=datetime(2026, 2, 10, tzinfo=timezone.utc), log=logs.append)
        check("build_proxy offline:用到 2024 + 202601、缺 2025 / 202602",
              s["periods_used"] == ["2024", "202601"] and s["periods_missing"] == ["2025", "202602"], s.get("periods_missing"))
        b = load_intraday("HD_TEST", "1h", root)
        check("寫出 1h 可讀回、schema 對、研究檔 = 較新的一段 4 天 × 24 根", b is not None and len(b) == 4 * 24
              and pd.Timestamp(int(b["open_time"].iloc[0]), unit="ms").year == 2026, None if b is None else len(b))
        prov = json.load(open(os.path.join(root, "HD_TEST.provenance.json"), encoding="utf-8"))
        check("provenance 已寫且含時區規則與分段", "+4h" in prov["tz_rule"] and "segments" in prov)
        check("有空洞(2024 → 2026)→ 兩段同長取較新、另寫 1h.full(8 天)供對齊",
              s["segments"]["1h"]["kept"] == 1 and len(s["segments"]["1h"]["segments"]) == 2
              and os.path.exists(os.path.join(root, "HD_TEST_1h.full.csv"))
              and len(load_intraday_full("HD_TEST", root)) == 8 * 24, s.get("segments"))
        check("無 .tmp 殘留", not [x for x in os.listdir(root) if ".tmp." in x])
        bad = b.copy()
        bad.loc[3, "low"] = bad.loc[3, "high"] * 2
        check("QA:high<low → fail-closed", not qa_bars(bad, "1h")["ok"])
        check("QA:好資料 → ok", qa_bars(b, "1h")["ok"])
        import subprocess
        env = dict(os.environ, PYTHONIOENCODING="utf-8")
        p = subprocess.run([sys.executable, os.path.abspath(__file__), "--list"], capture_output=True,
                           encoding="utf-8", errors="replace", env=env, cwd=HERE, timeout=120)
        check("CLI --list exit 0 且列出 6 個代理", p.returncode == 0 and all(k in p.stdout for k in PROXIES), p.stdout[-300:])
    finally:
        shutil.rmtree(tmp, ignore_errors=True)

    check("PROXIES 每筆有 perp/source/session", all(v.get("perp") and v.get("source") and v.get("session") for v in PROXIES.values()))
    check("PROXIES 對應的永續都在研究 CONFIG.symbols",
          all(v["perp"] in __import__("qr_data").CONFIG["symbols"] for v in PROXIES.values()))

    n_ok = sum(1 for _, ok in results if ok)
    print("\nspot_intraday: %d/%d 通過" % (n_ok, len(results)))
    return 0 if n_ok == len(results) else 1


def main(argv=None):
    ap = argparse.ArgumentParser(description="現貨代理分鐘級深歷史 抓取/轉 K/QA(→ spot_cache/intraday/)")
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--fetch", action="store_true", help="下載缺的原始檔(當年月檔重抓)→ 重建 → QA → 寫檔")
    ap.add_argument("--rebuild", action="store_true", help="不連網:只用 raw_histdata/ 既有 zip 重建(幣安現貨不動)")
    ap.add_argument("--names", help="逗號分隔代理名(預設全部)")
    ap.add_argument("--intervals", nargs="+", help="建檔週期(預設 15m 1h;可選 4h 1d)")
    ap.add_argument("--selftest", action="store_true")
    a = ap.parse_args(argv)
    if a.selftest:
        return selftest()
    if a.list:
        print("代理登錄表(spot_cache/intraday/;閘門 A 用):")
        for k, v in PROXIES.items():
            print("  %-12s %-13s %-9s → 永續 %-8s %s" % (k, v["source"], v["pair"], v["perp"], v["session"]))
        return 0
    if not (a.fetch or a.rebuild):
        ap.print_help()
        return 0
    names = [x.strip() for x in a.names.split(",")] if a.names else list(PROXIES)
    unknown = [x for x in names if x not in PROXIES]
    if unknown:
        print("[錯誤] 未知代理:%s(見 --list)" % unknown)
        return 1
    session = None
    if a.fetch:
        import requests
        session = requests.Session()
        session.headers.update({"User-Agent": "Mozilla/5.0"})
    t0 = time.time()
    n_ok = 0
    for nm in names:
        print("[%s] %s %s → 永續 %s" % (nm, PROXIES[nm]["source"], PROXIES[nm]["pair"], PROXIES[nm]["perp"]), flush=True)
        try:
            s = build_proxy(nm, PROXIES[nm], session=session, offline=bool(a.rebuild and not a.fetch),
                            intervals=a.intervals)
            print_summary(s)
            if s.get("skipped") or all(i.get("written") for i in s["intervals"].values()):
                n_ok += 1
        except Exception as e:
            print("  [ERR] %s: %s: %s" % (nm, type(e).__name__, str(e)[:200]))
    print("\n完成 %d/%d 代理(%.0f s)→ %s" % (n_ok, len(names), time.time() - t0, INTRADAY_DIR))
    return 0 if n_ok == len(names) else 1


if __name__ == "__main__":
    sys.exit(main())
