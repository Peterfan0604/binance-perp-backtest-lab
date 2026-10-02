#!/usr/bin/env python3
# -*- coding: utf-8 -*-
import sys, os, json, time, math, hashlib, argparse
try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass
from datetime import datetime, timezone
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import crypto_panel as cp

CACHE = os.path.join(HERE, "spot_cache", "crypto_1h")
XS_CACHE = cp.CACHE
HOUR_MS = cp.HOUR_MS
DAY_MS = cp.DAY_MS
START = "2020-01-01T00:00"
END = "2026-09-30T23:00"
KL1H_COLS = ["open_time", "open", "high", "low", "close", "volume", "close_time", "quote_volume", "trades", "taker_buy_quote"]
FRESH_MS = 6 * HOUR_MS


def log(msg):
    print("[%s] %s" % (datetime.now().strftime("%H:%M:%S"), msg), flush=True)


def hour_index(start=START, end=END):
    t0 = int(datetime.fromisoformat(start).replace(tzinfo=timezone.utc).timestamp() * 1000)
    t1 = int(datetime.fromisoformat(end).replace(tzinfo=timezone.utc).timestamp() * 1000)
    return np.arange(t0, t1 + 1, HOUR_MS, dtype=np.int64)


def fetch_klines_1h_pages(symbol, start_ms, now_ms, getter, pace=0.0, sleep=time.sleep, max_pages=400):
    rows, cur = [], max(1, int(start_ms))
    for _ in range(int(max_pages)):
        d = getter(cp.FAPI + "/fapi/v1/klines", {"symbol": symbol, "interval": "1h", "startTime": cur, "limit": 1500})
        if not d:
            break
        rows += d
        cur = int(d[-1][0]) + HOUR_MS
        if len(d) < 1500 or cur >= now_ms:
            break
        if pace:
            sleep(pace)
    return rows


def rows_to_kl1h_df(rows, now_ms):
    if not rows:
        return pd.DataFrame(columns=KL1H_COLS)
    a = [(int(r[0]), float(r[1]), float(r[2]), float(r[3]), float(r[4]), float(r[5]), int(r[6]), float(r[7]), int(r[8]), float(r[10])) for r in rows]
    df = pd.DataFrame(a, columns=KL1H_COLS)
    df = df.drop_duplicates("open_time", keep="last").sort_values("open_time").reset_index(drop=True)
    return df[df["close_time"] <= int(now_ms)].reset_index(drop=True)


def update_klines_1h(symbol, now_ms, getter, state, cache=CACHE, pace=0.0, sleep=time.sleep):
    path = os.path.join(cache, "kl_1h", cp.safe_name(symbol) + ".csv")
    st = state.setdefault(symbol, {})
    old = cp._read_csv(path, KL1H_COLS) if os.path.exists(path) else None
    if st.get("invalid"):
        return None, "invalid(cached)"
    if old is not None and len(old):
        if st.get("final"):
            return old, "final(cached)"
        if int(now_ms) - int(st.get("fetch_ms") or 0) < FRESH_MS:
            return old, "fresh(cached)"
    start = int(old["open_time"].iloc[-1]) if (old is not None and len(old)) else 1
    try:
        rows = fetch_klines_1h_pages(symbol, start, now_ms, getter, pace=pace, sleep=sleep)
    except cp.InvalidSymbol:
        st.update(invalid=True, fetch_ms=int(now_ms))
        return None, "invalid"
    new = rows_to_kl1h_df(rows, now_ms)
    if old is not None and len(old):
        df = pd.concat([old, new], ignore_index=True).drop_duplicates("open_time", keep="last").sort_values("open_time").reset_index(drop=True)
    else:
        df = new
    if not len(df):
        st.update(fetch_ms=int(now_ms))
        return None, "empty"
    cp._atomic_write_df(path, df)
    st.update(fetch_ms=int(now_ms), final=bool(cp.is_final(df, now_ms)))
    return df, "fetched"


def trim_alive_1h(df):
    if df is None or not len(df):
        return pd.DataFrame(columns=KL1H_COLS), 0
    v = df["volume"].values > 0
    if not v.any():
        return df.iloc[0:0], 0
    i0 = int(np.argmax(v))
    i1 = len(v) - 1 - int(np.argmax(v[::-1]))
    return df.iloc[i0:i1 + 1].reset_index(drop=True), int((~v[i0:i1 + 1]).sum())


def load_state(cache=CACHE):
    p = os.path.join(cache, "fetch_state.json")
    if os.path.exists(p):
        with open(p, encoding="utf-8") as f:
            return json.load(f)
    return {}


def crypto_symbols(xs_cache=XS_CACHE):
    with open(os.path.join(xs_cache, "symbols.json"), encoding="utf-8") as f:
        roster = json.load(f)["roster"]
    return sorted(r["name"] for r in roster if r["cls"] == "crypto")


def run_fetch(cache=CACHE, xs_cache=XS_CACHE, log=log, limit=None):
    os.makedirs(os.path.join(cache, "kl_1h"), exist_ok=True)
    now = cp._now_ms()
    syms = crypto_symbols(xs_cache)
    if limit:
        syms = syms[:int(limit)]
    state = load_state(cache)
    paced = cp.Pacer(cp.http_json)
    log("[1/2] 1h K 線:%d 檔(每次請求間隔 %.2f 秒)" % (len(syms), cp.KL_PACE))
    kl, acts, errors = {}, {}, []
    for i, s in enumerate(syms):
        try:
            df, act = update_klines_1h(s, now, paced, state, cache=cache)
        except RuntimeError as e:
            df, act = None, "error"
            errors.append([s, str(e)[-120:]])
        acts[act] = acts.get(act, 0) + 1
        if df is not None and len(df):
            sub, _ = trim_alive_1h(df)
            if len(sub):
                kl[s] = (int(sub["open_time"].iloc[0]), int(sub["open_time"].iloc[-1]))
        del df
        if (i + 1) % 25 == 0 or i + 1 == len(syms):
            cp._atomic_write_json(os.path.join(cache, "fetch_state.json"), state)
            log("      %d / %d  %s" % (i + 1, len(syms), acts))
    if len(errors) > max(5, len(syms) // 100):
        raise RuntimeError("1h K 線抓取失敗 %d 檔(> 1%%),fail-loud:%s" % (len(errors), errors[:8]))
    import shutil
    os.makedirs(os.path.join(cache, "fund"), exist_ok=True)
    n_copied = 0
    for s in kl:
        dst = os.path.join(cache, "fund", cp.safe_name(s) + ".csv")
        src = os.path.join(xs_cache, "fund", cp.safe_name(s) + ".csv")
        if not os.path.exists(dst) and os.path.exists(src):
            shutil.copyfile(src, dst)
            n_copied += 1
    log("      從 G1 快取複製資金費 %d 檔" % n_copied)
    fstate_path = os.path.join(cache, "fund_state.json")
    fstate = {}
    if os.path.exists(fstate_path):
        with open(fstate_path, encoding="utf-8") as f:
            fstate = json.load(f)
    need = [s for s in kl if not fstate.get("fund:" + s, {}).get("final")]
    log("[2/2] 資金費:缺或未定稿 %d 檔(每次間隔 %.2f 秒)" % (len(need), cp.FUND_PACE))
    facts, ferrors = {}, []
    for i, s in enumerate(need):
        first, last = kl[s]
        try:
            _, act = cp.update_funding(s, first, now, paced, fstate, kl_final=bool(state.get(s, {}).get("final")), cache=cache,
                                       last_ms=last, archive_bytes=cp._http_bytes)
        except RuntimeError as e:
            act = "error"
            ferrors.append([s, str(e)[-120:]])
        facts[act] = facts.get(act, 0) + 1
        if (i + 1) % 25 == 0 or i + 1 == len(need):
            cp._atomic_write_json(fstate_path, fstate)
            log("      %d / %d  %s" % (i + 1, len(need), facts))
    if ferrors:
        log("      資金費失敗 %d 檔:%s" % (len(ferrors), ferrors[:5]))
    cp._atomic_write_json(os.path.join(cache, "fetch_meta.json"), dict(fetched_utc=datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
                                                                        n_symbols=len(syms), kl_actions=acts, kl_errors=errors, fund_actions=facts, fund_errors=ferrors))
    return kl


def funding_events(fund_df):
    if fund_df is None or not len(fund_df):
        return np.zeros(0, dtype=np.int64), np.zeros(0), np.zeros(0)
    t = cp.round_hour(fund_df["fundingTime"].values.astype("int64"))
    r = fund_df["fundingRate"].values.astype(float)
    order = np.argsort(t, kind="stable")
    t, r = t[order], r[order]
    keep = np.ones(len(t), dtype=bool)
    keep[1:] = t[1:] != t[:-1]
    t, r = t[keep], r[keep]
    if len(t) == 1:
        iv = np.array([8.0])
    else:
        d = np.diff(t) / HOUR_MS
        iv = np.empty(len(t))
        iv[1:] = d
        iv[0] = d[0]
        iv = np.clip(iv, 1.0, 8.0)
    return t, r, iv


def build_panel(cache=CACHE, xs_cache=XS_CACHE, log=log):
    hours = hour_index()
    T = len(hours)
    h0, h1 = int(hours[0]), int(hours[-1])
    syms = crypto_symbols(xs_cache)
    kdir = os.path.join(cache, "kl_1h")
    keep, rows_by = [], {}
    for s in syms:
        p = os.path.join(kdir, cp.safe_name(s) + ".csv")
        if os.path.exists(p):
            keep.append(s)
    N = len(keep)
    log("面板:%d 小時 × %d 檔" % (T, N))
    close = np.full((T, N), np.nan, dtype=np.float32)
    opn = np.full((T, N), np.nan, dtype=np.float32)
    high = np.full((T, N), np.nan, dtype=np.float32)
    low = np.full((T, N), np.nan, dtype=np.float32)
    qvol = np.full((T, N), np.nan, dtype=np.float32)
    taker = np.full((T, N), np.nan, dtype=np.float32)
    alive = np.zeros((T, N), dtype=bool)
    first_hour = np.full(N, -1, dtype=np.int64)
    last_hour = np.full(N, -1, dtype=np.int64)
    qa = dict(zero_vol_inside=0, gaps_inside=0, off_grid=0, dup=0)
    for j, s in enumerate(keep):
        df = cp._read_csv(os.path.join(kdir, cp.safe_name(s) + ".csv"), KL1H_COLS)
        sub, nz = trim_alive_1h(df)
        if not len(sub):
            continue
        t = sub["open_time"].values.astype("int64")
        qa["off_grid"] += int((t % HOUR_MS != 0).sum())
        idx = (t - h0) // HOUR_MS
        m = (idx >= 0) & (idx < T) & (t % HOUR_MS == 0)
        idx = idx[m]
        if len(idx) == 0:
            continue
        close[idx, j] = sub["close"].values[m]
        opn[idx, j] = sub["open"].values[m]
        high[idx, j] = sub["high"].values[m]
        low[idx, j] = sub["low"].values[m]
        qvol[idx, j] = sub["quote_volume"].values[m]
        taker[idx, j] = sub["taker_buy_quote"].values[m]
        a0, a1 = int(idx[0]), int(idx[-1])
        alive[a0:a1 + 1, j] = True
        first_hour[j], last_hour[j] = a0, a1
        qa["zero_vol_inside"] += int(nz)
        qa["gaps_inside"] += int((a1 - a0 + 1) - len(idx))
        if (j + 1) % 100 == 0:
            log("  %d / %d" % (j + 1, N))
    f_h, f_j, f_r, f_iv = [], [], [], []
    n_with_fund = 0
    for j, s in enumerate(keep):
        p = os.path.join(cache, "fund", cp.safe_name(s) + ".csv")
        if not os.path.exists(p):
            continue
        fd = cp._read_csv(p, cp.FUND_COLS)
        t, r, iv = funding_events(fd)
        if len(t) == 0:
            continue
        n_with_fund += 1
        idx = (t - h0) // HOUR_MS
        m = (idx >= 0) & (idx < T)
        f_h.append(idx[m]); f_j.append(np.full(int(m.sum()), j, dtype=np.int64)); f_r.append(r[m]); f_iv.append(iv[m])
    f_h = np.concatenate(f_h) if f_h else np.zeros(0, dtype=np.int64)
    f_j = np.concatenate(f_j) if f_j else np.zeros(0, dtype=np.int64)
    f_r = np.concatenate(f_r) if f_r else np.zeros(0)
    f_iv = np.concatenate(f_iv) if f_iv else np.zeros(0)
    btc = keep.index("BTCUSDT") if "BTCUSDT" in keep else -1
    panel = dict(hours=hours, symbols=np.array(keep, dtype=object), close=close, open=opn, high=high, low=low, qvol=qvol, taker=taker, alive=alive,
                 first_hour=first_hour, last_hour=last_hour, fund_h=f_h, fund_j=f_j, fund_rate=f_r, fund_iv=f_iv, btc_index=np.int64(btc))
    alive_sym = int((first_hour >= 0).sum())
    fund_cover = n_with_fund / max(1, alive_sym)
    qa.update(n_symbols=N, n_symbols_alive_in_window=alive_sym, n_with_funding=n_with_fund, funding_symbol_coverage=round(fund_cover, 4),
              n_funding_events=int(len(f_h)), price_cells=int(np.isfinite(close).sum()), btc_index=int(btc),
              first_hour=str(datetime.fromtimestamp(h0 / 1000, tz=timezone.utc)), last_hour=str(datetime.fromtimestamp(h1 / 1000, tz=timezone.utc)))
    meta = save_panel(panel, qa, cache)
    return panel, meta


def panel_hash(panel):
    h = hashlib.sha256()
    h.update(np.ascontiguousarray(panel["hours"]).tobytes())
    h.update("|".join(str(s) for s in panel["symbols"]).encode("utf-8"))
    for k in ("close", "open", "high", "low", "qvol", "taker"):
        if k in panel:
            h.update(np.ascontiguousarray(np.nan_to_num(panel[k], nan=-9.0)).tobytes())
    h.update(np.ascontiguousarray(panel["alive"]).tobytes())
    for k in ("fund_h", "fund_j", "fund_rate", "fund_iv"):
        h.update(np.ascontiguousarray(panel[k]).tobytes())
    return h.hexdigest()


def save_panel(panel, qa, cache=CACHE):
    path = os.path.join(cache, "panel.npz")
    os.makedirs(cache, exist_ok=True)
    tmp = path + ".tmp.npz"
    np.savez_compressed(tmp, hours=panel["hours"], symbols=np.array([str(s) for s in panel["symbols"]]), close=panel["close"], open=panel["open"], high=panel["high"],
                        low=panel["low"], qvol=panel["qvol"], taker=panel["taker"], alive=panel["alive"], first_hour=panel["first_hour"],
                        last_hour=panel["last_hour"], fund_h=panel["fund_h"], fund_j=panel["fund_j"], fund_rate=panel["fund_rate"], fund_iv=panel["fund_iv"],
                        btc_index=panel["btc_index"])
    os.replace(tmp, path)
    meta = dict(built_utc=datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"), sha256=panel_hash(panel), n_hours=int(len(panel["hours"])),
                n_symbols=int(len(panel["symbols"])), qa=qa)
    cp._atomic_write_json(os.path.join(cache, "panel_meta.json"), meta)
    return meta


def load_panel(cache=CACHE):
    path = os.path.join(cache, "panel.npz")
    if not os.path.exists(path):
        raise RuntimeError("找不到面板 %s(先跑 --fetch 與 --build)" % path)
    with np.load(path, allow_pickle=False) as z:
        p = {k: z[k].copy() for k in z.files}
    p["symbols"] = p["symbols"].astype(object)
    p["btc_index"] = int(p["btc_index"])
    return p


def load_meta(cache=CACHE):
    with open(os.path.join(cache, "panel_meta.json"), encoding="utf-8") as f:
        return json.load(f)


def status(cache=CACHE):
    st = load_state(cache)
    n = len(st)
    fin = sum(1 for v in st.values() if v.get("final"))
    inv = sum(1 for v in st.values() if v.get("invalid"))
    kdir = os.path.join(cache, "kl_1h")
    files = len(os.listdir(kdir)) if os.path.isdir(kdir) else 0
    print(json.dumps(dict(state_symbols=n, final=fin, invalid=inv, kl_files=files,
                          panel=os.path.exists(os.path.join(cache, "panel.npz"))), ensure_ascii=False, indent=1))
    if os.path.exists(os.path.join(cache, "panel_meta.json")):
        m = load_meta(cache)
        print(json.dumps({k: m[k] for k in ("sha256", "n_hours", "n_symbols", "qa")}, ensure_ascii=False, indent=1))


def selftest():
    fails = []
    n_total = [0]

    def check(name, cond):
        n_total[0] += 1
        print(("  ok   " if cond else "  FAIL ") + name)
        if not cond:
            fails.append(name)

    hrs = hour_index("2020-01-01T00:00", "2020-01-02T23:00")
    check("hour_index:48 小時、整點", len(hrs) == 48 and (hrs % HOUR_MS == 0).all() and hrs[0] == 1577836800000)
    t0 = 1_600_000_000_000
    full = [[t0 + i * HOUR_MS, "1", "2", "0.5", "1.5", "10", t0 + i * HOUR_MS + HOUR_MS - 1, "15", 3, "5", "7", "0"] for i in range(1500)]
    tail = [[t0 + 1500 * HOUR_MS, "1", "2", "0.5", "1.5", "10", t0 + 1500 * HOUR_MS + HOUR_MS - 1, "15", 3, "5", "7", "0"]]
    calls = []

    def getter(url, params):
        calls.append(params["startTime"])
        if params["startTime"] <= t0:
            return full
        if params["startTime"] <= t0 + 1500 * HOUR_MS:
            return tail
        return []
    rows = fetch_klines_1h_pages("X", 1, t0 + 2000 * HOUR_MS, getter)
    check("1h 分頁:滿頁續抓、短頁停、startTime ≥ 1", len(rows) == 1501 and calls[0] == 1 and len(calls) == 2)
    df = rows_to_kl1h_df(rows + rows[:3], t0 + 1501 * HOUR_MS)
    check("rows_to_kl1h_df:去重、排序、欄位含 taker_buy_quote、丟未收盤", len(df) == 1501 and list(df.columns) == KL1H_COLS and float(df["taker_buy_quote"].iloc[0]) == 7.0)
    df2 = rows_to_kl1h_df(rows, t0 + 1500 * HOUR_MS + 10)
    check("最後一根未收盤被丟掉", len(df2) == 1500)
    d = pd.DataFrame(dict(open_time=np.arange(5) * HOUR_MS, open=1, high=1, low=1, close=1, volume=[0, 0, 5, 0, 3], close_time=0, quote_volume=1, trades=1, taker_buy_quote=0))
    sub, nz = trim_alive_1h(d)
    check("trim_alive_1h:首筆有量 ~ 末筆有量,區間內零量 1", len(sub) == 3 and nz == 1)
    fd = pd.DataFrame(dict(fundingTime=[t0 + 3, t0 + 8 * HOUR_MS + 5, t0 + 16 * HOUR_MS, t0 + 16 * HOUR_MS, t0 + 20 * HOUR_MS], fundingRate=[0.001, 0.002, 0.003, 0.003, 0.004]))
    t, r, iv = funding_events(fd)
    check("funding_events:整點、去重、間隔 8/8/8/4、第一筆用下一筆", len(t) == 4 and (t % HOUR_MS == 0).all() and list(iv) == [8.0, 8.0, 8.0, 4.0])
    pnl = dict(hours=hrs, symbols=np.array(["A"], dtype=object), close=np.ones((48, 1), np.float32), high=np.ones((48, 1), np.float32), low=np.ones((48, 1), np.float32),
               qvol=np.ones((48, 1), np.float32), taker=np.ones((48, 1), np.float32), alive=np.ones((48, 1), bool),
               fund_h=np.array([8]), fund_j=np.array([0]), fund_rate=np.array([0.001]), fund_iv=np.array([8.0]))
    h1 = panel_hash(pnl)
    pnl["fund_rate"] = np.array([0.002])
    check("panel_hash 對資金費敏感", panel_hash(pnl) != h1)
    import tempfile
    with tempfile.TemporaryDirectory() as td:
        os.makedirs(os.path.join(td, "kl_1h")); os.makedirs(os.path.join(td, "xs", "fund")); os.makedirs(os.path.join(td, "fund"))
        cp._atomic_write_json(os.path.join(td, "xs", "symbols.json"), dict(roster=[dict(name="AAAUSDT", cls="crypto"), dict(name="BTCUSDT", cls="crypto"), dict(name="XAUUSDT", cls="tradfi")]))
        g0 = int(datetime.fromisoformat(START).replace(tzinfo=timezone.utc).timestamp() * 1000)
        for s, n0, n1 in (("AAAUSDT", 10, 30), ("BTCUSDT", 0, 40)):
            ot = g0 + np.arange(n0, n1) * HOUR_MS
            dfk = pd.DataFrame(dict(open_time=ot, open=1.0, high=1.1, low=0.9, close=np.linspace(1, 2, n1 - n0), volume=1.0, close_time=ot + HOUR_MS - 1, quote_volume=100.0, trades=5, taker_buy_quote=40.0))
            dfk.loc[dfk.index[2], "volume"] = 0.0
            cp._atomic_write_df(os.path.join(td, "kl_1h", s + ".csv"), dfk)
        cp._atomic_write_df(os.path.join(td, "fund", "AAAUSDT.csv"), pd.DataFrame(dict(fundingTime=[g0 + 16 * HOUR_MS, g0 + 24 * HOUR_MS], fundingRate=[0.0005, -0.001])))
        panel, meta = build_panel(cache=td, xs_cache=os.path.join(td, "xs"), log=lambda *a, **k: None)
        ok_shape = (panel["close"].shape[1] == 2 and panel["btc_index"] == 1 and panel["first_hour"][0] == 10 and panel["last_hour"][0] == 29
                    and float(panel["open"][10, 0]) == 1.0)
        ok_fund = len(panel["fund_h"]) == 2 and panel["fund_j"].tolist() == [0, 0] and panel["fund_h"].tolist() == [16, 24]
        check("build_panel:兩檔(TradFi 排除)、存活區間、資金費事件對齊小時", ok_shape and ok_fund and meta["qa"]["n_with_funding"] == 1)
        p2 = load_panel(td)
        check("load_panel 讀回、sha 一致", p2["close"].shape == panel["close"].shape and panel_hash(p2) == meta["sha256"])
    print("selftest: %d 項失敗" % len(fails))
    print("hourly_panel: %d/%d 通過" % (n_total[0] - len(fails), n_total[0]))
    return len(fails) == 0


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--fetch", action="store_true")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--build", action="store_true")
    ap.add_argument("--status", action="store_true")
    a = ap.parse_args(argv)
    if a.selftest:
        return 0 if selftest() else 1
    if a.fetch:
        run_fetch(limit=a.limit)
    if a.build:
        p, m = build_panel()
        print(json.dumps({k: m[k] for k in ("sha256", "n_hours", "n_symbols", "qa")}, ensure_ascii=False, indent=1))
    if a.status:
        status()
    return 0


if __name__ == "__main__":
    sys.exit(main())
