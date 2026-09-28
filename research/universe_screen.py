#!/usr/bin/env python3
# -*- coding: utf-8 -*-
import sys

try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass

import argparse
import concurrent.futures as cf
import contextlib
import csv
import io
import json
import os
import shutil
import subprocess
import tempfile
import time
import uuid
from datetime import datetime, timezone

import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

DECISION_ORDER = {"建議": 0, "候補(thin)": 1, "剔除": 2}
STRONG_DAYS = 365
DEFAULT_INTERVAL = "1h"
DEFAULT_OUT_JSON = os.path.join(HERE, "research_out", "universe_screen_latest.json")
DEFAULT_OUT_CSV = os.path.join(HERE, "research_out", "universe_screen_latest.csv")
CSV_COLS = ("rank", "symbol", "asset_class", "decision", "history_days", "ge_1y", "oos_days_est",
            "med_hourly_usdt_vol", "liquidity_tier", "n_bars", "first_bar_utc", "last_bar_utc", "reason")


def classify(gate, thin):
    if gate is None:
        return "剔除", "無資料(抓取失敗/無快取)→ fail-closed"
    if gate.get("skip"):
        return "剔除", ";".join(gate.get("reasons") or ["universe_gate skip"])
    if gate.get("liquidity_tier") == "thin":
        mh = gate.get("med_hourly_usdt_vol")
        mh_s = f"{mh:,.0f}" if mh is not None else "?"
        thin_s = f"{float(thin):,.0f}" if thin is not None else "?"
        return "候補(thin)", f"每小時中位成交額 {mh_s} USDT < thin_liquidity_usdt {thin_s}(上 paper 前必 tca_slippage)"
    return "建議", ""


def _iso_day(ms):
    try:
        return datetime.fromtimestamp(int(ms) / 1000.0, tz=timezone.utc).strftime("%Y-%m-%d")
    except Exception:
        return None


def make_row(symbol, interval, df, cfg, err=None, gate_fn=None, class_fn=None):
    if gate_fn is None:
        from qr_engine import universe_gate as gate_fn
    if class_fn is None:
        from qr_strategies import asset_class_of as class_fn
    gate = None if df is None or not len(df) else gate_fn(df, symbol, interval, cfg)
    decision, reason = classify(gate, cfg.get("thin_liquidity_usdt"))
    if gate is None and err:
        reason = f"抓取失敗:{err}"
    n = 0
    first = last = None
    if df is not None and len(df) and "open_time" in df.columns:
        n = int(len(df))
        first = _iso_day(df["open_time"].iloc[0])
        last = _iso_day(df["open_time"].iloc[-1])
    hd = float(gate["history_days"]) if gate else 0.0
    tf = float(cfg.get("train_frac", 0.6) or 0.6)
    mh = gate.get("med_hourly_usdt_vol") if gate else None
    return dict(
        symbol=symbol, asset_class=class_fn(symbol), interval=interval, n_bars=n,
        first_bar_utc=first, last_bar_utc=last,
        history_days=round(hd, 1), ge_1y=bool(hd >= STRONG_DAYS), oos_days_est=round(hd * (1.0 - tf), 1),
        med_hourly_usdt_vol=(None if mh is None else float(round(mh, 0))),
        liquidity_tier=(gate.get("liquidity_tier") if gate else None),
        gate_skip=(bool(gate.get("skip")) if gate else True),
        decision=decision, reason=reason,
    )


def rank_rows(rows):
    def key(r):
        return (DECISION_ORDER.get(r.get("decision"), 9),
                -float(r.get("history_days") or 0.0),
                -float(r.get("med_hourly_usdt_vol") or 0.0),
                str(r.get("symbol")))
    out = [dict(r) for r in sorted(rows, key=key)]
    for i, r in enumerate(out, 1):
        r["rank"] = i
    return out


def propose_symbols(rows):
    return [r["symbol"] for r in rows if r.get("decision") == "建議"]


def summarize(rows):
    by_dec = {}
    by_class = {}
    for r in rows:
        d = r.get("decision")
        by_dec[d] = by_dec.get(d, 0) + 1
        c = r.get("asset_class")
        by_class.setdefault(c, {}).setdefault(d, 0)
        by_class[c][d] += 1
    return dict(total=len(rows), by_decision=by_dec, by_class=by_class)


def _cache_dir(cfg):
    cd = cfg.get("cache_dir", "data_cache")
    return cd if os.path.isabs(cd) else os.path.join(HERE, cd)


def load_symbols(cfg, offline, max_age_h=0.0, cache_dir=None):
    cache_dir = cache_dir or _cache_dir(cfg)
    syms = None
    src = None
    if not offline:
        import qr_data
        syms = qr_data.fetch_tradfi_symbols(cache_dir=cache_dir, max_age_h=max_age_h)
        if syms:
            src = "exchangeInfo(即時)"
    if not syms:
        p = os.path.join(cache_dir, "tradfi_symbols.json")
        try:
            with open(p, encoding="utf-8") as f:
                d = json.load(f)
            syms = list(d.get("symbols") or [])
            age_h = (time.time() - float(d.get("ts", 0) or 0)) / 3600.0
            src = f"快取 tradfi_symbols.json(age {age_h:.1f}h)"
        except Exception as e:
            syms = []
            src = f"無清單({type(e).__name__})"
    return sorted(set(syms)), src


def _read_cache(symbol, interval, days, cache_dir):
    p = os.path.join(cache_dir, f"kl_{symbol}_{interval}_{days}d.csv")
    if not os.path.exists(p):
        return None
    try:
        df = pd.read_csv(p)
    except Exception:
        return None
    return df if len(df) else None


def load_frames(symbols, interval, cfg, offline, workers, cache_dir=None, log=print):
    cache_dir = cache_dir or _cache_dir(cfg)
    days = int(cfg.get("lookback_days", 720))
    out = {}
    if offline:
        for s in symbols:
            df = _read_cache(s, interval, days, cache_dir)
            out[s] = (df, None if df is not None else "無快取")
        return out
    import qr_data
    qr_data.set_rate_gate(cfg.get("fetch_rate_per_sec", 20.0), cfg.get("fetch_burst", 40.0))
    t0 = time.time()
    done = 0
    total = len(symbols)
    try:
        with cf.ThreadPoolExecutor(max_workers=max(1, int(workers or 1))) as ex:
            futs = {ex.submit(qr_data.fetch_klines, s, interval, days, cache_dir): s for s in symbols}
            for fut in cf.as_completed(futs):
                s = futs[fut]
                try:
                    out[s] = (fut.result(), None)
                except Exception as e:
                    out[s] = (None, f"{type(e).__name__}: {e}")
                done += 1
                if done % 20 == 0 or done == total:
                    log(f"  抓取 {done}/{total}  {time.time() - t0:.0f}s")
    finally:
        qr_data.set_rate_gate(None, None)
    return out


def _atomic_write_text(path, text):
    d = os.path.dirname(os.path.abspath(path))
    os.makedirs(d, exist_ok=True)
    tmp = "%s.tmp.%d.%s" % (path, os.getpid(), uuid.uuid4().hex)
    try:
        with open(tmp, "w", encoding="utf-8", newline="") as f:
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


def write_outputs(rows, meta, out_json, out_csv):
    payload = dict(schema=1, generated_utc=datetime.now(timezone.utc).isoformat(timespec="seconds"),
                   meta=meta, summary=summarize(rows), proposed_symbols=propose_symbols(rows), rows=rows)
    _atomic_write_text(out_json, json.dumps(payload, ensure_ascii=False, indent=1))
    buf = io.StringIO()
    w = csv.DictWriter(buf, fieldnames=list(CSV_COLS), extrasaction="ignore")
    w.writeheader()
    for r in rows:
        w.writerow(r)
    _atomic_write_text(out_csv, buf.getvalue())
    return payload


def _fmt_vol(v):
    if v is None:
        return "   -  "
    return f"{v / 1e6:6.2f}M"


def print_table(rows, cfg, show=None, out=print):
    hdr = (f"{'#':>4} {'symbol':<14} {'類別':<7} {'判定':<10} {'天數':>7} {'≥1y':>4} {'OOS估':>6} "
           f"{'成交額/h':>8} {'tier':<7} {'首根(UTC)':<11} {'理由'}")
    out(hdr)
    out("  " + "─" * 120)
    shown = rows if not show else rows[:show]
    for r in shown:
        out(f"{r.get('rank', 0):>4} {r['symbol']:<14} {r['asset_class']:<7} {r['decision']:<10} "
            f"{r['history_days']:>7.1f} {'✓' if r['ge_1y'] else '✗':>4} {r['oos_days_est']:>6.1f} "
            f"{_fmt_vol(r['med_hourly_usdt_vol']):>8} {str(r['liquidity_tier'] or '-'):<7} "
            f"{str(r['first_bar_utc'] or '-'):<11} {r['reason']}")
    if show and len(rows) > show:
        out(f"  … 其餘 {len(rows) - show} 列見 CSV/JSON(--show all 全列)")
    s = summarize(rows)
    bd = s["by_decision"]
    out("")
    out(f"[統計] 共 {s['total']} 檔:建議 {bd.get('建議', 0)} / 候補(thin) {bd.get('候補(thin)', 0)} / 剔除 {bd.get('剔除', 0)}"
        f"  (門檻:min_history_days={cfg.get('min_history_days')} min_hourly_usdt_vol={cfg.get('min_hourly_usdt_vol'):,} "
        f"thin<{cfg.get('thin_liquidity_usdt'):,};≥1y 標記 = {STRONG_DAYS} 天;OOS估 = 天數×(1−train_frac {cfg.get('train_frac')}))")
    for c in ("metal", "energy", "equity", "crypto"):
        if c in s["by_class"]:
            bc = s["by_class"][c]
            out(f"  {c:<7} 建議 {bc.get('建議', 0):>3} / 候補 {bc.get('候補(thin)', 0):>3} / 剔除 {bc.get('剔除', 0):>3}")
    ge1y = [r["symbol"] for r in rows if r["decision"] == "建議" and r["ge_1y"]]
    out(f"  建議且 ≥1y:{len(ge1y)} 檔 → {', '.join(ge1y) if ge1y else '(無)'}")


def _synth(n, step_ms, price=100.0, vol_per_bar=50_000.0, start_ms=1_700_000_000_000, no_volume=False):
    t = [start_ms + i * step_ms for i in range(n)]
    df = pd.DataFrame(dict(open_time=t, open=[price] * n, high=[price * 1.001] * n, low=[price * 0.999] * n,
                           close=[price] * n, close_time=[x + step_ms - 1 for x in t]))
    if not no_volume:
        df["volume"] = [vol_per_bar] * n
    return df


def selftest():
    from qr_engine import universe_gate
    from qr_strategies import asset_class_of
    H = 3_600_000
    cfg = dict(min_history_days=150, min_hourly_usdt_vol=50_000, thin_liquidity_usdt=1_000_000,
               train_frac=0.6, lookback_days=720, cache_dir="data_cache")
    results = []

    def check(name, ok, detail=""):
        results.append((name, bool(ok), detail))
        print(("  ✓ " if ok else "  ✗ ") + name + (f"  {detail}" if detail and not ok else ""))

    long_liquid = _synth(24 * 400, H, price=100, vol_per_bar=50_000)
    long_thin = _synth(24 * 400, H, price=100, vol_per_bar=2_000)
    short = _synth(24 * 100, H, price=100, vol_per_bar=50_000)
    illiquid = _synth(24 * 400, H, price=100, vol_per_bar=100)
    novol = _synth(24 * 400, H, no_volume=True)
    tbl = [("long_liquid", long_liquid, "建議"), ("long_thin", long_thin, "候補(thin)"),
           ("short", short, "剔除"), ("illiquid", illiquid, "剔除"), ("novol", novol, "剔除")]
    for nm, df, want in tbl:
        got = classify(universe_gate(df, "XAUUSDT", "1h", cfg), cfg["thin_liquidity_usdt"])[0]
        check(f"classify {nm} → {want}", got == want, f"got {got}")
    check("classify None → 剔除 fail-closed", classify(None, 1e6)[0] == "剔除")
    r_short = make_row("XAUUSDT", "1h", short, cfg)
    check("短歷史理由含 min_history_days", "min_history_days" in r_short["reason"], r_short["reason"])

    r = make_row("XAUUSDT", "1h", long_liquid, cfg)
    check("make_row asset_class metal", r["asset_class"] == "metal")
    check("make_row ge_1y True(400d)", r["ge_1y"] is True and abs(r["history_days"] - (24 * 400 - 1) / 24) < 0.2,
          str(r["history_days"]))
    check("make_row oos_days_est = 0.4×days", abs(r["oos_days_est"] - r["history_days"] * 0.4) < 0.11,
          f"{r['oos_days_est']} vs {r['history_days'] * 0.4}")
    check("make_row 首末根日期", r["first_bar_utc"] == "2023-11-14" and r["last_bar_utc"] is not None, str(r["first_bar_utc"]))
    check("make_row energy/equity", make_row("CLUSDT", "1h", long_liquid, cfg)["asset_class"] == "energy"
          and make_row("AAPLUSDT", "1h", long_liquid, cfg)["asset_class"] == "equity")
    r_none = make_row("ZZZUSDT", "1h", None, cfg, err="RuntimeError: boom")
    check("make_row None+err → 剔除、理由含錯誤", r_none["decision"] == "剔除" and "boom" in r_none["reason"], r_none["reason"])

    rows = [make_row("AAPLUSDT", "1h", short, cfg), make_row("XPTUSDT", "1h", long_thin, cfg),
            make_row("XAUUSDT", "1h", long_liquid, cfg),
            make_row("CLUSDT", "1h", _synth(24 * 500, H, vol_per_bar=30_000), cfg)]
    ranked = rank_rows(rows)
    order = [x["symbol"] for x in ranked]
    check("rank 建議(長者先)→候補→剔除", order == ["CLUSDT", "XAUUSDT", "XPTUSDT", "AAPLUSDT"], str(order))
    check("rank 1 起連號", [x["rank"] for x in ranked] == [1, 2, 3, 4])
    check("propose 只含建議且依表序", propose_symbols(ranked) == ["CLUSDT", "XAUUSDT"])
    s = summarize(ranked)
    check("summarize 計數", s["total"] == 4 and s["by_decision"] == {"建議": 2, "候補(thin)": 1, "剔除": 1}
          and s["by_class"]["metal"] == {"建議": 1, "候補(thin)": 1}, str(s))

    cfg450 = dict(cfg, min_history_days=450)
    check("min_days 覆寫 → 400d 變剔除", make_row("XAUUSDT", "1h", long_liquid, cfg450)["decision"] == "剔除")

    def bad_classify(gate, thin):
        if gate is None or gate.get("skip"):
            return "剔除", ""
        return ("建議", "") if gate.get("liquidity_tier") == "thin" else ("候補(thin)", "")
    bad_hits = sum(1 for nm, df, want in tbl if bad_classify(universe_gate(df, "X", "1h", cfg), 1e6)[0] != want)
    check("失敗注入:thin 反轉 classify 決策表必紅", bad_hits >= 2, str(bad_hits))

    tmpd = tempfile.mkdtemp(prefix="uscreen_")
    try:
        cache = os.path.join(tmpd, "cache")
        os.makedirs(cache)
        with open(os.path.join(cache, "tradfi_symbols.json"), "w", encoding="utf-8") as f:
            json.dump({"ts": 0, "symbols": ["XAUUSDT", "AAPLUSDT", "NOCACHEUSDT"]}, f)
        long_liquid.to_csv(os.path.join(cache, "kl_XAUUSDT_1h_720d.csv"), index=False)
        short.to_csv(os.path.join(cache, "kl_AAPLUSDT_1h_720d.csv"), index=False)
        syms, src = load_symbols(cfg, offline=True, cache_dir=cache)
        check("load_symbols offline(stale 快取照讀)", syms == ["AAPLUSDT", "NOCACHEUSDT", "XAUUSDT"] and "快取" in src, f"{syms} {src}")
        syms2, src2 = load_symbols(cfg, offline=True, cache_dir=os.path.join(tmpd, "nope"))
        check("load_symbols 無清單 → []", syms2 == [] and "無清單" in src2, src2)
        frames = load_frames(syms, "1h", cfg, offline=True, workers=1, cache_dir=cache)
        check("load_frames offline 讀快取 / 缺 → 無快取", frames["XAUUSDT"][0] is not None and frames["AAPLUSDT"][0] is not None
              and frames["NOCACHEUSDT"] == (None, "無快取"))
        rows2 = rank_rows([make_row(s_, "1h", frames[s_][0], cfg, err=frames[s_][1]) for s_ in syms])
        oj, oc = os.path.join(tmpd, "o", "u.json"), os.path.join(tmpd, "o", "u.csv")
        payload = write_outputs(rows2, dict(test=True), oj, oc)
        back = json.load(open(oj, encoding="utf-8"))
        with open(oc, encoding="utf-8", newline="") as f:
            csv_rows = list(csv.DictReader(f))
        check("write_outputs JSON 往返", back["schema"] == 1 and back["proposed_symbols"] == ["XAUUSDT"]
              and len(back["rows"]) == 3 and back["summary"]["by_decision"]["剔除"] == 2, str(back.get("summary")))
        check("write_outputs CSV 列數/欄", len(csv_rows) == 3 and list(csv_rows[0].keys()) == list(CSV_COLS)
              and csv_rows[0]["symbol"] == "XAUUSDT")
        check("write_outputs 無 .tmp 殘留", not [x for x in os.listdir(os.path.dirname(oj)) if ".tmp." in x])
        check("payload 與檔一致", payload["proposed_symbols"] == back["proposed_symbols"])
        env = dict(os.environ, PYTHONIOENCODING="utf-8")
        p = subprocess.run([sys.executable, os.path.abspath(__file__), "--offline", "--cache-dir", cache,
                            "--out-json", oj + "2", "--out-csv", oc + "2", "--propose", "--show", "all"],
                           capture_output=True, encoding="utf-8", errors="replace", env=env, cwd=HERE, timeout=300)
        check("CLI --offline exit 0 + 寫檔 + propose 行", p.returncode == 0 and os.path.exists(oj + "2")
              and 'symbols=["XAUUSDT"]' in p.stdout and "建議 1 / 候補(thin) 0 / 剔除 2" in p.stdout,
              f"rc={p.returncode}\n{p.stdout[-800:]}\n{p.stderr[-400:]}")
        p2 = subprocess.run([sys.executable, os.path.abspath(__file__), "--offline", "--cache-dir", os.path.join(tmpd, "nope"),
                             "--out-json", oj + "3", "--out-csv", oc + "3"],
                            capture_output=True, encoding="utf-8", errors="replace", env=env, cwd=HERE, timeout=300)
        check("CLI 無清單 → exit 1、不寫檔", p2.returncode == 1 and not os.path.exists(oj + "3"), f"rc={p2.returncode}")
    finally:
        shutil.rmtree(tmpd, ignore_errors=True)

    from qr_data import CONFIG
    check("CONFIG 三門檻鍵存在", all(isinstance(CONFIG.get(k), (int, float)) for k in
                                   ("min_history_days", "min_hourly_usdt_vol", "thin_liquidity_usdt")))

    n_ok = sum(1 for _, ok, _ in results if ok)
    print(f"\nuniverse_screen: {n_ok}/{len(results)} 通過")
    return 0 if n_ok == len(results) else 1


def main(argv=None):
    ap = argparse.ArgumentParser(description="Binance TradFi 永續全清單篩選(universe_gate 同一把尺)")
    ap.add_argument("--offline", action="store_true", help="只讀 data_cache(不連網;清單快取不看新鮮度)")
    ap.add_argument("--interval", default=DEFAULT_INTERVAL, help="判定用 K 線週期(預設 1h)")
    ap.add_argument("--min-days", type=float, default=None, help="覆寫 min_history_days(只影響本表分級)")
    ap.add_argument("--workers", type=int, default=None, help="抓取平行度(預設 CONFIG.fetch_workers)")
    ap.add_argument("--list-max-age-h", type=float, default=0.0, help="清單快取可接受年齡(小時;預設 0 = 一定刷新)")
    ap.add_argument("--cache-dir", default=None, help="K 線/清單快取目錄(預設 CONFIG.cache_dir)")
    ap.add_argument("--out-json", default=DEFAULT_OUT_JSON)
    ap.add_argument("--out-csv", default=DEFAULT_OUT_CSV)
    ap.add_argument("--show", default="all", help="印前 N 列或 all(預設 all)")
    ap.add_argument("--propose", action="store_true", help="表尾印可貼進 qr_data.CONFIG 的 symbols 一行(建議級)")
    ap.add_argument("--selftest", action="store_true")
    args = ap.parse_args(argv)
    if args.selftest:
        return selftest()

    from qr_data import CONFIG, INTERVAL_MS
    if args.interval not in INTERVAL_MS:
        print(f"[錯誤] 未知週期 {args.interval}")
        return 1
    cfg = dict(CONFIG)
    if args.min_days is not None:
        cfg["min_history_days"] = float(args.min_days)
    cache_dir = args.cache_dir or _cache_dir(cfg)
    workers = args.workers or int(cfg.get("fetch_workers", 1) or 1)
    print(f"[universe_screen] mode={'offline' if args.offline else 'online'} interval={args.interval} cache_dir={cache_dir}")
    t0 = time.time()
    symbols, src = load_symbols(cfg, args.offline, max_age_h=args.list_max_age_h, cache_dir=cache_dir)
    print(f"[清單] {len(symbols)} 檔 TradFi 永續(來源:{src})")
    if not symbols:
        print("[錯誤] 沒有清單可篩(離線且無 tradfi_symbols.json 快取?先跑一次 online)")
        return 1
    frames = load_frames(symbols, args.interval, cfg, args.offline, workers, cache_dir=cache_dir)
    rows = rank_rows([make_row(s, args.interval, frames[s][0], cfg, err=frames[s][1]) for s in symbols])
    show = None if str(args.show).lower() == "all" else int(args.show)
    print("")
    print_table(rows, cfg, show=show)
    if args.offline:
        ages = []
        days = int(cfg.get("lookback_days", 720))
        for s in symbols:
            p = os.path.join(cache_dir, f"kl_{s}_{args.interval}_{days}d.csv")
            if os.path.exists(p):
                ages.append((time.time() - os.path.getmtime(p)) / 3600.0)
        if ages:
            print(f"  [offline] 快取年齡 中位 {sorted(ages)[len(ages) // 2]:.0f}h / 最舊 {max(ages):.0f}h → 成交額欄可能過時;online 重跑刷新")
    meta = dict(interval=args.interval, offline=bool(args.offline), list_source=src, n_symbols=len(symbols),
                thresholds=dict(min_history_days=cfg.get("min_history_days"), min_hourly_usdt_vol=cfg.get("min_hourly_usdt_vol"),
                                thin_liquidity_usdt=cfg.get("thin_liquidity_usdt"), strong_days=STRONG_DAYS,
                                train_frac=cfg.get("train_frac")),
                min_days_override=args.min_days, current_config_symbols=list(CONFIG.get("symbols") or []),
                elapsed_s=round(time.time() - t0, 1))
    write_outputs(rows, meta, args.out_json, args.out_csv)
    print(f"\n[寫出] {args.out_json}\n       {args.out_csv}")
    if args.propose:
        prop = propose_symbols(rows)
        print("\n[propose] 建議級(依表序)可貼進 qr_data.CONFIG:")
        print("symbols=" + json.dumps(prop, ensure_ascii=False))
        print("  ⚠ 改 universe 後 placebo_null.json 即失效(null 綁 universe)→ 先 placebo_gate.py 再 research.py;thin 者上 paper 前必 tca_slippage")
    return 0


if __name__ == "__main__":
    sys.exit(main())
