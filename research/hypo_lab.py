# -*- coding: utf-8 -*-
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import sys
import time
import urllib.parse
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
PANEL = HERE / "spot_cache" / "equity_ev" / "panel.npz"
PANEL_SHA = "5ad92d19bd6e20f9a85db46b0574be4393eb7efabe5cd29a6190d65d200a5936"
FUND_FILE = HERE / "spot_cache" / "equity_ev" / "perp_funding.json"
HYPO_DIR = HERE / "spot_cache" / "hypo"
FOMC_FILE = HYPO_DIR / "fomc_dates.json"
OUT_DIR = HERE / "research_out" / "hypo_lab"
COVERAGE = HERE.parent.parent / "research_kit" / "coverage_history.jsonl"
PREREG = HERE / "docs" / "G5提案_美股假設驅動_預先登記_2026-10-07.md"

SEED = 20261007
COST_SIDE = 0.0007
F_INDEX = 0.005
F_INDEX_ALT = 0.05
H1_HOLDS = (5, 3, 10)
H1_MAX_W = 0.05
H1_PLACEBO_RUNS = 300
H1_PLACEBO_SPAN = 126
H2_PLACEBO_RUNS = 2000
H3_LEVERAGES = (1.0, 1.5, 2.0)
H3_THRESHOLDS = (1.0, 0.95, 1.05)
H3_PLACEBO_RUNS = 1000
H3_ALT_START = "2007-12-04"
H4_PLACEBO_RUNS = 1000
H4_START = date(2026, 7, 1)
H4_OOS_START = date(2026, 10, 7)
H4_KILL = -0.05
H4_CHECK_3M = date(2027, 1, 7)
H4_CHECK_6M = date(2027, 4, 7)
H4_OOS_MIN_DAYS = 20
FWD_PREREG_NAME = "G5補充_H4自家評等往前驗證_2026-10-07.md"
RECENT = date(2022, 1, 1)
PCTL_BAR = 80.0
YF_URL = "https://query1.finance.yahoo.com/v8/finance/chart/%s"
VERIFY_NOTES = (
    "fresh-context 驗收員從原始資料重算：四個假設的主要數字與隨機對照全部一致（相對誤差 ≤ 1e-14）。完整紀錄見 docs/AR-41_結果驗收_G5美股假設驅動_2026-10-07.md。",
    "偷看未來資訊：H1 盤後公布組在出場日沒有反應日量級的波動（超過 3 倍標準差的比例 1.39%，隨機日 1.44%），估計受污染比例 0–2.6%，最壞情況平均 0.307% → 0.266%，判定不變；H3 第 t 天報酬只用第 t−1 天收盤訊號；H4 665 筆評等生效時點 0 筆違規。",
    "驗收後修正（MED-1）：H1 組合表「同曝險只持 SPY」原本把成本算成收益（年化 +6.9%、Sharpe 1.11），已改正。其餘數字不變。",
    "H3 起點：登記文件兩處寫法不一致，本報告兩個起點都列；不論哪個，2022 年後與逐年兩項都沒過。",
    "第 4 項「拿掉最好 5% 後仍 > 0」對 5 天個股報酬幾乎不可能通過：隨機挑時間的窗口做同樣修剪，300 次裡 0 次大於 0（中位數 −0.94%）。H1 修剪後 −0.657%，比全部隨機對照都高；兩端各修 5% 或用中位數，H1 都排在隨機對照最前面。判定照登記維持「邊緣」，這是登記時門檻設得不當，不是 H1 靠少數幾筆。",
    "H4 的綠燈只在 82 檔全集成立；幣安有永續的 18 檔是 −1.57%。樣本只有 60 個交易日，只當參考。",
)


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def tstat(x: np.ndarray) -> float:
    x = np.asarray(x, float)
    if len(x) < 3:
        return float("nan")
    sd = x.std(ddof=1)
    return float(x.mean() / (sd / math.sqrt(len(x)))) if sd > 0 else float("nan")


def pctl_of(real: float, null: np.ndarray) -> float:
    null = np.asarray(null, float)
    null = null[np.isfinite(null)]
    if not len(null) or not np.isfinite(real):
        return float("nan")
    return float((null <= real).mean() * 100.0)


def drop_top_mean(x: np.ndarray, frac: float = 0.05) -> float:
    x = np.sort(np.asarray(x, float))
    k = int(math.floor(len(x) * frac))
    return float(x[: len(x) - k].mean()) if len(x) - k > 0 else float("nan")


def perf(daily: np.ndarray, ann: int = 252) -> dict:
    r = np.asarray(daily, float)
    r = r[np.isfinite(r)]
    if len(r) < 2:
        return dict(n=len(r))
    eq = np.cumprod(1.0 + r)
    cagr = eq[-1] ** (ann / len(r)) - 1.0
    vol = r.std(ddof=1) * math.sqrt(ann)
    sharpe = r.mean() / r.std(ddof=1) * math.sqrt(ann) if r.std(ddof=1) > 0 else float("nan")
    peak = np.maximum.accumulate(eq)
    mdd = float((eq / peak - 1.0).min())
    return dict(n=int(len(r)), total=float(eq[-1] - 1.0), cagr=float(cagr), vol=float(vol),
                sharpe=float(sharpe), maxdd=mdd, calmar=float(cagr / abs(mdd)) if mdd < 0 else float("nan"))


def sharpe_of(r: np.ndarray) -> float:
    r = np.asarray(r, float)
    sd = r.std(ddof=1)
    return float(r.mean() / sd * math.sqrt(252)) if sd > 0 else float("nan")


def verdict(c1: bool, others: list[bool | None]) -> str:
    if not c1:
        return "不建議"
    applicable = [o for o in others if o is not None]
    return "可以紙上交易試" if all(applicable) else "邊緣"


def yahoo_daily(ticker: str, session=None, period1: int = 0) -> dict:
    import requests
    url = YF_URL % urllib.parse.quote(ticker, safe="")
    params = dict(period1=period1, period2=int(time.time()), interval="1d", events="div,split")
    r = (session or requests).get(url, params=params, headers={"User-Agent": "Mozilla/5.0"}, timeout=30)
    r.raise_for_status()
    res = (r.json().get("chart") or {}).get("result")
    if not res:
        raise RuntimeError(f"{ticker}: Yahoo 無資料")
    res = res[0]
    ts = res.get("timestamp") or []
    q = res["indicators"]["quote"][0]
    adj = (res["indicators"].get("adjclose") or [{}])[0].get("adjclose") or q["close"]
    tz = res.get("meta", {}).get("exchangeTimezoneName") or "America/New_York"
    try:
        from zoneinfo import ZoneInfo
        zi = ZoneInfo(tz)
        to_date = lambda t: datetime.fromtimestamp(t, zi).date()
    except Exception:
        to_date = lambda t: (datetime.fromtimestamp(t, timezone.utc) - timedelta(hours=5)).date()
    rows = []
    for i, t in enumerate(ts):
        c, a = q["close"][i], adj[i]
        if c is None or a is None or c <= 0 or a <= 0:
            continue
        rows.append([to_date(t).isoformat(), float(a), float(c)])
    dedup = {}
    for d, a, c in rows:
        dedup[d] = (a, c)
    rows = [[d, dedup[d][0], dedup[d][1]] for d in sorted(dedup)]
    try:
        from zoneinfo import ZoneInfo
        now_x = datetime.now(ZoneInfo(tz))
        if rows and rows[-1][0] == now_x.date().isoformat() and now_x.hour < 17:
            rows = rows[:-1]
    except Exception:
        pass
    return dict(ticker=ticker, url=url, fetched_utc=datetime.now(timezone.utc).isoformat(timespec="seconds"),
                exchange_tz=tz, n=len(rows), schema=["date", "adjclose", "close"], rows=rows)


def safe_name(t: str) -> str:
    return t.replace("^", "IDX_").replace("/", "_").replace(".", "-")


def us_tickers_from_coverage() -> list[str]:
    out = set()
    for line in open(COVERAGE, encoding="utf-8"):
        try:
            o = json.loads(line)
        except ValueError:
            continue
        t = str(o.get("ticker", ""))
        if t and not t.split(".")[0].isdigit():
            out.add(t)
    return sorted(out)


def yahoo_symbol(t: str) -> str:
    return t.replace(".", "-")


def fetch_all() -> int:
    import requests
    HYPO_DIR.mkdir(parents=True, exist_ok=True)
    s = requests.Session()
    want = [("SPY", 0), ("QQQ", 0), ("^VIX", 0), ("^VIX3M", 0)]
    p1 = int(datetime(2026, 6, 1, tzinfo=timezone.utc).timestamp())
    want += [(yahoo_symbol(t), p1) for t in us_tickers_from_coverage()]
    ok, bad = 0, []
    for t, p in want:
        try:
            d = yahoo_daily(t, s, p)
            tmp = HYPO_DIR / (safe_name(t) + "_1d.json.tmp")
            tmp.write_text(json.dumps(d, ensure_ascii=False), encoding="utf-8")
            tmp.replace(HYPO_DIR / (safe_name(t) + "_1d.json"))
            ok += 1
            print(f"  {t:8s} {d['n']:>6} 列  {d['rows'][0][0] if d['rows'] else '-'} ~ {d['rows'][-1][0] if d['rows'] else '-'}")
        except Exception as e:
            bad.append(f"{t}: {type(e).__name__}: {e}")
            print(f"  {t:8s} 失敗:{e}")
        time.sleep(0.4)
    (HYPO_DIR / "fetch_log.json").write_text(json.dumps(dict(
        fetched_utc=datetime.now(timezone.utc).isoformat(timespec="seconds"), ok=ok, failed=bad),
        ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"完成 {ok} 檔,失敗 {len(bad)} 檔")
    return 0 if ok else 1


def load_series(ticker: str) -> tuple[np.ndarray, np.ndarray]:
    d = json.loads((HYPO_DIR / (safe_name(ticker) + "_1d.json")).read_text(encoding="utf-8"))
    dates = np.array([r[0] for r in d["rows"]], dtype="datetime64[D]")
    px = np.array([r[1] for r in d["rows"]], float)
    return dates, px


def funding_rates() -> tuple[dict[str, float], float]:
    d = json.loads(FUND_FILE.read_text(encoding="utf-8"))["funding"]
    out = {}
    for sym, rows in d.items():
        if len(rows) < 2:
            continue
        span_days = (rows[-1][0] - rows[0][0]) / 86_400_000
        if span_days < 7:
            continue
        out[sym.replace("USDT", "")] = float(sum(r[1] for r in rows) / span_days * 365.0)
    med = float(np.median(list(out.values()))) if out else 0.06
    return out, med


def load_panel() -> dict:
    z = np.load(PANEL, allow_pickle=False)
    full = {k: z[k] for k in z.files}
    sys.path.insert(0, str(HERE))
    from equity_panel import panel_hash
    got = panel_hash(full)
    if got != PANEL_SHA:
        raise SystemExit(f"G2 面板內容指紋不符({got[:12]} ≠ {PANEL_SHA[:12]}):面板被改過,停止。")
    return {k: full[k] for k in ("days", "symbols", "close", "mkt_close", "first_bar", "ev_j", "ev_d0", "ev_timing", "trade")}


def h1_windows(P: dict, hold: int) -> list[dict]:
    close, days, first_bar = P["close"], P["days"], P["first_bar"]
    T = len(days)
    d0_by_j: dict[int, np.ndarray] = {}
    for j in np.unique(P["ev_j"]):
        d0_by_j[int(j)] = np.sort(P["ev_d0"][P["ev_j"] == j])
    out = []
    for k in range(len(P["ev_j"])):
        j, d0 = int(P["ev_j"][k]), int(P["ev_d0"][k])
        e, x = d0 - (hold + 1), d0 - 1
        if e < 0 or x >= T or e < int(first_bar[j]) or first_bar[j] < 0:
            continue
        ce, cx = close[e, j], close[x, j]
        me, mx = P["mkt_close"][e], P["mkt_close"][x]
        if not (np.isfinite(ce) and np.isfinite(cx) and ce > 0 and cx > 0 and np.isfinite(me) and np.isfinite(mx)):
            continue
        others = d0_by_j[j]
        if np.any((others > e) & (others <= x) & (others != d0)):
            continue
        out.append(dict(k=k, j=j, d0=d0, e=e, x=x, timing=str(P["ev_timing"][k])))
    return out


def h1_returns(P: dict, j: np.ndarray, e: np.ndarray, x: np.ndarray, fund: np.ndarray) -> dict:
    close, mkt, days = P["close"], P["mkt_close"], P["days"]
    r = close[x, j] / close[e, j] - 1.0
    rm = mkt[x] / mkt[e] - 1.0
    cal = (days[x] - days[e]).astype(int)
    cost = 2 * COST_SIDE + fund * cal / 365.0
    net = r - cost
    return dict(r=r, rm=rm, net=net, net_ex=net - rm, cal=cal)


def h1_allowed_entries(P: dict, hold: int) -> dict[int, np.ndarray]:
    close, first_bar = P["close"], P["first_bar"]
    T = close.shape[0]
    out = {}
    for j in np.unique(P["ev_j"]):
        j = int(j)
        if first_bar[j] < 0:
            continue
        blocked = np.zeros(T + hold + 2, bool)
        for d0 in P["ev_d0"][P["ev_j"] == j]:
            lo, hi = max(0, int(d0) - (hold + 1)), min(T - 1, int(d0) + 1)
            blocked[lo: hi + 1] = True
        ok = np.zeros(T, bool)
        valid = np.isfinite(close[:, j]) & (close[:, j] > 0) & np.isfinite(P["mkt_close"])
        for e in range(int(first_bar[j]), T - hold):
            if valid[e] and valid[e + hold] and not blocked[e: e + hold + 1].any():
                ok[e] = True
        out[j] = np.flatnonzero(ok)
    return out


def h1_placebo(P: dict, ev: list[dict], hold: int, fund_by_j: np.ndarray, runs: int, rng) -> np.ndarray:
    allowed = h1_allowed_entries(P, hold)
    starts, lens, flat, keep = [], [], [], []
    for i, v in enumerate(ev):
        a = allowed.get(v["j"])
        if a is None:
            continue
        c = a[(a >= v["e"] - H1_PLACEBO_SPAN) & (a <= v["e"] + H1_PLACEBO_SPAN)]
        if not len(c):
            continue
        starts.append(len(flat))
        lens.append(len(c))
        flat.extend(c.tolist())
        keep.append(i)
    starts, lens, flat = np.array(starts), np.array(lens), np.array(flat)
    jj = np.array([ev[i]["j"] for i in keep])
    fj = fund_by_j[jj]
    means = np.empty(runs)
    for b in range(runs):
        pick = flat[starts + np.floor(rng.random(len(starts)) * lens).astype(int)]
        res = h1_returns(P, jj, pick, pick + hold, fj)
        means[b] = res["net_ex"].mean()
    return means


def h1_portfolio(P: dict, ev: list[dict], res: dict, fund_by_j: np.ndarray, subset: np.ndarray | None = None):
    close, mkt, days = P["close"], P["mkt_close"], P["days"]
    T = len(days)
    idx = np.arange(len(ev)) if subset is None else np.flatnonzero(subset)
    active = [[] for _ in range(T)]
    for i in idx:
        v = ev[i]
        for k in range(v["e"] + 1, v["x"] + 1):
            active[k].append(i)
    port = np.zeros(T)
    hedge = np.zeros(T)
    hedge_cost = np.zeros(T)
    for k in range(1, T):
        a = active[k]
        if not a:
            continue
        w = min(H1_MAX_W, 1.0 / len(a))
        cal = int((days[k] - days[k - 1]).astype(int))
        rm = mkt[k] / mkt[k - 1] - 1.0
        for i in a:
            v = ev[i]
            j = v["j"]
            r = close[k, j] / close[k - 1, j] - 1.0
            c = w * fund_by_j[j] * cal / 365.0
            if k == v["e"] + 1:
                c += w * COST_SIDE
                hedge_cost[k] += w * COST_SIDE
            if k == v["x"]:
                c += w * COST_SIDE
                hedge_cost[k] += w * COST_SIDE
            port[k] += w * r - c
            hedge[k] += w * rm
    first = min(ev[i]["e"] for i in idx) + 1 if len(idx) else 1
    return port[first:], hedge[first:], hedge_cost[first:], days[first:]


def run_h1(P: dict, fund: dict, fund_med: float, rng) -> dict:
    syms = [str(s) for s in P["symbols"]]
    fund_by_j = np.array([fund.get(s, fund_med) for s in syms])
    trade = P["trade"].astype(bool)
    out = dict(funding_default=fund_med, n_funding_measured=int(sum(s in fund for s in syms)))
    detail_rows = None
    for hold in H1_HOLDS:
        ev = h1_windows(P, hold)
        j = np.array([v["j"] for v in ev])
        e = np.array([v["e"] for v in ev])
        x = np.array([v["x"] for v in ev])
        res = h1_returns(P, j, e, x, fund_by_j[j])
        years = np.array([int(str(P["days"][v["e"]])[:4]) for v in ev])
        net_ex = res["net_ex"]
        recent = years >= RECENT.year
        null = h1_placebo(P, ev, hold, fund_by_j, H1_PLACEBO_RUNS, rng)
        pc = pctl_of(float(net_ex.mean()), null)
        sub = trade[j]
        port, hedge, hcost, pdays = h1_portfolio(P, ev, res, fund_by_j)
        port_t, hedge_t, hcost_t, _ = h1_portfolio(P, ev, res, fund_by_j, sub)
        periods = {}
        for lab, lo, hi in (("2009–2015", 2009, 2015), ("2016–2021", 2016, 2021), ("2022–", 2022, 9999)):
            m = (years >= lo) & (years <= hi)
            periods[lab] = dict(n=int(m.sum()), mean_net_ex=float(net_ex[m].mean()) if m.any() else None,
                                mean_net=float(res["net"][m].mean()) if m.any() else None)
        by_timing = {}
        for tmg in ("pre", "post", "intraday"):
            m = np.array([v["timing"] == tmg for v in ev])
            by_timing[tmg] = dict(n=int(m.sum()), mean_net_ex=float(net_ex[m].mean()) if m.any() else None)
        c1 = bool(net_ex.mean() > 0)
        c2 = bool(pc >= PCTL_BAR)
        c3 = bool(recent.any() and net_ex[recent].mean() > 0)
        c4 = bool(drop_top_mean(net_ex) > 0)
        block = dict(
            hold=hold, n=int(len(ev)), n_symbols=int(len(np.unique(j))),
            mean_net_ex=float(net_ex.mean()), median_net_ex=float(np.median(net_ex)),
            mean_net=float(res["net"].mean()), mean_gross=float(res["r"].mean()), mean_mkt=float(res["rm"].mean()),
            win_rate_ex=float((net_ex > 0).mean()), t_net_ex=tstat(net_ex),
            placebo=dict(runs=H1_PLACEBO_RUNS, median=float(np.median(null)), p80=float(np.percentile(null, 80)),
                         p95=float(np.percentile(null, 95)), pctl=pc),
            periods=periods, by_timing=by_timing, drop_top5_mean_net_ex=drop_top_mean(net_ex),
            tradable=dict(n=int(sub.sum()), mean_net_ex=float(net_ex[sub].mean()) if sub.any() else None,
                          mean_net=float(res["net"][sub].mean()) if sub.any() else None),
            portfolio=dict(long_only=perf(port), hedged=perf(port - hedge - hcost), spy_matched=perf(hedge - hcost),
                           tradable_long_only=perf(port_t), tradable_hedged=perf(port_t - hedge_t - hcost_t),
                           start=str(pdays[0]) if len(pdays) else None),
            checks=dict(c1_mean_gt0=c1, c2_placebo_ge80=c2, c3_recent_gt0=c3, c4_drop_top5_gt0=c4),
        )
        block["verdict"] = verdict(c1, [c2, c3, c4])
        out[f"hold_{hold}"] = block
        if hold == H1_HOLDS[0]:
            detail_rows = [dict(symbol=syms[v["j"]], d0=str(P["days"][v["d0"]]), entry=str(P["days"][v["e"]]),
                                exit=str(P["days"][v["x"]]), timing=v["timing"], tradable=bool(trade[v["j"]]),
                                r=float(res["r"][i]), mkt=float(res["rm"][i]), net=float(res["net"][i]),
                                net_ex=float(net_ex[i]), funding_ann=float(fund_by_j[v["j"]]))
                           for i, v in enumerate(ev)]
    out["primary"] = f"hold_{H1_HOLDS[0]}"
    return out, detail_rows


def load_fomc() -> tuple[list[date], dict]:
    d = json.loads(FOMC_FILE.read_text(encoding="utf-8"))
    ds = sorted({date.fromisoformat(x["date"]) for x in d["scheduled"] if not x.get("future")})
    return ds, dict(sha256=sha256_file(FOMC_FILE), n=len(ds), missing_years=d.get("missing_years"))


def h2_one(dates: np.ndarray, px: np.ndarray, fomc: list[date], f_ann: float, lag: int, rng) -> dict:
    idx = {str(d): i for i, d in enumerate(dates)}
    lo_d, hi_d = date(2009, 1, 1), date.fromisoformat(str(dates[-1]))
    ev, missing = [], []
    for t in fomc:
        if not (lo_d <= t <= hi_d):
            continue
        i = idx.get(t.isoformat())
        if i is None:
            missing.append(t.isoformat())
            continue
        x, e = i - lag, i - lag - 1
        if e < 0:
            continue
        ev.append((t, e, x))
    e = np.array([v[1] for v in ev])
    x = np.array([v[2] for v in ev])
    cal = (dates[x] - dates[e]).astype(int)
    r = px[x] / px[e] - 1.0
    net = r - 2 * COST_SIDE - f_ann * cal / 365.0
    yrs = np.array([v[0].year for v in ev])
    fomc_i = {idx[t.isoformat()] for t in fomc if t.isoformat() in idx}
    first_i = int(min(v[1] for v in ev))
    cand = np.array([i for i in range(max(1, first_i), len(dates))
                     if i not in fomc_i and (i - 1) not in fomc_i and (i + 1) not in fomc_i])
    cand_cal = (dates[cand] - dates[cand - 1]).astype(int)
    cand_net = px[cand] / px[cand - 1] - 1.0 - 2 * COST_SIDE - f_ann * cand_cal / 365.0
    null = np.array([cand_net[rng.choice(len(cand), size=len(ev), replace=False)].mean()
                     for _ in range(H2_PLACEBO_RUNS)])
    pc = pctl_of(float(net.mean()), null)
    recent = yrs >= RECENT.year
    c1 = bool(net.mean() > 0)
    c2 = bool(pc >= PCTL_BAR)
    c3 = bool(recent.any() and net[recent].mean() > 0)
    c4 = bool(drop_top_mean(net) > 0)
    blk = dict(n=int(len(ev)), missing_trading_day=missing, mean_net=float(net.mean()), median_net=float(np.median(net)),
               mean_gross=float(r.mean()), win_rate=float((net > 0).mean()), t_net=tstat(net),
               periods={"2009–2015": dict(n=int((yrs <= 2015).sum()), mean_net=float(net[yrs <= 2015].mean()) if (yrs <= 2015).any() else None),
                        "2016–": dict(n=int((yrs >= 2016).sum()), mean_net=float(net[yrs >= 2016].mean()) if (yrs >= 2016).any() else None),
                        "2022–": dict(n=int(recent.sum()), mean_net=float(net[recent].mean()) if recent.any() else None)},
               placebo=dict(runs=H2_PLACEBO_RUNS, median=float(np.median(null)), p80=float(np.percentile(null, 80)),
                            p95=float(np.percentile(null, 95)), pctl=pc, n_candidate_days=int(len(cand))),
               drop_top5_mean_net=drop_top_mean(net), sum_net=float(net.sum()),
               checks=dict(c1_mean_gt0=c1, c2_placebo_ge80=c2, c3_recent_gt0=c3, c4_drop_top5_gt0=c4))
    blk["verdict"] = verdict(c1, [c2, c3, c4])
    blk["_events"] = [dict(fomc=v[0].isoformat(), entry=str(dates[v[1]]), exit=str(dates[v[2]]),
                           r=float(r[i]), net=float(net[i])) for i, v in enumerate(ev)]
    return blk


def run_h2(rng) -> dict:
    fomc, meta = load_fomc()
    out = dict(fomc=meta)
    for tk in ("SPY", "QQQ"):
        dates, px = load_series(tk)
        out[tk] = dict(main=h2_one(dates, px, fomc, F_INDEX, 0, rng),
                       day_before=h2_one(dates, px, fomc, F_INDEX, 1, rng),
                       funding_5pct=h2_one(dates, px, fomc, F_INDEX_ALT, 0, rng))
    out["primary"] = "SPY.main"
    return out


def align(*series: tuple[np.ndarray, np.ndarray]) -> tuple[np.ndarray, list[np.ndarray]]:
    common = series[0][0]
    for d, _ in series[1:]:
        common = np.intersect1d(common, d)
    vals = []
    for d, v in series:
        pos = np.searchsorted(d, common)
        vals.append(v[pos])
    return common, vals


def h3_strategy(ret: np.ndarray, sig: np.ndarray, cal: np.ndarray, lev: float, lag: int, f_ann: float) -> np.ndarray:
    T = len(ret)
    pos = np.zeros(T)
    pos[lag:] = sig[: T - lag] * lev
    prev = np.concatenate([[0.0], pos[:-1]])
    daily = pos * ret - np.abs(pos - prev) * COST_SIDE - pos * f_ann * cal / 365.0
    return daily[1:]


def h3_hold(ret: np.ndarray, cal: np.ndarray, lev: float, f_ann: float) -> np.ndarray:
    daily = lev * ret - lev * f_ann * cal / 365.0
    daily[1] -= lev * COST_SIDE
    return daily[1:]


def yearly(dates: np.ndarray, daily: np.ndarray) -> dict[int, np.ndarray]:
    yrs = np.array([int(str(d)[:4]) for d in dates])
    return {int(y): daily[yrs == y] for y in np.unique(yrs)}


def run_h3(rng) -> dict:
    dv, vv = load_series("^VIX")
    d3, v3 = load_series("^VIX3M")
    out = {}
    for tk in ("QQQ", "SPY"):
        da, pa = load_series(tk)
        dates, (vix, vix3m, px) = align((dv, vv), (d3, v3), (da, pa))
        ret = np.concatenate([[0.0], px[1:] / px[:-1] - 1.0])
        cal = np.concatenate([[0], (dates[1:] - dates[:-1]).astype(int)])
        ratio = vix / vix3m
        hold1 = h3_hold(ret, cal, 1.0, F_INDEX)
        hold2 = h3_hold(ret, cal, 2.0, F_INDEX)
        d_eff = dates[1:]
        blk = dict(start=str(dates[0]), end=str(dates[-1]), n_days=int(len(dates)),
                   hold_1x=perf(hold1), hold_2x=perf(hold2), variants={})
        for thr in H3_THRESHOLDS:
            sig = (ratio < thr).astype(float)
            for lag in (1, 2):
                for lev in H3_LEVERAGES:
                    s = h3_strategy(ret, sig, cal, lev, lag, F_INDEX)
                    p = perf(s)
                    p["invested_frac"] = float(sig.mean())
                    p["entries_per_year"] = float(((sig[1:] == 1) & (sig[:-1] == 0)).sum() / (len(sig) / 252.0))
                    blk["variants"][f"thr{thr}_lag{lag}_L{lev}"] = p
        sig = (ratio < H3_THRESHOLDS[0]).astype(float)
        main = h3_strategy(ret, sig, cal, 1.0, 1, F_INDEX)
        pm, ph = perf(main), perf(hold1)
        null = np.empty(H3_PLACEBO_RUNS)
        T = len(sig)
        for b in range(H3_PLACEBO_RUNS):
            k = int(rng.integers(252, T - 252))
            null[b] = sharpe_of(h3_strategy(ret, np.roll(sig, k), cal, 1.0, 1, F_INDEX))
        pc = pctl_of(pm["sharpe"], null)
        ys_s, ys_h = yearly(d_eff, main), yearly(d_eff, hold1)
        yrs_full = [y for y in ys_s if len(ys_s[y]) >= 120]
        wins = [y for y in yrs_full if sharpe_of(ys_s[y]) > sharpe_of(ys_h[y])]
        rec = np.array([np.datetime64(RECENT) <= d for d in d_eff])
        c1 = bool(pm["sharpe"] > ph["sharpe"] and pm["maxdd"] > ph["maxdd"])
        c2 = bool(pc >= PCTL_BAR)
        c3 = bool(sharpe_of(main[rec]) > sharpe_of(hold1[rec]))
        c4 = bool(len(yrs_full) and len(wins) / len(yrs_full) >= 0.5)
        blk.update(main=pm, recent=dict(strategy_sharpe=sharpe_of(main[rec]), hold_sharpe=sharpe_of(hold1[rec]),
                                        strategy=perf(main[rec]), hold=perf(hold1[rec])),
                   by_year={str(y): dict(strategy=float(np.prod(1 + ys_s[y]) - 1), hold=float(np.prod(1 + ys_h[y]) - 1),
                                         strategy_sharpe=sharpe_of(ys_s[y]), hold_sharpe=sharpe_of(ys_h[y]),
                                         n=int(len(ys_s[y]))) for y in ys_s},
                   years_strategy_sharpe_wins=f"{len(wins)}/{len(yrs_full)}",
                   placebo=dict(runs=H3_PLACEBO_RUNS, median=float(np.nanmedian(null)), p80=float(np.nanpercentile(null, 80)),
                                p95=float(np.nanpercentile(null, 95)), pctl=pc),
                   checks=dict(c1_sharpe_and_dd_better=c1, c2_placebo_ge80=c2, c3_recent_sharpe_better=c3, c4_half_years=c4),
                   funding_5pct_main=perf(h3_strategy(ret, sig, cal, 1.0, 1, F_INDEX_ALT)),
                   funding_5pct_hold=perf(h3_hold(ret, cal, 1.0, F_INDEX_ALT)))
        blk["verdict"] = verdict(c1, [c2, c3, c4])
        alt_rng = np.random.default_rng(SEED + 3)
        k0 = int(np.searchsorted(dates, np.datetime64(H3_ALT_START)))
        ret_a = np.concatenate([[0.0], px[k0 + 1:] / px[k0:-1] - 1.0])
        cal_a = np.concatenate([[0], (dates[k0 + 1:] - dates[k0:-1]).astype(int)])
        sig_a = sig[k0:]
        main_a, hold_a = h3_strategy(ret_a, sig_a, cal_a, 1.0, 1, F_INDEX), h3_hold(ret_a, cal_a, 1.0, F_INDEX)
        d_eff_a = dates[k0 + 1:]
        pm_a, ph_a = perf(main_a), perf(hold_a)
        null_a = np.array([sharpe_of(h3_strategy(ret_a, np.roll(sig_a, int(alt_rng.integers(252, len(sig_a) - 252))), cal_a, 1.0, 1, F_INDEX))
                           for _ in range(H3_PLACEBO_RUNS)])
        pc_a = pctl_of(pm_a["sharpe"], null_a)
        ys_sa, ys_ha = yearly(d_eff_a, main_a), yearly(d_eff_a, hold_a)
        yf_a = [y for y in ys_sa if len(ys_sa[y]) >= 120]
        wins_a = [y for y in yf_a if sharpe_of(ys_sa[y]) > sharpe_of(ys_ha[y])]
        rec_a = np.array([np.datetime64(RECENT) <= d for d in d_eff_a])
        ca = dict(c1_sharpe_and_dd_better=bool(pm_a["sharpe"] > ph_a["sharpe"] and pm_a["maxdd"] > ph_a["maxdd"]),
                  c2_placebo_ge80=bool(pc_a >= PCTL_BAR),
                  c3_recent_sharpe_better=bool(sharpe_of(main_a[rec_a]) > sharpe_of(hold_a[rec_a])),
                  c4_half_years=bool(len(yf_a) and len(wins_a) / len(yf_a) >= 0.5))
        blk["alt_start"] = dict(start=str(dates[k0]), main=pm_a, hold_1x=ph_a, placebo_pctl=pc_a,
                                years_strategy_sharpe_wins=f"{len(wins_a)}/{len(yf_a)}", checks=ca,
                                verdict=verdict(ca["c1_sharpe_and_dd_better"], [ca["c2_placebo_ge80"], ca["c3_recent_sharpe_better"], ca["c4_half_years"]]))
        blk["_daily"] = dict(dates=[str(d) for d in d_eff], ratio=ratio[:-1].tolist(), strategy=main.tolist(), hold=hold1.tolist())
        out[tk] = blk
    out["primary"] = "QQQ"
    return out


def effective_date(ts_local: str, trading: list[date]) -> date | None:
    from zoneinfo import ZoneInfo
    raw = ts_local.strip()
    if raw.endswith("Z"):
        t0 = datetime.fromisoformat(raw[:-1]).replace(tzinfo=timezone.utc)
    else:
        t0 = datetime.fromisoformat(raw)
        if t0.tzinfo is None:
            t0 = t0.replace(tzinfo=ZoneInfo("Asia/Taipei"))
    t = t0.astimezone(ZoneInfo("America/New_York"))
    d = t.date()
    tset = set(trading)
    if d in tset and (t.hour, t.minute) < (16, 0):
        return d
    for x in trading:
        if x > d:
            return x
    return None


def h4_positions(rows: list[dict], tickers: list[str], trading: list[date]) -> np.ndarray:
    T, N = len(trading), len(tickers)
    col = {t: i for i, t in enumerate(tickers)}
    tidx = {d: i for i, d in enumerate(trading)}
    state_from = np.full((T, N), np.nan)
    for r in sorted(rows, key=lambda r: r["ts"]):
        if r["ticker"] not in col:
            continue
        eff = effective_date(r["ts"], trading)
        if eff is None:
            continue
        v = {"BUY": 1.0, "SELL": -1.0}.get(str(r.get("rating", "")).upper(), 0.0)
        state_from[tidx[eff], col[r["ticker"]]] = v
    held = np.zeros((T, N))
    cur = np.zeros(N)
    for k in range(T):
        m = np.isfinite(state_from[k])
        cur[m] = state_from[k][m]
        held[k] = cur
    pos = np.zeros((T, N))
    pos[1:] = held[:-1]
    return pos


def h4_portfolio(pos: np.ndarray, rets: np.ndarray, f_long: float, cal: np.ndarray) -> dict:
    valid = np.isfinite(rets)
    r = np.where(valid, rets, 0.0)
    out = {}
    for name, sgn in (("buy", 1.0), ("sell", -1.0)):
        m = (pos == sgn) & valid
        n = m.sum(axis=1)
        w = np.where(n[:, None] > 0, m / np.maximum(n, 1)[:, None], 0.0)
        gross = (w * r).sum(axis=1)
        turn = np.abs(np.diff(np.vstack([np.zeros(w.shape[1]), w]), axis=0)).sum(axis=1)
        cost = turn * COST_SIDE + (w.sum(axis=1) * f_long * cal / 365.0 if sgn > 0 else 0.0)
        out[name] = dict(gross=gross, cost=cost, n=n)
    mn = 0.5 * (out["buy"]["gross"] - out["buy"]["cost"]) + 0.5 * (-out["sell"]["gross"] - out["sell"]["cost"])
    return dict(mn=mn, buy_net=out["buy"]["gross"] - out["buy"]["cost"], sell_gross=out["sell"]["gross"],
                n_buy=out["buy"]["n"], n_sell=out["sell"]["n"])


def h4_prepare() -> dict:
    rows = []
    for line in open(COVERAGE, encoding="utf-8"):
        try:
            o = json.loads(line)
        except ValueError:
            continue
        t = str(o.get("ticker", ""))
        if t and not t.split(".")[0].isdigit():
            rows.append(o)
    sd, sp = load_series("SPY")
    m = sd >= np.datetime64(H4_START)
    trading = [date.fromisoformat(str(d)) for d in sd[m]]
    spy = sp[m]
    tickers, R, missing = [], [], []
    for t in sorted({r["ticker"] for r in rows}):
        try:
            d, p = load_series(yahoo_symbol(t))
        except FileNotFoundError:
            missing.append(t)
            continue
        pos = np.searchsorted(d, sd[m])
        ok = (pos < len(d)) & (d[np.minimum(pos, len(d) - 1)] == sd[m])
        px = np.where(ok, p[np.minimum(pos, len(d) - 1)], np.nan)
        tickers.append(t)
        R.append(px)
    P = np.array(R).T
    rets = np.vstack([np.full(P.shape[1], np.nan), P[1:] / P[:-1] - 1.0])
    spy_r = np.concatenate([[0.0], spy[1:] / spy[:-1] - 1.0])
    cal = np.concatenate([[0], np.diff(np.array([d.toordinal() for d in trading]))])
    pos = h4_positions(rows, tickers, trading)
    first = int(np.argmax(np.abs(pos).sum(axis=1) > 0))
    return dict(rows=rows, trading=trading, tickers=tickers, missing=missing, rets=rets, spy_r=spy_r,
                cal=cal, pos=pos, first=first)


def run_h4(rng, fund_med: float, tradable: set[str]) -> dict:
    D = h4_prepare()
    trading, tickers, missing = D["trading"], D["tickers"], D["missing"]
    rets, spy_r, cal, pos, first = D["rets"], D["spy_r"], D["cal"], D["pos"], D["first"]
    pf = h4_portfolio(pos, rets, fund_med, cal)
    sl = slice(max(first, 1), None)
    mn = pf["mn"][sl]
    buy_ex = (pf["buy_net"] - spy_r)[sl]
    sell_ex = (spy_r - pf["sell_gross"])[sl]
    null = np.empty(H4_PLACEBO_RUNS)
    T = pos.shape[0]
    span = T - first
    for b in range(H4_PLACEBO_RUNS):
        pz = pos.copy()
        for c in range(pz.shape[1]):
            k = int(rng.integers(10, max(11, span - 10)))
            seg = pz[first:, c]
            pz[first:, c] = np.roll(seg, k)
        null[b] = float(np.prod(1 + h4_portfolio(pz, rets, fund_med, cal)["mn"][sl]) - 1)
    cum = float(np.prod(1 + mn) - 1)
    pc = pctl_of(cum, null)
    sub_cols = [i for i, t in enumerate(tickers) if t.replace(".", "") in tradable]
    sub = None
    if sub_cols:
        pfs = h4_portfolio(pos[:, sub_cols], rets[:, sub_cols], fund_med, cal)
        sub = dict(n_tickers=len(sub_cols), tickers=[tickers[i] for i in sub_cols],
                   mn_cum=float(np.prod(1 + pfs["mn"][sl]) - 1),
                   avg_buy=float(pfs["n_buy"][sl].mean()), avg_sell=float(pfs["n_sell"][sl].mean()))
    c1 = bool(cum > 0)
    c2 = bool(pc >= PCTL_BAR)
    blk = dict(start=str(trading[sl.start]), end=str(trading[-1]), n_days=int(len(mn)), n_tickers=len(tickers),
               missing_prices=missing, coverage_sha256=sha256_file(COVERAGE),
               mn_cum=cum, mn_perf=perf(mn), buy_minus_spy_cum=float(np.prod(1 + pf["buy_net"][sl]) - np.prod(1 + spy_r[sl])),
               spy_minus_sell_cum=float(np.prod(1 + spy_r[sl]) - np.prod(1 + pf["sell_gross"][sl])),
               buy_cum=float(np.prod(1 + pf["buy_net"][sl]) - 1), sell_cum=float(np.prod(1 + pf["sell_gross"][sl]) - 1),
               spy_cum=float(np.prod(1 + spy_r[sl]) - 1),
               avg_n_buy=float(pf["n_buy"][sl].mean()), avg_n_sell=float(pf["n_sell"][sl].mean()),
               placebo=dict(runs=H4_PLACEBO_RUNS, median=float(np.median(null)), p80=float(np.percentile(null, 80)),
                            p95=float(np.percentile(null, 95)), pctl=pc),
               tradable_subset=sub, checks=dict(c1_cum_gt0=c1, c2_placebo_ge80=c2, c3="不適用", c4="不適用"),
               note="樣本不到一季,只當參考")
    blk["verdict"] = verdict(c1, [c2])
    blk["_daily"] = dict(dates=[str(d) for d in trading[sl]], mn=mn.tolist(), buy_ex=buy_ex.tolist(), sell_ex=sell_ex.tolist(),
                         n_buy=pf["n_buy"][sl].tolist(), n_sell=pf["n_sell"][sl].tolist())
    return blk


def h4_forward_status(n_oos: int, oos_cum: float, pctl: float, last_day: date) -> str:
    if n_oos == 0:
        return "尚未開始（規則寫死後還沒有新的收盤）"
    if oos_cum <= H4_KILL:
        return "停止：樣本外累積 ≤ −5%"
    if last_day < H4_CHECK_3M:
        return f"進行中（三個月檢查 {H4_CHECK_3M.isoformat()}）"
    ok = oos_cum > 0 and np.isfinite(pctl) and pctl >= PCTL_BAR
    if last_day < H4_CHECK_6M:
        if ok:
            return "三個月檢查通過：可以討論實際執行方式"
        return "三個月檢查：繼續觀察到六個月" if oos_cum > 0 else "三個月檢查未通過：停止"
    return "六個月：通過" if ok else "六個月：未通過，結案"


def fetch_h4() -> int:
    import requests
    HYPO_DIR.mkdir(parents=True, exist_ok=True)
    s = requests.Session()
    p1 = int(datetime(2026, 6, 1, tzinfo=timezone.utc).timestamp())
    want = [("SPY", 0)] + [(yahoo_symbol(t), p1) for t in us_tickers_from_coverage()]
    bad = []
    for t, p in want:
        try:
            d = yahoo_daily(t, s, p)
            tmp = HYPO_DIR / (safe_name(t) + "_1d.json.tmp")
            tmp.write_text(json.dumps(d, ensure_ascii=False), encoding="utf-8")
            tmp.replace(HYPO_DIR / (safe_name(t) + "_1d.json"))
        except Exception as e:
            bad.append(f"{t}: {type(e).__name__}: {e}")
        time.sleep(0.4)
    print(f"抓價 {len(want) - len(bad)}/{len(want)} 檔" + (f";失敗 {bad}" if bad else ""))
    return len(bad)


def _h4_seg(mask: np.ndarray, pf: dict | None, spy_r: np.ndarray, trading: list[date]) -> dict:
    if pf is None or not mask.any():
        return dict(n_days=0)
    idx = np.flatnonzero(mask)
    cum = lambda x: float(np.prod(1 + x[mask]) - 1)
    return dict(n_days=int(mask.sum()), start=str(trading[idx[0]]), end=str(trading[idx[-1]]),
                mn_cum=cum(pf["mn"]), buy_cum=cum(pf["buy_net"]), sell_cum=cum(pf["sell_gross"]), spy_cum=cum(spy_r),
                avg_n_buy=float(pf["n_buy"][mask].mean()), avg_n_sell=float(pf["n_sell"][mask].mean()))


def run_h4_forward(do_fetch: bool = True) -> int:
    sys.stdout.reconfigure(encoding="utf-8")
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    fetch_fail = fetch_h4() if do_fetch else None
    _, fund_med = funding_rates()
    P = load_panel()
    tradable = {str(sym) for sym, tr in zip(P["symbols"], P["trade"]) if tr}
    D = h4_prepare()
    trading, tickers, rets, spy_r, cal, pos = D["trading"], D["tickers"], D["rets"], D["spy_r"], D["cal"], D["pos"]
    first = max(D["first"], 1)
    idx = np.arange(len(trading))
    oos = np.array([d >= H4_OOS_START for d in trading]) & (idx >= first)
    ins = (~oos) & (idx >= first)
    pf = h4_portfolio(pos, rets, fund_med, cal)
    sub_cols = [i for i, t in enumerate(tickers) if t.replace(".", "") in tradable]
    pfs = h4_portfolio(pos[:, sub_cols], rets[:, sub_cols], fund_med, cal) if sub_cols else None
    r_in, r_oos = _h4_seg(ins, pf, spy_r, trading), _h4_seg(oos, pf, spy_r, trading)
    n_oos = int(oos.sum())
    pctl, null_q = float("nan"), None
    if n_oos >= H4_OOS_MIN_DAYS:
        rng = np.random.default_rng(SEED + 4)
        o_idx = np.flatnonzero(oos)
        null = np.empty(H4_PLACEBO_RUNS)
        for b in range(H4_PLACEBO_RUNS):
            pz = pos.copy()
            for c in range(pz.shape[1]):
                k = int(rng.integers(5, max(6, n_oos - 5)))
                pz[o_idx, c] = np.roll(pz[o_idx, c], k)
            null[b] = float(np.prod(1 + h4_portfolio(pz, rets, fund_med, cal)["mn"][oos]) - 1)
        pctl = pctl_of(r_oos["mn_cum"], null)
        null_q = dict(median=float(np.median(null)), p80=float(np.percentile(null, 80)))
    status = h4_forward_status(n_oos, r_oos.get("mn_cum", 0.0), pctl, trading[-1])
    R = dict(generated_utc=datetime.now(timezone.utc).isoformat(timespec="seconds"),
             prereg=FWD_PREREG_NAME, prereg_sha256=sha256_file(HERE / "docs" / FWD_PREREG_NAME),
             coverage_sha256=sha256_file(COVERAGE), last_close=str(trading[-1]), oos_start=H4_OOS_START.isoformat(),
             n_tickers=len(tickers), missing_prices=D["missing"], fetch_failed=fetch_fail,
             in_sample=r_in, oos=r_oos, oos_placebo_pctl=pctl, oos_placebo=null_q,
             tradable_tickers=[tickers[i] for i in sub_cols],
             tradable_in=_h4_seg(ins, pfs, spy_r, trading), tradable_oos=_h4_seg(oos, pfs, spy_r, trading),
             status=status)
    (OUT_DIR / "h4_forward.json").write_text(json.dumps(R, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
    with open(OUT_DIR / "h4_forward_log.jsonl", "a", encoding="utf-8") as f:
        f.write(json.dumps(dict(generated_utc=R["generated_utc"], last_close=R["last_close"], n_oos=n_oos,
                                oos_mn_cum=r_oos.get("mn_cum"), oos_placebo_pctl=pctl,
                                tradable_oos_mn_cum=R["tradable_oos"].get("mn_cum"), status=status),
                           ensure_ascii=False, default=str) + "\n")
    L = ["# 自家研究評等：往前驗證（G5 H4）", "",
         f"> 規則沿用 G5 預先登記的 H4（commit 0285e0e）；驗證辦法見 `docs/{FWD_PREREG_NAME}`。",
         f"> 規則寫死之後的區段從 {H4_OOS_START.isoformat()} 的報酬起算；這次用到 {R['last_close']} 收盤。**僅供研究，不構成投資建議。**", "",
         f"## 目前狀態：{status}", "",
         "| 區段 | 交易日 | 買進組減賣出組（各半） | 買進組 | 賣出組 | SPY | 平均檔數（買 / 賣） |", "|---|---|---|---|---|---|---|"]
    for lab, r in (("規則寫死前", r_in), ("規則寫死後", r_oos),
                   ("幣安可交易子集・寫死前", R["tradable_in"]), ("幣安可交易子集・寫死後", R["tradable_oos"])):
        if not r.get("n_days"):
            L.append(f"| {lab} | 0 | — | — | — | — | — |")
            continue
        L.append(f"| {lab}（{r['start']} ~ {r['end']}） | {r['n_days']} | {pct(r['mn_cum'])} | {pct(r['buy_cum'])} | "
                 f"{pct(r['sell_cum'])} | {pct(r['spy_cum'])} | {num(r['avg_n_buy'], 1)} / {num(r['avg_n_sell'], 1)} |")
    L += ["", f"隨機對照（規則寫死後滿 {H4_OOS_MIN_DAYS} 個交易日才算）：" +
          (f"百分位 {num(pctl, 0)}；中位數 {pct(null_q['median'])}、80 百分位 {pct(null_q['p80'])}" if null_q else
           f"尚未滿 {H4_OOS_MIN_DAYS} 天（目前 {n_oos} 天）"), "",
          "判定（寫死）：任何一次寫死後累積 ≤ −5% 就停；2027-01-07 三個月檢查：> 0 且隨機對照 ≥ 80 百分位 → 可以討論實際執行方式，"
          "> 0 但未達 → 繼續到六個月，≤ 0 → 停；2027-04-07 六個月：同條件判通過或結案。幣安子集只用來判斷幣安適不適合執行，不參與判定。",
          "", "賣出組是「賣出評等那些股票本身的漲跌」，越低代表放空越賺。"]
    if D["missing"]:
        L += ["", f"抓不到價格而略過：{', '.join(D['missing'])}"]
    (OUT_DIR / "h4_forward.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print(f"狀態:{status}")
    print(f"寫死前 {r_in.get('n_days', 0)} 天 {pct(r_in.get('mn_cum'))}|寫死後 {n_oos} 天 {pct(r_oos.get('mn_cum'))}")
    print(f"報告:{OUT_DIR / 'h4_forward.md'}")
    return 0


def pct(x, d=2) -> str:
    return "—" if x is None or (isinstance(x, float) and not np.isfinite(x)) else f"{x * 100:+.{d}f}%"


def num(x, d=2) -> str:
    return "—" if x is None or (isinstance(x, float) and not np.isfinite(x)) else f"{x:.{d}f}"


def write_report(R: dict) -> str:
    L = []
    a = L.append
    a("# G5 美股假設驅動策略：回測結果")
    a("")
    a(f"> 產生 {R['generated_utc']}｜預先登記 `{PREREG.name}`（sha256 前 12 碼 {R['prereg_sha256'][:12]}，commit 0285e0e）")
    a("> 判定標準在看到結果前寫死：扣成本後 > 0、贏過隨機對照的 80 百分位、2022 年後仍成立、不靠少數幾筆。四項全過才算「可以紙上交易試」。")
    a("> **僅供研究，不構成投資建議。** 回測用美股現貨價代替幣安永續價。")
    a("")
    a("## 總表")
    a("")
    a("| 假設 | 判定 | 主要數字 | 隨機對照百分位 | 樣本 |")
    a("|---|---|---|---|---|")
    h1 = R["H1"][R["H1"]["primary"]]
    a(f"| H1 財報前卡位（5 天） | **{h1['verdict']}** | 每筆淨超額 {pct(h1['mean_net_ex'], 3)} | {num(h1['placebo']['pctl'], 0)} | {h1['n']} 筆 |")
    h2 = R["H2"]["SPY"]["main"]
    a(f"| H2 FOMC 前（SPY） | **{h2['verdict']}** | 每次淨報酬 {pct(h2['mean_net'], 3)} | {num(h2['placebo']['pctl'], 0)} | {h2['n']} 次 |")
    h3 = R["H3"]["QQQ"]
    a(f"| H3 恐慌指數期限結構（QQQ，1 倍） | **{h3['verdict']}** | Sharpe {num(h3['main']['sharpe'])} vs 持有 {num(h3['hold_1x']['sharpe'])}；"
      f"回撤 {pct(h3['main']['maxdd'], 1)} vs {pct(h3['hold_1x']['maxdd'], 1)} | {num(h3['placebo']['pctl'], 0)} | {h3['n_days']} 天 |")
    h4 = R["H4"]
    a(f"| H4 自家研究評等（市場中性） | **{h4['verdict']}**（只當參考） | 累積淨報酬 {pct(h4['mn_cum'])} | {num(h4['placebo']['pctl'], 0)} | {h4['n_days']} 天、{h4['n_tickers']} 檔 |")
    a("")
    a("## H1 財報前卡位")
    a("")
    a(f"資金費：{R['H1']['n_funding_measured']} 檔用幣安實測，其餘用中位數 {pct(R['H1']['funding_default'], 1)} / 年。")
    a("")
    a("| 持有 | 筆數 | 每筆淨超額 | 中位數 | 每筆淨報酬 | 同期 SPY | 勝率 | t | 對照中位數 | 對照 80 百分位 | 百分位 | 判定 |")
    a("|---|---|---|---|---|---|---|---|---|---|---|---|")
    for hold in H1_HOLDS:
        b = R["H1"][f"hold_{hold}"]
        a(f"| {hold} 天 | {b['n']} | {pct(b['mean_net_ex'], 3)} | {pct(b['median_net_ex'], 3)} | {pct(b['mean_net'], 3)} | {pct(b['mean_mkt'], 3)} | "
          f"{num(b['win_rate_ex'] * 100, 1)}% | {num(b['t_net_ex'])} | {pct(b['placebo']['median'], 3)} | {pct(b['placebo']['p80'], 3)} | "
          f"{num(b['placebo']['pctl'], 0)} | {b['verdict']} |")
    a("")
    a(f"主要（5 天）四項檢查：{json.dumps(h1['checks'], ensure_ascii=False)}；拿掉最好 5% 後每筆淨超額 {pct(h1['drop_top5_mean_net_ex'], 3)}")
    a("")
    a("| 分期 | 筆數 | 每筆淨超額 | 每筆淨報酬 |")
    a("|---|---|---|---|")
    for k, v in h1["periods"].items():
        a(f"| {k} | {v['n']} | {pct(v['mean_net_ex'], 3)} | {pct(v['mean_net'], 3)} |")
    a("")
    a("| 公布時段 | 筆數 | 每筆淨超額 |")
    a("|---|---|---|")
    for k, v in h1["by_timing"].items():
        a(f"| {k} | {v['n']} | {pct(v['mean_net_ex'], 3)} |")
    a("")
    t = h1["tradable"]
    a(f"幣安永續成交量夠的子集：{t['n']} 筆，每筆淨超額 {pct(t['mean_net_ex'], 3)}、每筆淨報酬 {pct(t['mean_net'], 3)}。")
    a("")
    p = h1["portfolio"]
    a("| 組合模擬（每筆 ≤ 5%） | 年化 | 波動 | Sharpe | 最大回撤 |")
    a("|---|---|---|---|---|")
    for k, lab in (("long_only", "只做多"), ("hedged", "做多＋同權重放空 SPY"), ("spy_matched", "同曝險只持 SPY"),
                   ("tradable_long_only", "可交易子集只做多"), ("tradable_hedged", "可交易子集＋避險")):
        q = p[k]
        a(f"| {lab} | {pct(q.get('cagr'), 1)} | {pct(q.get('vol'), 1)} | {num(q.get('sharpe'))} | {pct(q.get('maxdd'), 1)} |")
    a("")
    a("## H2 FOMC 前")
    a("")
    a(f"會議日期：聯準會官網排定會議 {R['H2']['fomc']['n']} 次（sha256 前 12 碼 {R['H2']['fomc']['sha256'][:12]}）。")
    a("")
    a("| 標的 / 窗口 | 次數 | 每次淨報酬 | 勝率 | t | 2009–2015 | 2016– | 2022– | 對照 80 百分位 | 百分位 | 判定 |")
    a("|---|---|---|---|---|---|---|---|---|---|---|")
    for tk in ("SPY", "QQQ"):
        for key, lab in (("main", "t−1→t"), ("day_before", "t−2→t−1"), ("funding_5pct", "t−1→t，資金費 5%")):
            b = R["H2"][tk][key]
            pr = b["periods"]
            a(f"| {tk} {lab} | {b['n']} | {pct(b['mean_net'], 3)} | {num(b['win_rate'] * 100, 1)}% | {num(b['t_net'])} | "
              f"{pct(pr['2009–2015']['mean_net'], 3)} | {pct(pr['2016–']['mean_net'], 3)} | {pct(pr['2022–']['mean_net'], 3)} | "
              f"{pct(b['placebo']['p80'], 3)} | {num(b['placebo']['pctl'], 0)} | {b['verdict']} |")
    a("")
    a(f"主要（SPY t−1→t）四項檢查：{json.dumps(h2['checks'], ensure_ascii=False)}；拿掉最好 5% 後 {pct(h2['drop_top5_mean_net'], 3)}")
    a("")
    a("## H3 恐慌指數期限結構")
    a("")
    for tk in ("QQQ", "SPY"):
        b = R["H3"][tk]
        a(f"### {tk}（{b['start']} ~ {b['end']}）")
        a("")
        a("| 版本 | 年化 | 波動 | Sharpe | 最大回撤 | Calmar | 在倉比例 | 每年進場次數（換倉約為 2 倍） |")
        a("|---|---|---|---|---|---|---|---|")
        for k, lab in (("hold_1x", "持有 1 倍"), ("hold_2x", "持有 2 倍")):
            q = b[k]
            a(f"| {lab} | {pct(q['cagr'], 1)} | {pct(q['vol'], 1)} | {num(q['sharpe'])} | {pct(q['maxdd'], 1)} | {num(q['calmar'])} | 100% | — |")
        for k, q in b["variants"].items():
            a(f"| {k} | {pct(q['cagr'], 1)} | {pct(q['vol'], 1)} | {num(q['sharpe'])} | {pct(q['maxdd'], 1)} | {num(q['calmar'])} | "
              f"{num(q['invested_frac'] * 100, 0)}% | {num(q['entries_per_year'], 1)} |")
        a("")
        a(f"主要（門檻 1.0、隔天執行、1 倍）四項檢查：{json.dumps(b['checks'], ensure_ascii=False)}；判定 **{b['verdict']}**；"
          f"Sharpe 贏持有的年份 {b['years_strategy_sharpe_wins']}；2022 年起 Sharpe {num(b['recent']['strategy_sharpe'])} vs 持有 {num(b['recent']['hold_sharpe'])}；"
          f"隨機對照 Sharpe 中位數 {num(b['placebo']['median'])}、80 百分位 {num(b['placebo']['p80'])}、真實百分位 {num(b['placebo']['pctl'], 0)}。")
        a("")
        al = b["alt_start"]
        a(f"起點敏感度（登記文件 §1 寫 2007-12 起、§2 寫取共同交易日，兩處不一致，兩個都報）：從 {al['start']} 起算，"
          f"Sharpe {num(al['main']['sharpe'])} vs 持有 {num(al['hold_1x']['sharpe'])}；回撤 {pct(al['main']['maxdd'], 1)} vs {pct(al['hold_1x']['maxdd'], 1)}；"
          f"隨機對照百分位 {num(al['placebo_pctl'], 0)}；贏持有的年份 {al['years_strategy_sharpe_wins']}；四項 {json.dumps(al['checks'], ensure_ascii=False)}；判定 **{al['verdict']}**。")
        a("")
        a("| 年 | 策略 | 持有 | 策略 Sharpe | 持有 Sharpe |")
        a("|---|---|---|---|---|")
        for y, v in b["by_year"].items():
            a(f"| {y} | {pct(v['strategy'], 1)} | {pct(v['hold'], 1)} | {num(v['strategy_sharpe'])} | {num(v['hold_sharpe'])} |")
        a("")
    a("## H4 自家研究評等（只當參考）")
    a("")
    a(f"{h4['start']} ~ {h4['end']}，{h4['n_days']} 個交易日、{h4['n_tickers']} 檔美股；平均每天買進籃 {num(h4['avg_n_buy'], 1)} 檔、賣出籃 {num(h4['avg_n_sell'], 1)} 檔。")
    a("")
    a("| 項目 | 數字 |")
    a("|---|---|")
    a(f"| 市場中性累積淨報酬（0.5 買進 − 0.5 賣出） | {pct(h4['mn_cum'])} |")
    a(f"| 買進籃累積（扣成本） | {pct(h4['buy_cum'])} |")
    a(f"| 賣出籃累積（未扣成本，越低代表放空越賺） | {pct(h4['sell_cum'])} |")
    a(f"| SPY 同期 | {pct(h4['spy_cum'])} |")
    a(f"| 隨機對照：中位數 / 80 百分位 / 真實百分位 | {pct(h4['placebo']['median'])} / {pct(h4['placebo']['p80'])} / {num(h4['placebo']['pctl'], 0)} |")
    if h4.get("tradable_subset"):
        s = h4["tradable_subset"]
        a(f"| 幣安有永續的子集（{s['n_tickers']} 檔）市場中性累積 | {pct(s['mn_cum'])} |")
    a("")
    if h4["missing_prices"]:
        a(f"抓不到價格而略過：{', '.join(h4['missing_prices'])}")
        a("")
    a("## 獨立驗收（2026-10-07）")
    a("")
    for line in VERIFY_NOTES:
        a(f"- {line}")
    a("")
    a("## 資料與版本")
    a("")
    a(f"- G2 面板 sha256 `{PANEL_SHA[:12]}`（唯讀，已驗）；coverage_history sha256 前 12 碼 {h4['coverage_sha256'][:12]}；FOMC 清單 sha256 前 12 碼 {R['H2']['fomc']['sha256'][:12]}")
    a(f"- Yahoo 日線抓取時間：{R.get('fetch_utc')}")
    a(f"- 成本：每邊 0.07%；資金費 QQQ / SPY {F_INDEX * 100:.1f}% / 年，個股用幣安實測或中位數；空單不計資金費收入。隨機種子 {SEED}。")
    return "\n".join(L) + "\n"


def run_all() -> int:
    sys.stdout.reconfigure(encoding="utf-8")
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(SEED)
    fund, fund_med = funding_rates()
    P = load_panel()
    print("H1 財報前卡位 …", flush=True)
    h1, h1_rows = run_h1(P, fund, fund_med, rng)
    print("H2 FOMC 前 …", flush=True)
    h2 = run_h2(rng)
    print("H3 恐慌指數期限結構 …", flush=True)
    h3 = run_h3(rng)
    print("H4 自家研究評等 …", flush=True)
    tradable = {str(s) for s, tr in zip(P["symbols"], P["trade"]) if tr}
    h4 = run_h4(rng, fund_med, tradable)
    log = json.loads((HYPO_DIR / "fetch_log.json").read_text(encoding="utf-8")) if (HYPO_DIR / "fetch_log.json").exists() else {}
    R = dict(generated_utc=datetime.now(timezone.utc).isoformat(timespec="seconds"), prereg_sha256=sha256_file(PREREG),
             fetch_utc=log.get("fetched_utc"), fetch_failed=log.get("failed"), seed=SEED,
             H1=h1, H2=h2, H3=h3, H4=h4)
    with open(OUT_DIR / "h1_events.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(h1_rows[0].keys()))
        w.writeheader()
        w.writerows(h1_rows)
    with open(OUT_DIR / "h2_events.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["ticker", "window", "fomc", "entry", "exit", "r", "net"])
        for tk in ("SPY", "QQQ"):
            for key in ("main", "day_before"):
                for e in h2[tk][key]["_events"]:
                    w.writerow([tk, key, e["fomc"], e["entry"], e["exit"], e["r"], e["net"]])
    for tk in ("QQQ", "SPY"):
        dd = h3[tk].pop("_daily")
        with open(OUT_DIR / f"h3_daily_{tk}.csv", "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["date", "vix_ratio_prev_close", "strategy", "hold"])
            for i, d in enumerate(dd["dates"]):
                w.writerow([d, dd["ratio"][i], dd["strategy"][i], dd["hold"][i]])
    dd = h4.pop("_daily")
    with open(OUT_DIR / "h4_daily.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["date", "market_neutral", "buy_minus_spy", "spy_minus_sell", "n_buy", "n_sell"])
        for i, d in enumerate(dd["dates"]):
            w.writerow([d, dd["mn"][i], dd["buy_ex"][i], dd["sell_ex"][i], dd["n_buy"][i], dd["n_sell"][i]])
    for tk in ("SPY", "QQQ"):
        for key in ("main", "day_before", "funding_5pct"):
            h2[tk][key].pop("_events", None)
    (OUT_DIR / "results.json").write_text(json.dumps(R, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
    (OUT_DIR / "report.md").write_text(write_report(R), encoding="utf-8")
    print(f"完成:{OUT_DIR / 'report.md'}")
    for k, v in (("H1", h1[h1['primary']]['verdict']), ("H2", h2['SPY']['main']['verdict']),
                 ("H3", h3['QQQ']['verdict']), ("H4", h4['verdict'])):
        print(f"  {k}: {v}")
    return 0


def selftest() -> int:
    sys.stdout.reconfigure(encoding="utf-8")
    fails, done = [], []

    def ck(name, cond):
        print(("PASS " if cond else "FAIL ") + name)
        done.append(name)
        if not cond:
            fails.append(name)

    T, N = 60, 2
    days = np.arange(np.datetime64("2020-01-01"), np.datetime64("2020-01-01") + T)
    close = np.cumprod(np.full((T, N), 1.001), axis=0)
    P = dict(days=days, symbols=np.array(["AAA", "BBB"]), close=close, mkt_close=np.ones(T),
             first_bar=np.array([0, 0]), ev_j=np.array([0, 1, 1]), ev_d0=np.array([20, 40, 43]),
             ev_timing=np.array(["post", "pre", "pre"]), trade=np.array([True, False]))
    ev = h1_windows(P, 5)
    ck("H1 視窗 e=d0−6、x=d0−1", any(v["e"] == 14 and v["x"] == 19 for v in ev))
    ck("H1 持有期內有另一次財報就跳過", not any(v["d0"] == 43 for v in ev))
    res = h1_returns(P, np.array([0]), np.array([14]), np.array([19]), np.array([0.0]))
    ck("H1 淨報酬 = 價格報酬 − 0.14%", abs(res["net"][0] - ((1.001 ** 5 - 1) - 0.0014)) < 1e-12)
    al = h1_allowed_entries(P, 5)
    ck("H1 對照不碰財報區間", len(al[0]) > 0 and not any(max(int(e), 14) <= min(int(e) + 5, 21) for e in al[0]))
    ret = np.array([0.0, 0.01, 0.02, -0.03, 0.01])
    sig = np.array([1.0, 0.0, 1.0, 1.0, 0.0])
    s = h3_strategy(ret, sig, np.ones(5), 1.0, 1, 0.0)
    ck("H3 lag=1:第 1 天用第 0 天訊號", abs(s[0] - (0.01 - COST_SIDE)) < 1e-12)
    ck("H3 lag=1:第 2 天訊號 0 → 空手並付出場成本", abs(s[1] - (-COST_SIDE)) < 1e-12)
    tr = [date(2026, 10, 5), date(2026, 10, 6), date(2026, 10, 7)]
    ck("H4 盤前評等當天收盤生效", effective_date("2026-10-06T19:02:00", tr) == date(2026, 10, 6))
    ck("H4 收盤後評等下一交易日生效", effective_date("2026-10-07T05:30:00", tr) == date(2026, 10, 7))
    pos = h4_positions([dict(ts="2026-10-06T19:02:00", ticker="X", rating="BUY")], ["X"], tr)
    ck("H4 部位從生效日的下一天報酬開始", pos[1, 0] == 0 and pos[2, 0] == 1)
    ck("百分位計算", pctl_of(2.0, np.array([1.0, 2.0, 3.0, 4.0])) == 50.0)
    ck("判定:第 1 項沒過 → 不建議", verdict(False, [True, True]) == "不建議")
    ck("判定:其餘有沒過 → 邊緣", verdict(True, [True, False]) == "邊緣")
    ck("往前驗證:沒有樣本外資料 → 尚未開始", h4_forward_status(0, 0.0, float("nan"), date(2026, 10, 6)).startswith("尚未開始"))
    ck("往前驗證:累積 ≤ −5% → 停止", h4_forward_status(30, -0.05, 90.0, date(2026, 12, 1)).startswith("停止"))
    ck("往前驗證:三個月前 → 進行中", h4_forward_status(30, 0.02, 90.0, date(2026, 12, 31)).startswith("進行中"))
    ck("往前驗證:三個月 > 0 且 ≥ 80 → 可以討論執行", h4_forward_status(60, 0.02, 85.0, date(2027, 1, 7)).startswith("三個月檢查通過"))
    ck("往前驗證:三個月 > 0 未達 80 → 繼續", h4_forward_status(60, 0.02, 60.0, date(2027, 1, 8)) == "三個月檢查：繼續觀察到六個月")
    ck("往前驗證:三個月 ≤ 0 → 停止", h4_forward_status(60, -0.01, 60.0, date(2027, 1, 8)) == "三個月檢查未通過：停止")
    ck("往前驗證:六個月未達 → 結案", h4_forward_status(120, 0.01, 70.0, date(2027, 4, 7)) == "六個月：未通過，結案")
    print(f"hypo_lab: {len(done) - len(fails)}/{len(done)} 通過")
    return 0 if not fails else 1


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="G5 美股假設驅動策略實驗室(研究沙盒)")
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--fetch", action="store_true")
    ap.add_argument("--run", action="store_true")
    ap.add_argument("--h4-forward", action="store_true", help="H4 自家評等往前驗證:抓最新收盤、重算、寫 h4_forward.md")
    ap.add_argument("--no-fetch", action="store_true", help="搭配 --h4-forward:不抓價,用快取")
    a = ap.parse_args(argv)
    if a.selftest:
        return selftest()
    if a.fetch:
        sys.stdout.reconfigure(encoding="utf-8")
        return fetch_all()
    if a.h4_forward:
        return run_h4_forward(do_fetch=not a.no_fetch)
    if a.run:
        return run_all()
    ap.print_help()
    return 0


if __name__ == "__main__":
    sys.exit(main())
