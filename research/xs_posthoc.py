#!/usr/bin/env python3
# -*- coding: utf-8 -*-
import sys

try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass

import argparse
import json
import os
from datetime import datetime, timezone

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)
import crypto_panel
import xs_lab as xl

OUT = os.path.join(HERE, "research_out", "xs_lab", "posthoc.md")
ANN = xl.ANN
LAGS = (-1, 0, 1, 2, 3, 5, 10, 20, 40, 60, 120)
FEE = 0.0005


def _pct(x, d=1):
    return "—" if x is None or not np.isfinite(x) else "%+.*f%%" % (d, 100.0 * x)


def contributions(W, prep):
    r = np.nan_to_num(prep["ret"], nan=0.0)
    f = np.nan_to_num(prep["fund"], nan=0.0)
    return W[:-1] * (r[1:] - f[1:])


def turnover_matrix(W, prep):
    r = np.nan_to_num(prep["ret"], nan=0.0)
    drift = np.zeros_like(W)
    drift[1:] = W[:-1] * (1.0 + r[1:])
    return np.abs(W - drift)


def load_ranges(prep, cache=None):
    cache = cache or crypto_panel.CACHE
    T, N = prep["ret"].shape
    d0 = int(prep["days"][0])
    out = np.full((T, N), np.nan)
    for j, s in enumerate(prep["symbols"]):
        p = os.path.join(cache, "kl_1d", crypto_panel.safe_name(str(s)) + ".csv")
        if not os.path.exists(p):
            continue
        try:
            df = pd.read_csv(p, usecols=["open_time", "high", "low"])
        except Exception:
            continue
        idx = (df["open_time"].values // crypto_panel.DAY_MS - d0).astype(int)
        ok = (idx >= 0) & (idx < T) & (df["low"].values > 0)
        out[idx[ok], j] = df["high"].values[ok] / df["low"].values[ok] - 1.0
    return out


def range_cost(W, prep, rng, frac, fee=FEE):
    tm = turnover_matrix(W, prep)
    with np.errstate(all="ignore"):
        med = np.nanmedian(np.where(np.isfinite(rng), rng, np.nan), axis=1)
    med = np.where(np.isfinite(med), med, 0.05)
    r2 = np.where(np.isfinite(rng), rng, med[:, None])
    return (tm * (fee + frac * r2)).sum(axis=1)[:-1]


def series_stats(net, mkt=None, hedge=None):
    net = np.asarray(net, dtype=float)
    p = xl.perf(net)
    out = dict(ann=p["ann_ret"], sharpe=p["sharpe"], t=p["t"], maxdd=p["maxdd"], n=len(net))
    if mkt is not None and hedge is not None:
        out["t_stat"] = xl.stat_t(net, hedge, mkt)
    return out


def worst_window(net, k):
    c = np.concatenate([[0.0], np.cumsum(net)])
    return float((c[k:] - c[:-k]).min()) if len(net) >= k else float("nan")


def analyse(prep, cfg, null_t=None, relabel_stats=None, rng=None, prep_old=None):
    sig = xl.make_signal(cfg["family"], cfg["L"], prep)
    W = xl.build_weights(sig, prep, cfg["H"])
    sl = xl.active_slice(W)
    sim = xl.simulate(W, prep["ret"], prep["fund"])
    days = prep["days"][1:][sl]
    mkt = prep["mkt"][1:][sl]
    hedge = xl.hedge_series(W, prep)[0][sl]
    net, gross, cost = sim["net"][sl], sim["gross"][sl], sim["cost"][sl]
    C = contributions(W, prep)[sl]
    res = dict(base=series_stats(net, mkt, hedge))
    n = len(net)
    yr = np.array([datetime.fromtimestamp(int(d) * 86400, tz=timezone.utc).year for d in days])
    order = np.argsort(-net)
    top10, top1p = order[:10], order[:max(1, n // 100)]
    tot = float(net.sum())
    res["top10_share"] = float(net[top10].sum() / tot) if tot else float("nan")
    res["top1pct_share"] = float(net[top1p].sum() / tot) if tot else float("nan")
    keep = np.ones(n, dtype=bool)
    keep[top10] = False
    res["ex_top10"] = series_stats(net[keep])
    keep = np.ones(n, dtype=bool)
    keep[top1p] = False
    res["ex_top1pct"] = series_stats(net[keep])
    res["worst_days"] = [(crypto_panel._day_str(days[i]), float(net[i])) for i in np.argsort(net)[:5]]
    res["best_days"] = [(crypto_panel._day_str(days[i]), float(net[i])) for i in top10[:5]]
    by_coin = C.sum(axis=0)
    oc = np.argsort(-by_coin)
    res["top_coins"] = [(str(prep["symbols"][j]), float(by_coin[j])) for j in oc[:10]]
    res["bottom_coins"] = [(str(prep["symbols"][j]), float(by_coin[j])) for j in oc[::-1][:5]]
    gsum = float(by_coin.sum())
    res["gross_total"] = gsum
    res["top5_coin_share"] = float(by_coin[oc[:5]].sum() / gsum) if gsum else float("nan")
    res["top10_coin_share"] = float(by_coin[oc[:10]].sum() / gsum) if gsum else float("nan")
    srt = np.sort(by_coin)[::-1]
    res["coins_for_half"] = int(np.argmax(np.cumsum(srt) >= 0.5 * gsum) + 1) if gsum > 0 else None
    res["n_coins_held"] = int((np.abs(W[:-1][sl]).sum(axis=0) > 0).sum())
    res["coins_positive_share"] = float((by_coin > 0).sum() / max(1, (by_coin != 0).sum()))
    W5 = W.copy()
    W5[:, oc[:5]] = 0.0
    s5 = xl.simulate(W5, prep["ret"], prep["fund"])
    res["ex_top5_coins"] = series_stats(s5["net"][sl], mkt, xl.hedge_series(W5, prep)[0][sl])
    res["ex_top5_coins_recent"] = series_stats(s5["net"][sl][yr >= 2025])
    res["top5_names"] = [str(prep["symbols"][j]).replace("USDT", "") for j in oc[:5]]
    f_next = np.nan_to_num(prep["fund"], nan=0.0)[1:][sl]
    ext = np.abs(f_next) > 0.005
    res["extreme_share"] = float(C[ext].sum() / gsum) if gsum else float("nan")
    res["extreme_cells"] = int((ext & (np.abs(W[:-1][sl]) > 0)).sum())
    hot = np.abs(np.nan_to_num(prep["fund"], nan=0.0)) > 0.005
    W2 = np.where(hot, 0.0, W)
    s2 = xl.simulate(W2, prep["ret"], prep["fund"])
    res["ex_extreme"] = series_stats(s2["net"][sl], mkt, xl.hedge_series(W2, prep)[0][sl])
    for name, k in (("delay1", 1), ("delay2", 2)):
        Wd = np.zeros_like(W)
        Wd[k:] = W[:-k]
        Wd = np.where(prep["alive"], Wd, 0.0)
        sd_ = xl.simulate(Wd, prep["ret"], prep["fund"])
        res[name] = series_stats(sd_["net"][sl], mkt, xl.hedge_series(Wd, prep)[0][sl])
    for name, m in (("y2020_21", yr <= 2021), ("from2022", yr >= 2022), ("from2023", yr >= 2023), ("from2024", yr >= 2024), ("from2025", yr >= 2025)):
        res[name] = series_stats(net[m], mkt[m], hedge[m]) if m.sum() > 60 else None
    res["cost"] = {str(k): series_stats(gross - k * cost, mkt, hedge) for k in (1, 2, 3, 5)}
    if rng is not None:
        res["range_cost"] = {}
        for frac in (0.005, 0.01, 0.02):
            rc = range_cost(W, prep, rng, frac)[sl]
            st = series_stats(gross - rc, mkt, hedge)
            st["from2022"] = float((gross - rc)[yr >= 2022].mean() * ANN) if (yr >= 2022).any() else None
            res["range_cost"]["%g" % (100 * frac)] = st
    comp = {}
    for name, x in (("fund", sim["fund"][sl]), ("price", sim["price"][sl])):
        comp[name] = dict(ann=float(x.mean() * ANN), t=xl.nw_t(x), ann22=float(x[yr >= 2022].mean() * ANN) if (yr >= 2022).any() else None,
                          t22=xl.nw_t(x[yr >= 2022]) if (yr >= 2022).sum() > 60 else None,
                          by_year={str(y): float(x[yr == y].sum()) for y in sorted(set(yr.tolist()))})
    res["components"] = comp
    if prep_old is not None:
        ro = xl.evaluate(prep_old, cfg)
        res["seasoned"] = dict(ann=ro["ann_ret"], sharpe=ro["sharpe"], t=ro["t_net"], t_stat=ro["t_stat"]) if ro.get("active") else None
    if null_t is not None:
        a = np.asarray(null_t, dtype=float)
        mean, sd = float(a.mean()), float(a.std(ddof=1))
        t0 = res["base"]["t_stat"]
        res["null_rank"] = dict(n=len(a), ge=int((a >= t0).sum()), max=float(a.max()), p95=float(np.percentile(a, 95)), mean=mean, sd=sd,
                                z=(t0 - max(mean, 0.0)) / sd if sd > 0 else 0.0, z_floor1=(t0 - max(mean, 0.0)) / max(sd, 1.0))
    if relabel_stats:
        res["relabel"] = dict(mean=relabel_stats["mean"], sd=relabel_stats["sd"], z=xl.z_of(res["base"]["t_stat"], relabel_stats))
    lagp = []
    for k in LAGS:
        sk = np.full(sig.shape, np.nan)
        if k > 0:
            sk[k:] = sig[:-k]
        elif k < 0:
            sk[:k] = sig[-k:]
        else:
            sk = sig
        rk = xl.evaluate(prep, cfg, sig=sk)
        lagp.append(dict(lag=int(k), ann=rk["ann_ret"], price=rk["ann_price"], fund=rk["ann_fund"], t_stat=rk["t_stat"], sharpe=rk["sharpe"]))
    res["lag_profile"] = lagp
    Wa = W[:-1][sl]
    wmax = np.abs(Wa).max(axis=1)
    nl, ns = (Wa > 0).sum(axis=1), (Wa < 0).sum(axis=1)
    held = (nl + ns) > 0
    res["weights"] = dict(max=float(wmax.max()), days_over_10pct=int((wmax > 0.10).sum()), min_long=int(nl[held].min()) if held.any() else 0,
                          min_short=int(ns[held].min()) if held.any() else 0, median_names=float(np.median((nl + ns)[held])) if held.any() else 0.0)
    res["worst_windows"] = {str(k): worst_window(net, k) for k in (1, 2, 5)}
    res["turnover"] = float(sim["turn"][sl].mean())
    return res


def render(results, meta, threshold=None):
    L = ["# A 軌過閘之後的事後檢查(探索,不是閘)", "",
         "產生時間 %s。面板 sha256 `%s`。" % (datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC"), meta["sha256"][:12]), "",
         "這裡的每一項都是看過結果才做的,不改變預先登記的判定。目的是找出「這個結果其實靠不住」的證據。"
         "結果審查(AR-32)的完整結論見預先登記文件 §10。", ""]
    for fam, r in results.items():
        b = r["base"]
        L.append("## %s(主參數)" % fam)
        L.append("")
        L.append("基準:年化淨 %s、Sharpe %.2f、淨 t %.2f、扣市場後 t %.2f、最大回撤 %s、每日換手 %.0f%%。" % (
            _pct(b["ann"]), b["sharpe"], b["t"], b["t_stat"], _pct(-b["maxdd"]), 100 * r["turnover"]))
        if r.get("null_rank"):
            nr = r["null_rank"]
            L.append("時間旋轉 null %d 次裡,統計量 ≥ 真實值的有 %d 次(null 最大 %.2f、p95 %.2f、平均 %.2f、標準差 %.2f)。" % (
                nr["n"], nr["ge"], nr["max"], nr["p95"], nr["mean"], nr["sd"]))
            L.append("")
            L.append("| 衡量方式 | z | %s |" % ("對門檻 %.2f" % threshold if threshold else ""))
            L.append("|---|---|---|")
            rows = [("登記的做法(時間旋轉 null)", nr["z"]), ("保守:null 標準差不讓它低於 1", nr["z_floor1"])]
            if r.get("relabel"):
                rows.append(("換標籤 null(對照)", r["relabel"]["z"]))
            for nm, z in rows:
                L.append("| %s | %.2f | %s |" % (nm, z, ("過" if z > threshold else "不過") if threshold else ""))
        L.append("")
        L.append("| 檢查 | 年化淨 | Sharpe | 淨 t | 扣市場後 t |")
        L.append("|---|---|---|---|---|")

        def row(name, s):
            if s is None:
                L.append("| %s | — | — | — | — |" % name)
                return
            L.append("| %s | %s | %.2f | %.2f | %s |" % (name, _pct(s["ann"]), s["sharpe"], s["t"], ("%.2f" % s["t_stat"]) if "t_stat" in s else "—"))
        row("基準", b)
        row("只看 2020~2021 年", r.get("y2020_21"))
        row("只看 2022 年起", r.get("from2022"))
        row("只看 2023 年起", r.get("from2023"))
        row("只看 2024 年起", r.get("from2024"))
        row("只看 2025 年起", r.get("from2025"))
        row("拿掉最好的 10 天(佔總損益 %.0f%%)" % (100 * r["top10_share"]), r["ex_top10"])
        row("拿掉最好的 1%% 天(佔總損益 %.0f%%)" % (100 * r["top1pct_share"]), r["ex_top1pct"])
        row("拿掉貢獻最大的 5 檔幣(%s;佔毛損益 %.0f%%)" % (" / ".join(r["top5_names"]), 100 * r["top5_coin_share"]), r["ex_top5_coins"])
        row("決策日資金費已極端(單日 |資金費| > 0.5%)的幣不做", r["ex_extreme"])
        if r.get("seasoned") is not None:
            row("只做存活 ≥ 365 天的幣", r["seasoned"])
        row("延後一天執行", r["delay1"])
        row("延後兩天執行", r["delay2"])
        for k in ("2", "3", "5"):
            row("固定成本 × %s" % k, r["cost"][k])
        for k, s in (r.get("range_cost") or {}).items():
            row("滑價 = 當日振幅的 %s%%(2022 年起年化 %s)" % (k, _pct(s.get("from2022"))), s)
        L.append("")
        c = r["components"]
        L.append("| 成分 | 全期年化(t) | 2022 年起年化(t) | 逐年(當年加總) |")
        L.append("|---|---|---|---|")
        for nm, key in (("資金費", "fund"), ("價格", "price")):
            x = c[key]
            L.append("| %s | %s(%.1f) | %s(%s) | %s |" % (nm, _pct(x["ann"]), x["t"], _pct(x["ann22"]), "—" if x["t22"] is None else "%.1f" % x["t22"],
                                                        "、".join("%s %s" % (y[2:], _pct(v, 0)) for y, v in x["by_year"].items())))
        L.append("")
        L.append("- 幣的集中度:持有過 %d 檔;貢獻最大的 5 / 10 檔佔毛損益 %.0f%% / %.0f%%;前 %s 檔就佔一半;%.0f%% 的幣貢獻為正。" % (
            r["n_coins_held"], 100 * r["top5_coin_share"], 100 * r["top10_coin_share"], r["coins_for_half"], 100 * r["coins_positive_share"]))
        L.append("- 貢獻最大的幣(累計毛損益,佔本金):%s。" % "、".join("%s %s" % (s.replace("USDT", ""), _pct(v)) for s, v in r["top_coins"][:8]))
        L.append("- 虧最多的幣:%s。" % "、".join("%s %s" % (s.replace("USDT", ""), _pct(v)) for s, v in r["bottom_coins"]))
        L.append("- 拿掉貢獻最大的 5 檔之後,2025 年起的年化淨報酬:%s。" % _pct(r["ex_top5_coins_recent"]["ann"]))
        L.append("- 隔日資金費極端(|資金費| > 0.5%%)的幣-日:%d 個,佔毛損益 %.0f%%。" % (r["extreme_cells"], 100 * r["extreme_share"]))
        w = r["weights"]
        L.append("- 部位:單一幣最大權重 %.0f%%;有 %d 天最大權重超過 10%%;單邊最少 %d 檔(多)/ %d 檔(空);每日持有檔數中位 %.0f。" % (
            100 * w["max"], w["days_over_10pct"], w["min_long"], w["min_short"], w["median_names"]))
        ww = r["worst_windows"]
        L.append("- 尾部:最差 1 日 %s、最差連續 2 日 %s、最差連續 5 日 %s。" % (_pct(ww["1"]), _pct(ww["2"]), _pct(ww["5"])))
        L.append("- 最好的五天:%s。" % "、".join("%s %s" % (d, _pct(v)) for d, v in r["best_days"]))
        L.append("- 最差的五天:%s。" % "、".join("%s %s" % (d, _pct(v)) for d, v in r["worst_days"]))
        L.append("")
        L.append("訊號變舊的衰減(延後 k 天才使用訊號;−1 = 偷看一天):")
        L.append("")
        L.append("| 延後天數 | 年化淨 | 其中價格 | 其中資金費 | 扣市場後 t | Sharpe |")
        L.append("|---|---|---|---|---|---|")
        for x in r["lag_profile"]:
            L.append("| %d | %s | %s | %s | %.2f | %.2f |" % (x["lag"], _pct(x["ann"]), _pct(x["price"]), _pct(x["fund"]), x["t_stat"], x["sharpe"]))
        L.append("")
    return "\n".join(L)


def run(cache=None, out=OUT, log=print):
    cache = cache or crypto_panel.CACHE
    panel = crypto_panel.load_panel(cache)
    meta = crypto_panel.load_meta(cache)
    prep = xl.prepare(panel, top_n=xl.PREREG["top_n"])
    prep_old = xl.prepare(panel, top_n=xl.PREREG["top_n"], min_hist=365)
    rng = load_ranges(prep, cache)
    null, relabel, thr = {}, {}, None
    rdir = os.path.dirname(out)
    if os.path.exists(os.path.join(rdir, "null.json")):
        with open(os.path.join(rdir, "null.json"), encoding="utf-8") as f:
            null = json.load(f).get("t", {})
    if os.path.exists(os.path.join(rdir, "results.json")):
        with open(os.path.join(rdir, "results.json"), encoding="utf-8") as f:
            rj = json.load(f)
        relabel, thr = rj.get("relabel_stats") or {}, rj.get("threshold")
    results = {}
    for fam in ("xs_carry", "xs_mom"):
        spec = xl.FAMILIES[fam]["primary"]
        cfg = dict(family=fam, L=spec["L"], H=spec["H"], id=xl.cfg_id(fam, spec["L"], spec["H"]), primary=True)
        results[fam] = analyse(prep, cfg, null_t=null.get(cfg["id"]), relabel_stats=relabel.get(cfg["id"]), rng=rng, prep_old=prep_old)
        r = results[fam]
        log("%s: 基準 %s(t %.2f);2020~21 %s;2022 起 %s;拿掉前 5 檔幣 %s;老幣 %s;保守 z %.2f" % (
            fam, _pct(r["base"]["ann"]), r["base"]["t_stat"], _pct(r["y2020_21"]["ann"]), _pct(r["from2022"]["ann"]), _pct(r["ex_top5_coins"]["ann"]),
            _pct(r["seasoned"]["ann"]) if r.get("seasoned") else "—", r["null_rank"]["z_floor1"] if r.get("null_rank") else float("nan")))
    xl._atomic_write_text(out, render(results, meta, threshold=thr))
    return results


def selftest():
    import tempfile
    res = []

    def check(name, ok, detail=""):
        res.append(bool(ok))
        print("  %s %s%s" % ("✅" if ok else "❌", name, (" — %s" % (detail,)) if (detail != "" and not ok) else ""))
    pan = xl._syn_panel(T=900, N=40, seed=11, mom_edge=0.004)
    prep = xl.prepare(pan, top_n=40)
    prep_old = xl.prepare(pan, top_n=40, min_hist=365)
    cfg = dict(family="xs_mom", L=30, H=7, id="xs_mom_L30_H7", primary=True)
    rng_m = np.full(prep["ret"].shape, 0.10)
    r = analyse(prep, cfg, null_t=[0.1, -0.2, 0.5, 3.0], relabel_stats=dict(mean=0.2, sd=1.1), rng=rng_m, prep_old=prep_old)
    ev = xl.evaluate(prep, cfg)
    check("analyse:基準與 xs_lab.evaluate 一致", abs(r["base"]["ann"] - ev["ann_ret"]) < 1e-12 and abs(r["base"]["t_stat"] - ev["t_stat"]) < 1e-12)
    W = xl.build_weights(xl.make_signal("xs_mom", 30, prep), prep, 7)
    sl = xl.active_slice(W)
    C = contributions(W, prep)[sl]
    sim = xl.simulate(W, prep["ret"], prep["fund"])
    check("contributions:逐幣-日加總 = 每日毛損益", np.allclose(C.sum(axis=1), sim["gross"][sl]))
    check("turnover_matrix:逐幣加總 = xs_lab.simulate 的換手", np.allclose(turnover_matrix(W, prep).sum(axis=1)[:-1], sim["turn"]))
    check("集中度:拿掉最好的 10 天後報酬下降;成本倍數遞減", r["ex_top10"]["ann"] < r["base"]["ann"] and r["cost"]["3"]["ann"] < r["cost"]["2"]["ann"] < r["cost"]["1"]["ann"]
          and abs(r["cost"]["1"]["ann"] - r["base"]["ann"]) < 1e-12)
    rc0 = range_cost(W, prep, rng_m, 0.0, fee=xl.COST)
    check("range_cost:比例 0、手續費 = 固定成本時,與 xs_lab 的成本序列相同;比例越大成本越高", np.allclose(rc0, sim["cost"])
          and r["range_cost"]["1"]["ann"] < r["range_cost"]["0.5"]["ann"] and abs(range_cost(W, prep, rng_m, 0.01).sum() - (turnover_matrix(W, prep).sum(axis=1)[:-1] * (FEE + 0.001)).sum()) < 1e-9)
    check("拿掉貢獻最大的 5 檔:報酬低於基準;名單 5 檔", r["ex_top5_coins"]["ann"] < r["base"]["ann"] and len(r["top5_names"]) == 5)
    check("延後執行:有植入動能(60 天一換)時,延後一天仍為正", r["delay1"]["ann"] > 0)
    nr = r["null_rank"]
    check("null 排名與保守 z:標準差低於 1 時以 1 計(z 不高於登記的 z);換標籤 z 依 xs_lab.z_of", nr["n"] == 4
          and nr["ge"] == int(sum(x >= r["base"]["t_stat"] for x in [0.1, -0.2, 0.5, 3.0]))
          and abs(nr["z_floor1"] - (r["base"]["t_stat"] - max(nr["mean"], 0.0)) / max(nr["sd"], 1.0)) < 1e-12
          and abs(r["relabel"]["z"] - (r["base"]["t_stat"] - 0.2) / 1.1) < 1e-12)
    nr2 = analyse(prep, cfg, null_t=[0.0, 0.1, -0.1, 0.05])["null_rank"]
    check("保守 z:null 標準差很小(0.08)時不會被放大", nr2["sd"] < 0.2 and nr2["z_floor1"] < nr2["z"] and abs(nr2["z_floor1"] - (r["base"]["t_stat"] - max(nr2["mean"], 0.0))) < 1e-9)
    lp = {x["lag"]: x for x in r["lag_profile"]}
    check("訊號變舊的衰減:延後 0 天 = 基準;植入的動能(60 天一換)在延後 120 天後消失", abs(lp[0]["ann"] - r["base"]["ann"]) < 1e-12
          and lp[120]["t_stat"] < lp[0]["t_stat"] - 1.0 and set(lp) == set(LAGS), (lp[0]["t_stat"], lp[120]["t_stat"]))
    comp = r["components"]
    check("成分:資金費 + 價格 − 成本 = 淨;逐年加總 = 全期加總", abs(comp["fund"]["ann"] + comp["price"]["ann"] - float(sim["cost"][sl].mean() * ANN) - r["base"]["ann"]) < 1e-9
          and abs(sum(comp["price"]["by_year"].values()) - float(sim["price"][sl].sum())) < 1e-9)
    check("老幣(存活 ≥ 365 天):樣本較短但可評估", r["seasoned"] is not None and np.isfinite(r["seasoned"]["ann"]))
    ww = r["worst_windows"]
    check("尾部:最差 5 日 ≤ 最差 2 日 ≤ 最差 1 日 ≤ 0;worst_window 手算", ww["5"] <= ww["2"] <= ww["1"] <= 0
          and abs(worst_window(np.array([0.01, -0.02, -0.03, 0.04]), 2) + 0.05) < 1e-12)
    check("部位:最大權重與單邊檔數", 0 < r["weights"]["max"] <= 0.5 and r["weights"]["min_long"] >= 1 and r["weights"]["min_short"] >= 1)
    with tempfile.TemporaryDirectory() as td:
        os.makedirs(os.path.join(td, "kl_1d"))
        pd.DataFrame(dict(open_time=[int(prep["days"][3]) * crypto_panel.DAY_MS, int(prep["days"][4]) * crypto_panel.DAY_MS],
                          high=[110.0, 120.0], low=[100.0, 100.0])).to_csv(os.path.join(td, "kl_1d", "BTCUSDT.csv"), index=False)
        rg = load_ranges(prep, td)
        j = list(prep["symbols"]).index("BTCUSDT")
        check("load_ranges:最高 / 最低 − 1,對齊面板日序;沒有檔案的幣 → NaN", abs(rg[3, j] - 0.10) < 1e-12 and abs(rg[4, j] - 0.20) < 1e-12
              and np.isnan(rg[5, j]) and np.isnan(rg[:, (j + 1) % rg.shape[1]]).all())
    txt = render(dict(xs_mom=r), dict(sha256="abc" * 8), threshold=2.22)
    check("render:有判定對照、期間、成分、衰減、尾部", all(k in txt for k in ("保守:null 標準差", "只看 2020~2021 年", "| 資金費 |", "訊號變舊的衰減", "最差連續 5 日", "當日振幅")))
    ok = all(res)
    print("xs_posthoc: %d/%d 通過" % (sum(res), len(res)))
    return ok


def main(argv=None):
    ap = argparse.ArgumentParser(description="A 軌過閘之後的事後檢查(探索)")
    ap.add_argument("--selftest", action="store_true")
    a = ap.parse_args(argv)
    if a.selftest:
        return 0 if selftest() else 1
    run()
    print("報告:%s" % OUT)
    return 0


if __name__ == "__main__":
    sys.exit(main())
