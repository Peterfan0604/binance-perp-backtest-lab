# -*- coding: utf-8 -*-
import sys, os, json, time, math
import numpy as np
sys.dont_write_bytecode = True
try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass
HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
sys.path.insert(0, REPO)
ANN = 252


def _bdays(T, start="2010-01-04"):
    d = np.datetime64(start, "D") + np.arange(int(T * 1.5))
    wd = (d.astype("datetime64[D]").astype(int) + 3) % 7
    return d[wd < 5][:T]


def _markov(rng, T, mean_dur, init=None):
    s = np.empty(T, dtype=int)
    cur = int(rng.random() < 0.5) if init is None else int(init)
    u = rng.random(T)
    for t in range(T):
        if u[t] < 1.0 / mean_dur:
            cur = 1 - cur
        s[t] = cur
    return s


def world(seed, T=2400, N=60,
          mkt_mu=0.0003, mkt_vol=0.011, heavy=False,
          regime=False, regime_dur=250, regime_vol=(0.008, 0.020), regime_beta=0.35,
          beta_sd=0.0, drift_sd=0.0,
          drift_regime=0.0, drift_regime_dur=500, jump_regime=0.0,
          season=False, season_mkt=0.0, season_common=0.0, season_sector=0.0,
          ev_jump_sd=3.0, ev_jump_skew=0.0, gap_jitter=5, post_vol=1.0, post_vol_days=5, pead_edge=0.0,
          ret_ac=0.0, ret_ac_lags=5,
          tone_react=0.5, tone_edge=0.0, tone_phi=0.85, cov_k=0.0,
          fn_density=0.30, fn_binary=False, gd_density=0.90):
    rng = np.random.default_rng(seed)
    days = _bdays(T)
    T = len(days)
    if regime:
        st = _markov(rng, T, regime_dur)
        vol_m = np.where(st == 1, regime_vol[1], regime_vol[0])
    else:
        st = np.zeros(T, dtype=int)
        vol_m = np.full(T, mkt_vol)
    zm = rng.standard_t(4, T) / math.sqrt(2.0) if heavy else rng.normal(0, 1, T)
    mkt = mkt_mu + vol_m * zm
    beta = 1.0 + rng.normal(0, beta_sd, N) if beta_sd > 0 else np.ones(N)
    beta_t = beta[None, :] * (1.0 + regime_beta * st[:, None]) if regime else np.broadcast_to(beta[None, :], (T, N)).copy()
    sig = 0.018 + 0.012 * rng.random(N)
    mu = np.broadcast_to((rng.normal(0, drift_sd, N) / ANN)[None, :], (T, N)).copy() if drift_sd > 0 else np.zeros((T, N))
    dstate = np.zeros((T, N), dtype=int)
    if drift_regime > 0:
        for j in range(N):
            dstate[:, j] = _markov(rng, T, drift_regime_dur)
        mu = mu + (drift_regime / ANN) * (2 * dstate - 1)
    if heavy:
        noise = rng.standard_t(4, (T, N)) / math.sqrt(2.0)
    else:
        noise = rng.normal(0, 1, (T, N))
    e = noise.copy()
    if ret_ac != 0.0:
        L = int(ret_ac_lags)
        for t in range(1, T):
            a = max(0, t - L)
            e[t] = noise[t] + ret_ac * noise[a:t].mean(axis=0)
    eps = e * sig[None, :]
    ev_j, ev_d0, ev_s = [], [], []
    pead = np.zeros((T, N))
    sector = np.zeros(T)
    volmul = np.ones((T, N))
    if season:
        q_starts = np.arange(70, T, 63)
        common = rng.normal(0, season_common, len(q_starts)) if season_common > 0 else np.zeros(len(q_starts))
        for qi, q0 in enumerate(q_starts):
            if season_mkt != 0.0:
                mkt[q0 + 10: q0 + 30] += season_mkt
            if season_sector != 0.0:
                sector[q0 + 10: q0 + 70] += season_sector * common[qi] / 60.0
            for j in range(N):
                d = int(q0 + rng.integers(0, 10))
                if d >= T:
                    continue
                s = rng.normal(0, ev_jump_sd) + common[qi]
                ev_j.append(j); ev_d0.append(d); ev_s.append(s)
    else:
        for j in range(N):
            d = int(rng.integers(0, 63))
            while d < T:
                if d >= 70:
                    s = rng.normal(0, ev_jump_sd)
                    ev_j.append(j); ev_d0.append(d); ev_s.append(s)
                d += int(63 + rng.integers(-gap_jitter, gap_jitter + 1)) if gap_jitter > 0 else 63
    ev_j = np.array(ev_j, dtype=np.int64); ev_d0 = np.array(ev_d0, dtype=np.int64); ev_s = np.array(ev_s, dtype=float)
    if ev_jump_skew > 0:
        ev_s = np.where(ev_s > 0, ev_s * (1 + ev_jump_skew), ev_s)
    if jump_regime > 0:
        ev_s = ev_s + jump_regime * (2 * dstate[ev_d0, ev_j] - 1)
    for i in range(len(ev_j)):
        j, d, s = ev_j[i], ev_d0[i], ev_s[i]
        eps[d, j] += s * sig[j]
        if post_vol != 1.0:
            volmul[d + 1: d + 1 + int(post_vol_days), j] = post_vol
        if pead_edge:
            a, b = d + 2, min(d + 62, T)
            pead[a:b, j] += pead_edge * s / 60.0
    eps = eps * volmul
    lat = np.zeros((T, N))
    el_ = rng.normal(0, 1, (T, N))
    lat[0] = el_[0]
    c = math.sqrt(1 - tone_phi * tone_phi)
    for t in range(1, T):
        lat[t] = tone_phi * lat[t - 1] + c * el_[t]
    r = beta_t * mkt[:, None] + mu + eps + pead + sector[:, None]
    if tone_edge:
        r = r + tone_edge * 0.01 * np.vstack([np.zeros((1, N)), lat[:-1]])
    r = np.clip(r, -0.6, 1.0)
    close = 50.0 * np.exp(np.cumsum(np.log1p(r), axis=0))
    mkt_close = 100.0 * np.exp(np.cumsum(np.log1p(mkt)))
    raw = tone_react * (r / sig[None, :]) + lat + rng.normal(0, 1, (T, N))
    if cov_k > 0:
        a1 = np.abs(r) / sig[None, :]
        a2 = np.vstack([np.zeros((1, N)), a1[:-1]])
        boost = 1.0 + cov_k * (a1 + a2) / 2.0
        p_fn = np.clip(fn_density * boost / boost.mean(), 0, 1)
        p_gd = np.clip(gd_density * boost / boost.mean(), 0, 1)
    else:
        p_fn, p_gd = fn_density, gd_density
    mfn = rng.random((T, N)) < p_fn
    mgd = rng.random((T, N)) < p_gd
    tone_fn = np.full((T, N), np.nan)
    tone_gd = np.full((T, N), np.nan)
    if fn_binary:
        tb = np.sign(raw)
        tb[rng.random((T, N)) < 0.10] = 0.0
        tone_fn[mfn] = tb[mfn]
    else:
        tone_fn[mfn] = raw[mfn]
    tone_gd[mgd] = 0.8 * raw[mgd]
    high = close * (1 + np.abs(rng.normal(0, 0.01, (T, N))))
    low = close * (1 - np.abs(rng.normal(0, 0.01, (T, N))))
    panel = dict(days=days, symbols=np.array(["S%02d" % j for j in range(N)], dtype=object), close=close, high=high, low=low,
                 volume=np.ones((T, N)), mkt_close=mkt_close, first_bar=np.zeros(N, dtype=np.int64),
                 ev_j=ev_j, ev_d0=ev_d0, ev_timing=np.array(["post"] * len(ev_j), dtype=object),
                 ev_acc=np.array([""] * len(ev_j), dtype=object), tone_fn=tone_fn, n_fn=mfn.astype(float), tone_gd=tone_gd,
                 trade=np.ones(N, dtype=bool), cik=np.arange(N), first_bar_any=np.array([str(days[0])] * N, dtype=object))
    return panel


SCEN = {
    "V1_iid":        dict(),
    "V2_hetero":     dict(beta_sd=0.3, drift_sd=0.25, post_vol=2.0, heavy=True, ev_jump_skew=0.3),
    "V2b_regime_drift": dict(beta_sd=0.3, drift_regime=0.30, drift_regime_dur=500, jump_regime=0.6, post_vol=2.0),
    "V3_season":     dict(season=True, season_mkt=0.001, beta_sd=0.3),
    "V3b_sector_mom": dict(season=True, season_common=1.0, season_sector=0.03, beta_sd=0.3),
    "V4_reversal":   dict(ret_ac=-0.25, tone_react=1.0),
    "V4b_momentum":  dict(ret_ac=+0.25, tone_react=1.0),
    "V5_coverage":   dict(cov_k=1.5, tone_react=1.0, fn_density=0.15),
    "V6_regime":     dict(regime=True, beta_sd=0.3, heavy=True),
    "V7_sparse":     dict(fn_density=0.15, fn_binary=True, tone_react=1.0),
    "P1_pead_0.3":   dict(pead_edge=0.003, beta_sd=0.3, heavy=True),
    "P1_pead_1":     dict(pead_edge=0.01, beta_sd=0.3, heavy=True),
    "P1_pead_3":     dict(pead_edge=0.03, beta_sd=0.3, heavy=True),
    "P2_tone":       dict(tone_edge=0.0, beta_sd=0.3),
}


def _init():
    try:
        import ctypes
        k32 = ctypes.windll.kernel32
        k32.GetCurrentProcess.restype = ctypes.c_void_p
        k32.SetPriorityClass.argtypes = [ctypes.c_void_p, ctypes.c_uint32]
        k32.SetPriorityClass(k32.GetCurrentProcess(), 0x00000040)
    except Exception:
        pass


def run_world(scen, seed, n_null, kw=None):
    import event_lab as el
    t0 = time.time()
    params = dict(SCEN[scen]); params.update(kw or {})
    panel = world(seed, **params)
    prep = el.prepare(panel, seasoned=True)
    fams = list(el.FAMILIES)
    cfgs = el.all_configs(fams)
    prims = el.primary_configs(fams)
    real = {c["id"]: el.evaluate(prep, c["family"], c) for c in cfgs}
    si = {c["id"]: (el.active_slice(el.build_weights(prep, c["family"], c)) or slice(0, None)).start for c in prims}
    null = el.run_null(prep, prims, n_null, 777, si)
    fam, thr, zmax, stats = el.judge(real, null, fams)
    iv = el.threshold_interval(zmax)
    er = el.event_regression_variants(prep)
    out = dict(scen=scen, seed=seed, method=el.METHOD_VERSION, thr=thr, thr_iv=list(iv), sec=round(time.time() - t0, 1), n_null=n_null,
               n_events=int(len(prep["sear"])), n_days=int(len(prep["days"])),
               sear_med_abs=float(np.median(np.abs(prep["sear"]))), sear_pos=float((prep["sear"] > 0).mean()),
               er={k: dict(t=v.get("t"), beta=v.get("beta_per_sigma"), n=v.get("n"), n_clusters=v.get("n_clusters")) for k, v in er.items()},
               fams=fams, gated=[f for f in fams if el.FAMILIES[f]["gated"]])
    for f, j in fam.items():
        r = real[j["primary"]]
        st = stats.get(j["primary"], {})
        d = dict(active=j.get("active"), gated=j.get("gated"), z=j.get("z"), c1=j.get("c1_gate"), c2=j.get("c2_halves"), c3=j.get("c3_grid"),
                 c4=j.get("c4_alpha"), c5=j.get("c5_cost2x"), passed=j.get("pass_prereg"), grid_pos=j.get("grid_pos"),
                 z_local=j.get("z_local"), c1_local=j.get("c1_local"), null_mean_local=j.get("null_mean_local"), null_sd_local=j.get("null_sd_local"),
                 z_control=j.get("z_control"), c6=j.get("c6_vs_price"),
                 t_stat=r.get("t_stat"), t_plain=r.get("t_plain"), t_gross=r.get("t_gross"), t_spy_only=r.get("t_stat_spy_only"),
                 null_mean=st.get("mean"), null_sd=st.get("sd"),
                 ann_ret=r.get("ann_ret"), ann_gross=r.get("ann_gross"), ann_cost=r.get("ann_cost"), ann_vol=r.get("ann_vol"), sharpe=r.get("sharpe"),
                 beta_mkt=r.get("beta_mkt"), beta_ew=r.get("beta_ew"), beta_exante=r.get("beta_exante"), net_exposure=r.get("net_exposure"),
                 gross_exposure=r.get("gross_exposure"), days_in_market=r.get("days_in_market"), turnover_ann=r.get("turnover_ann"),
                 n_days=r.get("n_days"), alpha_mkt=r.get("alpha_mkt"), alpha_ew=r.get("alpha_ew"))
        out[f] = d
    return out


def work(args):
    scen, seed, n_null, kw = args
    if os.path.exists(os.path.join(HERE, "STOP")):
        return None
    try:
        return run_world(scen, seed, n_null, kw)
    except Exception as e:
        return dict(scen=scen, seed=seed, error="%s: %s" % (type(e).__name__, str(e)[:200]))


def wilson(k, n, z=1.96):
    if n == 0:
        return (0, 0)
    p = k / n; d = 1 + z * z / n; c = p + z * z / (2 * n); h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return ((c - h) / d, (c + h) / d)


def _pct(k, n, ci=True):
    if n == 0:
        return "—"
    lo, hi = wilson(k, n)
    return ("%.1f%% [%.1f, %.1f]" % (100 * k / n, 100 * lo, 100 * hi)) if ci else "%.1f%%" % (100 * k / n)


def _sd(a):
    a = np.asarray(a, dtype=float)
    return float(a.std(ddof=1)) if len(a) > 1 else 0.0


def summarize(path):
    rows = [json.loads(l) for l in open(path, encoding="utf-8")]
    errs = [r for r in rows if "error" in r]
    rows = [r for r in rows if "error" not in r]
    n = len(rows)
    if not n:
        print("%s: 無結果(錯誤 %d)" % (path, len(errs)))
        return
    gated = rows[0].get("gated") or ["E1", "E2a", "E2b"]
    fams = [f for f in ("E1", "E2a", "E2b", "E2p") if f in rows[0]]
    a = sum(any(r[f].get("c1") for f in gated) for r in rows)
    b = sum(any(r[f].get("passed") for f in gated) for r in rows)
    print("=== %s(%s): %d worlds(錯誤 %d)| 任一有閘家族過主閘 %s | 任一家族 pass_prereg %s | 門檻中位 %.2f(區間中位 %.2f~%.2f)| %.0f s/world | 事件 %.0f | |sEAR| 中位 %.2f" % (
        rows[0]["scen"], rows[0].get("method", "?"), n, len(errs), _pct(a, n), _pct(b, n),
        np.median([r["thr"] for r in rows]), np.median([r["thr_iv"][0] for r in rows]), np.median([r["thr_iv"][1] for r in rows]),
        np.mean([r["sec"] for r in rows]), np.mean([r["n_events"] for r in rows]), np.mean([r["sear_med_abs"] for r in rows])), flush=True)
    for f in fams:
        act = [r for r in rows if r[f].get("active")]
        if not act:
            print("   %-4s 無部位(%d 世界)" % (f, n)); continue
        z = np.array([r[f]["z"] for r in act]); c1 = sum(bool(r[f]["c1"]) for r in act); ps = sum(bool(r[f]["passed"]) for r in act)
        sd = np.array([r[f]["null_sd"] for r in act])
        print("   %-4s 有部位 %d/%d | c1 %3d (%s) pass %3d (%.1f%%) | z 平均 %+.2f sd %.2f | t 平均 %+.2f sd %.2f(毛 %+.2f;只對 SPY %+.2f)| null 平均 %+.2f;null sd 平均 %.2f(分位 10/50/90:%.2f/%.2f/%.2f;<1 比例 %.0f%%)| 年化淨 %+.1f%% 毛 %+.1f%% Sharpe %+.2f | 曝險 %.2f 淨 %+.2f 在場 %.0f%% 換手 %.1f | c2 %.0f%% c3 %.0f%% c4 %.0f%% c5 %.0f%%" % (
            f, len(act), n, c1, _pct(c1, n), ps, 100 * ps / n, z.mean(), _sd(z),
            np.mean([r[f]["t_stat"] for r in act]), _sd([r[f]["t_stat"] for r in act]),
            np.mean([r[f]["t_gross"] for r in act]), np.mean([(r[f]["t_spy_only"] or 0.0) for r in act]),
            np.mean([r[f]["null_mean"] for r in act]), sd.mean(), *np.percentile(sd, [10, 50, 90]), 100 * (sd < 1).mean(),
            100 * np.mean([r[f]["ann_ret"] for r in act]), 100 * np.mean([r[f]["ann_gross"] for r in act]), np.mean([r[f]["sharpe"] for r in act]),
            np.mean([r[f]["gross_exposure"] for r in act]), np.mean([r[f]["net_exposure"] for r in act]), 100 * np.mean([r[f]["days_in_market"] for r in act]),
            np.mean([r[f]["turnover_ann"] for r in act]),
            100 * np.mean([bool(r[f]["c2"]) for r in act]), 100 * np.mean([bool(r[f]["c3"]) for r in act]),
            100 * np.mean([bool(r[f]["c4"]) for r in act]), 100 * np.mean([bool(r[f]["c5"]) for r in act])), flush=True)
        if f == "E1":
            zl = [r[f]["z_local"] for r in act if r[f].get("z_local") is not None]
            c1l = sum(bool(r[f].get("c1_local")) for r in act); both = sum(bool(r[f]["c1"]) and bool(r[f].get("c1_local")) for r in act)
            if zl:
                print("        區塊內重排 null:c1_local %3d (%s) | 整家 + 區塊 都過 %3d (%.1f%%) | z_local 平均 %+.2f sd %.2f | null_local 平均 %+.2f sd 平均 %.2f" % (
                    c1l, _pct(c1l, n), both, 100 * both / n, np.mean(zl), _sd(zl),
                    np.mean([r[f]["null_mean_local"] for r in act if r[f].get("null_mean_local") is not None]),
                    np.mean([r[f]["null_sd_local"] for r in act if r[f].get("null_sd_local") is not None])), flush=True)
            for k in ("firm,d0", "firm,quarter", "firm\u00d7year,quarter"):
                ert = [r["er"][k]["t"] for r in rows if r.get("er", {}).get(k, {}).get("t") is not None]
                if ert:
                    ert = np.array(ert)
                    print("        事件層迴歸 %-18s:t 平均 %+.2f sd %.2f(|t|>2 比例 %.0f%%);beta/σ 平均 %+.4f;叢數 %.0f" % (
                        k, ert.mean(), _sd(ert), 100 * (np.abs(ert) > 2).mean(),
                        np.mean([r["er"][k]["beta"] for r in rows if r.get("er", {}).get(k, {}).get("beta") is not None]),
                        np.mean([r["er"][k]["n_clusters"] for r in rows if r.get("er", {}).get(k, {}).get("n_clusters") is not None])), flush=True)
        if f in ("E2a", "E2b"):
            zc = [r[f]["z_control"] for r in act if r[f].get("z_control") is not None]
            c6 = sum(bool(r[f].get("c6")) for r in act); c1c6 = sum(bool(r[f]["c1"]) and bool(r[f].get("c6")) for r in act)
            if zc:
                print("        價格對照:c6(z > 對照 z)%3d (%.1f%%) | c1 且 c6 %3d (%.1f%%) | 對照 z 平均 %+.2f sd %.2f | z − 對照 z 平均 %+.2f" % (
                    c6, 100 * c6 / n, c1c6, 100 * c1c6 / n, np.mean(zc), _sd(zc),
                    np.mean([r[f]["z"] - r[f]["z_control"] for r in act if r[f].get("z_control") is not None])), flush=True)


def _parse_kw(args):
    kw = {}
    for a in args:
        if "=" in a:
            k, v = a.split("=", 1)
            try:
                kw[k] = float(v) if "." in v or "e" in v.lower() else int(v)
            except ValueError:
                kw[k] = v
    return kw


if __name__ == "__main__":
    import multiprocessing as mp
    _init()
    if sys.argv[1] == "sum":
        for p in sys.argv[2:]:
            summarize(p)
        sys.exit(0)
    scen, n_worlds, n_null, workers = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), min(int(sys.argv[4]), 3)
    kw = _parse_kw(sys.argv[5:])
    tag = scen + ("".join("_%s%g" % (k, v) for k, v in sorted(kw.items())) if kw else "") + os.environ.get("EV_TAG", "")
    seed0 = 200000
    path = os.path.join(HERE, "ev2_%s.jsonl" % tag)
    done = set()
    if os.path.exists(path):
        for ln in open(path, encoding="utf-8"):
            try:
                d = json.loads(ln)
                if "error" not in d:
                    done.add(d["seed"])
            except Exception:
                pass
    todo = [(scen, seed0 + i, n_null, kw) for i in range(n_worlds) if (seed0 + i) not in done]
    print("START %s worlds=%d (todo %d) n_null=%d workers=%d kw=%s %s" % (tag, n_worlds, len(todo), n_null, workers, kw, time.strftime("%Y-%m-%d %H:%M:%S")), flush=True)
    t0 = time.time(); k = 0
    with mp.Pool(workers, initializer=_init) as pool, open(path, "a", encoding="utf-8") as fo:
        for res in pool.imap_unordered(work, todo, chunksize=1):
            if res is None:
                continue
            fo.write(json.dumps(res) + "\n"); fo.flush(); k += 1
            if k % 10 == 0:
                print("  %s %d/%d  %.0fs" % (tag, k, len(todo), time.time() - t0), flush=True)
    print("DONE %s %d worlds in %.0fs" % (tag, k, time.time() - t0), flush=True)
    summarize(path)
