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


def permute_events_safe(prep, rng, block=None, H=60, tries=200):
    s = prep["sear"].copy()
    d0 = prep["ev_d0"]
    for j in np.unique(prep["ev_j"]):
        I = np.where(prep["ev_j"] == j)[0]
        I = I[np.argsort(d0[I], kind="stable")]
        n = len(I)
        if n < 2:
            continue
        nxt_in = np.zeros(n, dtype=bool)
        nxt_in[:-1] = (d0[I[1:]] - d0[I[:-1]]) <= H + 1
        groups = [np.arange(n)] if not block else [np.arange(b0, min(n, b0 + int(block))) for b0 in range(0, n, int(block))]
        for G in groups:
            if len(G) < 2:
                continue
            for _ in range(int(tries)):
                p = G[rng.permutation(len(G))]
                bad = nxt_in[G] & (p == G + 1)
                if not bad.any():
                    break
            s[I[G]] = prep["sear"][I[p]]
    return s


def run_null_e1(prep, cfg, n_runs, seed, s0, block=None):
    import event_lab as el
    rng = np.random.default_rng(int(seed))
    r = np.nan_to_num(prep["ret"], nan=0.0)
    mkt = prep["mkt"][1:]
    out = []
    for _ in range(int(n_runs)):
        sp = permute_events_safe(prep, rng, block=block, H=int(cfg["H"]))
        W = el.build_weights(prep, "E1", cfg, sear=sp)
        gross = np.einsum("ij,ij->i", W[:-1], r[1:])
        hedge, _ = el.hedge_series(W, prep)
        out.append(el.stat_t(gross[s0:], hedge[s0:], mkt[s0:]))
    return out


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
    e1 = el.cfg_id("E1", el.FAMILIES["E1"]["primary"])
    alts = {}
    for name, blk in (("fix", None), ("loc", 8)):
        null_alt = dict(null); null_alt[e1] = run_null_e1(prep, el.FAMILIES["E1"]["primary"], n_null, 778, si[e1], block=blk)
        alts[name] = el.judge(real, null_alt, fams)
    er = el.event_regression(prep)
    out = dict(scen=scen, seed=seed, thr=thr, thr_iv=list(iv), thr_fix=alts["fix"][1], thr_loc=alts["loc"][1], sec=round(time.time() - t0, 1), n_null=n_null,
               n_events=int(len(prep["sear"])), n_days=int(len(prep["days"])),
               sear_med_abs=float(np.median(np.abs(prep["sear"]))), sear_pos=float((prep["sear"] > 0).mean()),
               er_t=er.get("t"), er_beta=er.get("beta_per_sigma"), er_n=er.get("n"),
               fams=fams)
    for f, j in fam.items():
        r = real[j["primary"]]; st = stats[j["primary"]]
        d = dict(active=j.get("active"), z=j.get("z"), c1=j.get("c1_gate"), c2=j.get("c2_halves"), c3=j.get("c3_grid"), c4=j.get("c4_alpha"),
                 c5=j.get("c5_cost2x"), passed=j.get("pass_prereg"), grid_pos=j.get("grid_pos"),
                 t_stat=r.get("t_stat"), t_plain=r.get("t_plain"), t_gross=r.get("t_gross"), null_mean=st["mean"], null_sd=st["sd"],
                 ann_ret=r.get("ann_ret"), ann_gross=r.get("ann_gross"), ann_cost=r.get("ann_cost"), sharpe=r.get("sharpe"),
                 beta_mkt=r.get("beta_mkt"), beta_exante=r.get("beta_exante"), net_exposure=r.get("net_exposure"),
                 gross_exposure=r.get("gross_exposure"), days_in_market=r.get("days_in_market"), turnover_ann=r.get("turnover_ann"),
                 n_days=r.get("n_days"), alpha_mkt=r.get("alpha_mkt"), alpha_ew=r.get("alpha_ew"))
        if f == "E1":
            for name, (fa, _t, _z, sa) in alts.items():
                ja = fa["E1"]
                d.update({"z_" + name: ja.get("z"), "c1_" + name: ja.get("c1_gate"), "passed_" + name: ja.get("pass_prereg"),
                          "null_mean_" + name: sa[e1]["mean"], "null_sd_" + name: sa[e1]["sd"]})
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


def summarize(path):
    rows = [json.loads(l) for l in open(path, encoding="utf-8")]
    errs = [r for r in rows if "error" in r]
    rows = [r for r in rows if "error" not in r]
    n = len(rows)
    if not n:
        print("%s: 無結果(錯誤 %d)" % (path, len(errs)))
        return
    fams = ("E1", "E2a", "E2b")
    a = sum(any(r[f].get("c1") for f in fams) for r in rows); lo, hi = wilson(a, n)
    b = sum(any(r[f].get("passed") for f in fams) for r in rows); lo2, hi2 = wilson(b, n)
    print("=== %s: %d worlds(錯誤 %d)| 任一家族過主閘 %d = %.1f%% [%.1f, %.1f] | 任一家族 pass_prereg %d = %.1f%% [%.1f, %.1f] | 門檻中位 %.2f(區間中位 %.2f~%.2f)| %.0f s/world | 事件 %.0f | |sEAR| 中位 %.2f" % (
        rows[0]["scen"], n, len(errs), a, 100 * a / n, 100 * lo, 100 * hi, b, 100 * b / n, 100 * lo2, 100 * hi2,
        np.median([r["thr"] for r in rows]), np.median([r["thr_iv"][0] for r in rows]), np.median([r["thr_iv"][1] for r in rows]),
        np.mean([r["sec"] for r in rows]), np.mean([r["n_events"] for r in rows]), np.mean([r["sear_med_abs"] for r in rows])), flush=True)
    for f in fams:
        act = [r for r in rows if r[f].get("active")]
        if not act:
            print("   %-4s 無部位(%d 世界)" % (f, n)); continue
        z = np.array([r[f]["z"] for r in act]); c1 = sum(bool(r[f]["c1"]) for r in act); ps = sum(bool(r[f]["passed"]) for r in act)
        sd = np.array([r[f]["null_sd"] for r in act])
        l1, h1 = wilson(c1, n)
        print("   %-4s 有部位 %d/%d | c1 %3d (%.1f%% [%.1f, %.1f]) pass %3d (%.1f%%) | z 平均 %+.2f sd %.2f | t 平均 %+.2f sd %.2f | null 平均 %+.2f;null sd 平均 %.2f(分位 10/50/90:%.2f/%.2f/%.2f;<1 比例 %.0f%%)| 年化淨 %+.1f%% 毛 %+.1f%% Sharpe %+.2f | 曝險 %.2f 淨 %+.2f 在場 %.0f%% 換手 %.1f | c2 %.0f%% c3 %.0f%% c4 %.0f%% c5 %.0f%%" % (
            f, len(act), n, c1, 100 * c1 / n, 100 * l1, 100 * h1, ps, 100 * ps / n, z.mean(), z.std(ddof=1),
            np.mean([r[f]["t_stat"] for r in act]), np.std([r[f]["t_stat"] for r in act], ddof=1),
            np.mean([r[f]["null_mean"] for r in act]), sd.mean(), *np.percentile(sd, [10, 50, 90]), 100 * (sd < 1).mean(),
            100 * np.mean([r[f]["ann_ret"] for r in act]), 100 * np.mean([r[f]["ann_gross"] for r in act]), np.mean([r[f]["sharpe"] for r in act]),
            np.mean([r[f]["gross_exposure"] for r in act]), np.mean([r[f]["net_exposure"] for r in act]), 100 * np.mean([r[f]["days_in_market"] for r in act]),
            np.mean([r[f]["turnover_ann"] for r in act]),
            100 * np.mean([bool(r[f]["c2"]) for r in act]), 100 * np.mean([bool(r[f]["c3"]) for r in act]),
            100 * np.mean([bool(r[f]["c4"]) for r in act]), 100 * np.mean([bool(r[f]["c5"]) for r in act])), flush=True)
        if f == "E1":
            for name, label in (("fix", "整家重排 + 排除持有窗內下一次財報(fix)"), ("loc", "相鄰 8 事件內重排 + 同排除(local)")):
                za = np.array([r[f]["z_" + name] for r in act]); c1a = sum(bool(r[f]["c1_" + name]) for r in act); pa = sum(bool(r[f]["passed_" + name]) for r in act)
                la, ha = wilson(c1a, n)
                print("        對照 null %s:c1 %3d (%.1f%% [%.1f, %.1f]) pass %3d (%.1f%%) | z 平均 %+.2f sd %.2f | null 平均 %+.2f sd 平均 %.2f | 門檻中位 %.2f" % (
                    label, c1a, 100 * c1a / n, 100 * la, 100 * ha, pa, 100 * pa / n, za.mean(), za.std(ddof=1), np.mean([r[f]["null_mean_" + name] for r in act]),
                    np.mean([r[f]["null_sd_" + name] for r in act]), np.median([r["thr_" + name] for r in rows])), flush=True)
            ert = np.array([r["er_t"] for r in rows if r.get("er_t") is not None])
            if len(ert):
                print("        事件層迴歸(登記的診斷):t 平均 %+.2f sd %.2f(|t|>2 比例 %.0f%%);beta/σ 平均 %+.4f" % (
                    ert.mean(), ert.std(ddof=1), 100 * (np.abs(ert) > 2).mean(), np.mean([r["er_beta"] for r in rows if r.get("er_beta") is not None])), flush=True)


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
    tag = scen + ("".join("_%s%g" % (k, v) for k, v in sorted(kw.items())) if kw else "")
    seed0 = 200000
    path = os.path.join(HERE, "ev_%s.jsonl" % tag)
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
