# -*- coding: utf-8 -*-
import sys, os, json, time, math
import numpy as np
sys.dont_write_bytecode = True
HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
sys.path.insert(0, REPO)


def garch_path(rng, T, vol, a=0.10, b=0.87, df=4):
    w = vol * vol * (1 - a - b)
    z = rng.standard_t(df, T) / math.sqrt(df / (df - 2.0))
    h = np.empty(T); r = np.empty(T); h[0] = vol * vol
    for t in range(T):
        if t > 0:
            h[t] = w + a * r[t - 1] ** 2 + b * h[t - 1]
        r[t] = math.sqrt(h[t]) * z[t]
    return r, h


def gen_panel(seed, T=2300, N=160, n0=30, lam=0.0, kappa_beta=0.0, kappa_vol=0.0, offset=True, p_dead=0.25, crash=True,
              zero_log_drift=False, mkt_vol=0.035, idio_med=0.045, fund_ret_coef=0.0015, deadband=0.00025, idio_df=3, mom_edge=0.0,
              dyn_beta=0.0, lam_dyn=0.0, regime_days=180):
    rng = np.random.default_rng(seed)
    days = np.arange(19000, 19000 + T, dtype="int64")
    m, h = garch_path(rng, T, mkt_vol)
    m = m + lam
    reg = np.ones(T)
    if dyn_beta:
        cur = 1.0 if rng.random() < 0.5 else -1.0
        uu = rng.random(T)
        for t in range(T):
            if uu[t] < 1.0 / regime_days:
                cur = -cur
            reg[t] = cur
        m = m - lam_dyn * reg
    volfac = np.sqrt(0.5 + 0.5 * h / (mkt_vol * mkt_vol))
    beta = np.exp(rng.normal(0.0, 0.3, N)); beta[0] = 0.8
    sig_j = idio_med * np.exp(rng.normal(0.0, 0.45, N)); sig_j[0] = 0.012
    eps = rng.standard_t(idio_df, (T, N)) / math.sqrt(idio_df / (idio_df - 2.0))
    idio = eps * sig_j[None, :] * volfac[:, None]
    start = np.zeros(N, dtype=int); start[n0:] = np.sort(rng.integers(0, int(0.8 * T), N - n0))
    end = np.full(N, T, dtype=int)
    dead = rng.random(N) < p_dead; dead[0] = False
    for j in np.where(dead)[0]:
        lo = start[j] + 150
        if lo < T - 30:
            end[j] = int(rng.integers(lo, T - 20))
    alive = np.zeros((T, N), dtype=bool)
    for j in range(N):
        alive[start[j]:end[j], j] = True
    mu_x = kappa_beta * (beta - 1.0) + kappa_vol * (np.log(sig_j) - np.log(idio_med))
    f = np.zeros((T, N)); r = np.zeros((T, N))
    eta = rng.normal(0.0, 1.0, (T, N)) * (0.00012 * sig_j / idio_med)[None, :]
    xprev = rng.normal(0.0, 0.0003, N)
    if mom_edge:
        a = rng.normal(0, 1, N)
    for t in range(T):
        base = beta * m[t] + idio[t]
        if mom_edge:
            if t % 60 == 0:
                a = rng.normal(0, 1, N)
            base = base + mom_edge * a
        mu_t = mu_x + dyn_beta * reg[t] * (beta - 1.0)
        xt = mu_t + 0.92 * (xprev - mu_t) + fund_ret_coef * np.clip(base, -0.3, 0.3) + eta[t]
        ft = 0.0003 + np.sign(xt) * np.maximum(np.abs(xt) - deadband, 0.0)
        ft = np.clip(ft, -0.02, 0.02)
        rt = base + (ft if offset else 0.0)
        r[t] = np.maximum(rt, -0.95); f[t] = ft; xprev = xt
    if zero_log_drift:
        tot_var = (beta[None, :] ** 2) * h[:, None] + (sig_j[None, :] * volfac[:, None]) ** 2
        r = r + 0.5 * tot_var
    if crash:
        for j in np.where(end < T)[0]:
            r[end[j] - 1, j] = -rng.uniform(0.4, 0.9)
    close = np.full((T, N), np.nan)
    for j in range(N):
        s, e = start[j], end[j]
        rr = r[s:e, j].copy(); rr[0] = 0.0
        close[s:e, j] = 10.0 * np.cumprod(1.0 + rr)
    fund = np.where(alive, f, np.nan)
    lv = rng.normal(0.0, 1.5, N); lv[0] = 6.0
    zv = np.zeros((T, N)); zz = rng.normal(0, 1, N)
    sh = rng.normal(0, 0.06, (T, N))
    for t in range(T):
        zz = 0.995 * zz + sh[t]
        zv[t] = zz
    qvol = np.where(alive, 1e7 * np.exp(lv[None, :] + zv * 1.5 + 0.2 * rng.normal(0, 1, (T, N))), np.nan)
    syms = np.array(["BTCUSDT"] + ["C%03dUSDT" % i for i in range(1, N)], dtype=object)
    return dict(days=days, symbols=syms, close=close, qvol=qvol, alive=alive, fund=fund)


SCEN = {
    "S1_base":      dict(lam=0.0, kappa_beta=0.0, kappa_vol=0.0, offset=True),
    "S2_beta_neg":  dict(lam=-0.0012, kappa_beta=0.0006, kappa_vol=0.0, offset=True),
    "S3_vol_tilt":  dict(lam=0.0, kappa_beta=0.0, kappa_vol=-0.0004, offset=True, zero_log_drift=True),
    "S3b_vol_pos":  dict(lam=0.0, kappa_beta=0.0, kappa_vol=+0.0004, offset=True, zero_log_drift=True),
    "S4_logdrift":  dict(lam=0.0, kappa_beta=0.0, kappa_vol=0.0, offset=True, zero_log_drift=True),
    "S5_dyn_beta":  dict(lam=0.0, kappa_beta=0.0, kappa_vol=0.0, offset=True, dyn_beta=0.0008, lam_dyn=0.0015),
    "P1_carry_true": dict(lam=0.0, kappa_beta=0.0, kappa_vol=0.0, offset=False),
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


def run_world(scen, seed, n_null, n_groups=None):
    import xs_lab as xl
    t0 = time.time()
    panel = gen_panel(seed, **SCEN[scen])
    prep = xl.prepare(panel, top_n=50)
    cfgs = xl.all_configs()
    prim = [c for c in cfgs if c["primary"]]
    real = {c["id"]: xl.evaluate(prep, c) for c in cfgs}
    si = {c["id"]: (real[c["id"]]["start_index"] if real[c["id"]].get("active") else 0) for c in prim}
    null = xl.run_null(prep, prim, n_null, 777, si)
    fam, thr, zmax, stats = xl.judge(real, null)
    out = dict(scen=scen, seed=seed, thr=thr, sec=round(time.time() - t0, 1), n_null=n_null, n_groups="rotate")
    for f, j in fam.items():
        r = real[j["primary"]]; st = stats[j["primary"]]
        out[f] = dict(z=j.get("z"), c1=j.get("c1_gate"), c2=j.get("c2_halves"), c3=j.get("c3_grid"), c4=j.get("c4_alpha"), c5=j.get("c5_cost2x"),
                      passed=j.get("pass_prereg"), t_stat=r.get("t_stat"), t_net=r.get("t_net"), null_mean=st["mean"], null_sd=st["sd"],
                      beta_mkt=r.get("beta_mkt"), ann_ret=r.get("ann_ret"), long_vr=r.get("long_volrank"), short_vr=r.get("short_volrank"),
                      t_resid_const=xl.resid_t(r["_net"], prep["mkt"][1:][r["start_index"]:]), ann_mktexp=r.get("ann_market_exposure"),
                      long_beta=r.get("long_beta"), short_beta=r.get("short_beta"))
    return out


def work(args):
    scen, seed, n_null, ng = args
    if os.path.exists(os.path.join(HERE, "STOP")):
        return None
    return run_world(scen, seed, n_null, ng)


def wilson(k, n, z=1.96):
    if n == 0:
        return (0, 0)
    p = k / n; d = 1 + z * z / n; c = p + z * z / (2 * n); h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return ((c - h) / d, (c + h) / d)


def summarize(path):
    rows = [json.loads(l) for l in open(path, encoding="utf-8")]
    n = len(rows)
    if not n:
        return
    fams = ("xs_carry", "xs_mom", "xs_rev")
    a = sum(any(r[f]["c1"] for f in fams) for r in rows); lo, hi = wilson(a, n)
    b = sum(any(r[f]["passed"] for f in fams) for r in rows); lo2, hi2 = wilson(b, n)
    print("=== %s (groups %s): %d worlds | family-wise main gate %d = %.1f%% [%.1f, %.1f] | pass_prereg %d = %.1f%% [%.1f, %.1f] | thr median %.2f | %.0f s/world" % (
        rows[0]["scen"], rows[0].get("n_groups"), n, a, 100 * a / n, 100 * lo, 100 * hi, b, 100 * b / n, 100 * lo2, 100 * hi2,
        np.median([r["thr"] for r in rows]), np.mean([r["sec"] for r in rows])), flush=True)
    for f in fams:
        z = np.array([r[f]["z"] for r in rows])
        print("   %-9s c1 %3d (%.1f%%) pass %3d (%.1f%%) | z mean %+.2f sd %.2f | t_stat mean %+.2f | null mean %+.2f sd %.2f | vol pct long %.2f short %.2f | beta long %.2f short %.2f" % (
            f, sum(r[f]["c1"] for r in rows), 100 * np.mean([r[f]["c1"] for r in rows]), sum(r[f]["passed"] for r in rows),
            100 * np.mean([r[f]["passed"] for r in rows]), z.mean(), z.std(ddof=1), np.mean([r[f]["t_stat"] for r in rows]),
            np.mean([r[f]["null_mean"] for r in rows]), np.mean([r[f]["null_sd"] for r in rows]),
            np.mean([r[f]["long_vr"] for r in rows]), np.mean([r[f]["short_vr"] for r in rows]),
            np.mean([r[f]["long_beta"] for r in rows]), np.mean([r[f]["short_beta"] for r in rows])), flush=True)
        if "t_resid_const" in rows[0][f]:
            print("             (固定 beta 迴歸的 t 平均 %+.2f;動態市場曝險貢獻年化 %+.1f%%)" % (
                np.mean([r[f]["t_resid_const"] for r in rows]), 100 * np.mean([r[f]["ann_mktexp"] for r in rows])), flush=True)


if __name__ == "__main__":
    import multiprocessing as mp
    _init()
    if sys.argv[1] == "sum":
        for p in sys.argv[2:]:
            summarize(p)
        sys.exit(0)
    scen, n_worlds, n_null, workers = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), min(int(sys.argv[4]), 3)
    ng = int(sys.argv[5]) if len(sys.argv) > 5 else None
    seed0 = 100000
    path = os.path.join(HERE, "xs3_%s.jsonl" % scen)
    done = set()
    if os.path.exists(path):
        for ln in open(path, encoding="utf-8"):
            try:
                done.add(json.loads(ln)["seed"])
            except Exception:
                pass
    todo = [(scen, seed0 + i, n_null, ng) for i in range(n_worlds) if (seed0 + i) not in done]
    print("START %s worlds=%d (todo %d) n_null=%d workers=%d groups=%s" % (scen, n_worlds, len(todo), n_null, workers, ng), flush=True)
    t0 = time.time(); k = 0
    with mp.Pool(workers, initializer=_init) as pool, open(path, "a", encoding="utf-8") as fo:
        for res in pool.imap_unordered(work, todo, chunksize=1):
            if res is None:
                continue
            fo.write(json.dumps(res) + "\n"); fo.flush(); k += 1
            if k % 20 == 0:
                print("  %s %d/%d  %.0fs" % (scen, k, len(todo), time.time() - t0), flush=True)
    print("DONE %s %d worlds in %.0fs" % (scen, k, time.time() - t0), flush=True)
    summarize(path)
