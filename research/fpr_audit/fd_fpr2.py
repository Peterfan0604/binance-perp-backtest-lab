# -*- coding: utf-8 -*-
import sys, os, json, time, math
import numpy as np
sys.dont_write_bytecode = True
HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
sys.path.insert(0, REPO)

N_OIL, N_GOLD = 9742, 5499


def garch(rng, n, vol, a=0.08, b=0.90, df=5):
    w = vol * vol * (1 - a - b)
    z = rng.standard_t(df, n) / math.sqrt(df / (df - 2.0))
    h = np.empty(n); r = np.empty(n); h[0] = vol * vol
    for t in range(n):
        if t > 0:
            h[t] = w + a * r[t - 1] ** 2 + b * h[t - 1]
        r[t] = math.sqrt(h[t]) * z[t]
    return r, h


def markov(rng, n, mean_dur):
    s = np.empty(n); cur = 1.0 if rng.random() < 0.5 else -1.0; p = 1.0 / mean_dur
    u = rng.random(n)
    for t in range(n):
        if u[t] < p:
            cur = -cur
        s[t] = cur
    return s


def ar1(rng, n, half_life, sd):
    rho = 0.5 ** (1.0 / half_life); e = rng.normal(0, sd * math.sqrt(1 - rho * rho), n)
    x = np.empty(n); x[0] = rng.normal(0, sd)
    for t in range(1, n):
        x[t] = rho * x[t - 1] + e[t]
    return x


def smooth(x, k):
    c = np.cumsum(x)
    out = np.empty(len(x))
    out[:k] = c[:k] / np.arange(1, k + 1)
    out[k:] = (c[k:] - c[:-k]) / k
    return out


def world(scen, seed):
    rng = np.random.default_rng(seed)
    ro, ho = garch(rng, N_OIL, 0.022)
    mu_o = 0.03 / 252
    if scen == "F1_indep":
        slope = ar1(rng, N_OIL, 120, 0.12)
    elif scen == "F2_regimes":
        slope = 0.10 * markov(rng, N_OIL, 3 * 252) + ar1(rng, N_OIL, 60, 0.06)
        ro = ro + markov(rng, N_OIL, 3 * 252) * (0.225 / 252)
        mu_o = 0.025 / 252
    elif scen == "F2b_regimes6y":
        slope = 0.10 * markov(rng, N_OIL, 6 * 252) + ar1(rng, N_OIL, 60, 0.05)
        ro = ro + markov(rng, N_OIL, 6 * 252) * (0.225 / 252)
        mu_o = 0.025 / 252
    elif scen == "F3_pastret":
        lp = np.cumsum(ro + mu_o)
        slope = 0.5 * (lp - smooth(lp, 250)) + ar1(rng, N_OIL, 40, 0.05)
    elif scen == "F4_vol":
        mu_o = 0.06 / 252
        sm = smooth(np.log(ho), 60)
        slope = -(sm - np.median(sm)) * 0.2 + ar1(rng, N_OIL, 40, 0.04)
    elif scen == "F5_break":
        t1, t2 = int(rng.uniform(0.25, 0.75) * N_OIL), int(rng.uniform(0.25, 0.75) * N_OIL)
        sg1, sg2 = (1 if rng.random() < 0.5 else -1), (1 if rng.random() < 0.5 else -1)
        slope = 0.10 * sg1 * np.where(np.arange(N_OIL) < t1, 1.0, -1.0) + ar1(rng, N_OIL, 60, 0.07)
        ro = ro + sg2 * np.where(np.arange(N_OIL) < t2, 1.0, -1.0) * (0.15 / 252)
    elif scen == "F6_oil_like":
        t1, t2 = int(rng.uniform(0.35, 0.65) * N_OIL), int(rng.uniform(0.35, 0.65) * N_OIL)
        sg1, sg2 = (1 if rng.random() < 0.5 else -1), (1 if rng.random() < 0.5 else -1)
        slope = 0.10 * sg1 * np.where(np.arange(N_OIL) < t1, 1.0, -1.0) + 0.10 * markov(rng, N_OIL, 378) + ar1(rng, N_OIL, 60, 0.05)
        ro = ro + sg2 * np.where(np.arange(N_OIL) < t2, 1.0, -1.0) * (0.08 / 252) + markov(rng, N_OIL, 3 * 252) * (0.15 / 252)
    elif scen == "P1_edge":
        st = markov(rng, N_OIL, 378)
        slope = 0.10 * st + ar1(rng, N_OIL, 60, 0.05)
        ro = ro + np.where(st > 0, 0.0006, -0.0003)
        mu_o = 0.0
    else:
        raise ValueError(scen)
    ro = np.maximum(ro + mu_o, -0.9)
    rg, hg = garch(rng, N_GOLD, 0.0107)
    mu_g = 0.08 / 252
    dry = rng.normal(0, 0.045, N_GOLD)
    if scen in ("F2_regimes", "F2b_regimes6y", "F6_oil_like"):
        dur = (6 if scen == "F2b_regimes6y" else 3) * 252
        dry = dry + markov(rng, N_GOLD, dur) * 0.004
        rg = rg + markov(rng, N_GOLD, dur) * (0.12 / 252)
    elif scen == "F3_pastret":
        dry = 0.045 * (-0.4 * rg / 0.0107 + math.sqrt(1 - 0.16) * rng.normal(0, 1, N_GOLD))
    elif scen == "F4_vol":
        sm = smooth(np.log(hg), 60)
        dry = dry + (sm - np.median(sm)) * 0.004
    elif scen == "F5_break":
        t1, t2 = int(rng.uniform(0.25, 0.75) * N_GOLD), int(rng.uniform(0.25, 0.75) * N_GOLD)
        dry = dry + (1 if rng.random() < 0.5 else -1) * np.where(np.arange(N_GOLD) < t1, 1.0, -1.0) * 0.004
        rg = rg + (1 if rng.random() < 0.5 else -1) * np.where(np.arange(N_GOLD) < t2, 1.0, -1.0) * (0.10 / 252)
    rg = rg + mu_g
    ry = 1.0 + np.cumsum(dry)
    ry_used = np.concatenate([[np.nan], ry[:-1]])
    return ro, slope, rg, ry_used


_dates = {}


def dates(n, start):
    if (n, start) not in _dates:
        import pandas as pd
        _dates[(n, start)] = pd.bdate_range(start, periods=n).values.astype("datetime64[D]")
    return _dates[(n, start)]


def _init():
    try:
        import ctypes
        k32 = ctypes.windll.kernel32
        k32.GetCurrentProcess.restype = ctypes.c_void_p
        k32.SetPriorityClass.argtypes = [ctypes.c_void_p, ctypes.c_uint32]
        k32.SetPriorityClass(k32.GetCurrentProcess(), 0x00000040)
    except Exception:
        pass


def run_world(scen, seed, n_null):
    import fundamental_lab as fl
    t0 = time.time()
    ro, slope, rg, ry_used = world(scen, seed)
    real = {}
    do, dg = dates(N_OIL, "1985-01-02"), dates(N_GOLD, "2004-11-18")
    ro2 = np.concatenate([[np.nan], ro[1:]])
    rg2 = np.concatenate([[np.nan], rg[1:]])
    for g in fl.FAMILIES["oil_curve"]["grid"]:
        r = fl.evaluate("oil_curve", g, do, ro2, lambda gg: fl.oil_indicator(slope, gg["mode"], gg["thr"]), postpub=fl.OIL_POSTPUB)
        real[r["id"]] = r
    for g in fl.FAMILIES["gold_real_yield"]["grid"]:
        r = fl.evaluate("gold_real_yield", g, dg, rg2, lambda gg: fl.gold_indicator(ry_used, gg["mode"], gg["L"]))
        real[r["id"]] = r
    null = fl.run_null(real, n_null, 777)
    fam, thr, zmax, stats = fl.judge(real, null)
    out = dict(scen=scen, seed=seed, thr=thr, sec=round(time.time() - t0, 1), n_null=n_null)
    for f, j in fam.items():
        r = real[j["primary"]]; nt = np.asarray(null[j["primary"]])
        out[f] = dict(z=j.get("z"), c1=j.get("c1_gate"), c2=j.get("c2_timing"), c3=j.get("c3_grid"), c4=j.get("c4_postpub"), passed=j.get("pass_prereg"),
                      t_timing=r["t_timing"], null_mean=j.get("null_mean"), null_sd=j.get("null_sd"),
                      p=float((np.sum(nt >= r["t_timing"]) + 1) / (len(nt) + 1)), te_ann=r["te_ann"], te_full=r["te_fullmean_ann"], avg_pos=r["avg_pos"])
    return out


def work(args):
    scen, seed, n_null = args
    if os.path.exists(os.path.join(HERE, "STOP")):
        return None
    return run_world(scen, seed, n_null)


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
    fams = ("oil_curve", "gold_real_yield")
    a = sum(any(r[f]["c1"] for f in fams) for r in rows); lo, hi = wilson(a, n)
    b = sum(any(r[f]["passed"] for f in fams) for r in rows); lo2, hi2 = wilson(b, n)
    print("=== %s : %d worlds | family-wise main gate %d = %.1f%% [%.1f, %.1f] | pass_prereg %d = %.1f%% [%.1f, %.1f] | thr median %.2f" % (
        rows[0]["scen"], n, a, 100 * a / n, 100 * lo, 100 * hi, b, 100 * b / n, 100 * lo2, 100 * hi2, np.median([r["thr"] for r in rows])), flush=True)
    for f in fams:
        z = np.array([r[f]["z"] for r in rows]); p = np.array([r[f]["p"] for r in rows])
        print("   %-16s c1 %3d (%.1f%%) pass %3d (%.1f%%) | z mean %+.2f sd %.2f | P(p<=.05) %.1f%% P(p<=.025) %.1f%% | null mean %+.2f sd %.2f" % (
            f, sum(r[f]["c1"] for r in rows), 100 * np.mean([r[f]["c1"] for r in rows]), sum(r[f]["passed"] for r in rows),
            100 * np.mean([r[f]["passed"] for r in rows]), z.mean(), z.std(ddof=1), 100 * np.mean(p <= 0.05), 100 * np.mean(p <= 0.025),
            np.mean([r[f]["null_mean"] for r in rows]), np.mean([r[f]["null_sd"] for r in rows])), flush=True)


if __name__ == "__main__":
    import multiprocessing as mp
    _init()
    if sys.argv[1] == "sum":
        for p in sys.argv[2:]:
            summarize(p)
        sys.exit(0)
    scen, n_worlds, n_null, workers = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), min(int(sys.argv[4]), 3)
    seed0 = int(sys.argv[5]) if len(sys.argv) > 5 else 500000
    path = os.path.join(HERE, "fd2_%s.jsonl" % scen)
    done = set()
    if os.path.exists(path):
        for ln in open(path, encoding="utf-8"):
            try:
                done.add(json.loads(ln)["seed"])
            except Exception:
                pass
    todo = [(scen, seed0 + i, n_null) for i in range(n_worlds) if (seed0 + i) not in done]
    print("START %s worlds=%d (todo %d) n_null=%d workers=%d" % (scen, n_worlds, len(todo), n_null, workers), flush=True)
    t0 = time.time(); k = 0
    with mp.Pool(workers, initializer=_init) as pool, open(path, "a", encoding="utf-8") as fo:
        for res in pool.imap_unordered(work, todo, chunksize=1):
            if res is None:
                continue
            fo.write(json.dumps(res) + "\n"); fo.flush(); k += 1
            if k % 100 == 0:
                print("  %s %d/%d  %.0fs" % (scen, k, len(todo), time.time() - t0), flush=True)
    print("DONE %s %d worlds in %.0fs" % (scen, k, time.time() - t0), flush=True)
    summarize(path)
