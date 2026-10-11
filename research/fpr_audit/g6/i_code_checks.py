# -*- coding: utf-8 -*-
import json
import math

import numpy as np

from g6common import GL, HERE

rng = np.random.default_rng(2026)


def ref_walk2(sk, K, bars, A, delta, eps, maker, taker, slip, windows):
    o, c = bars["o"], bars["c"]
    nb = len(c)
    cc = taker + slip
    W = sorted(windows)
    out = []
    center = level = sk["j0"]
    u = 1.0 / ((K - 1) * A * math.exp(center * delta))
    pos = cash = adv = fee = stp = 0.0
    nf = 0
    active = True
    resume_at = -1
    widx = 0
    skip = None
    steps = list(zip(sk["sbar"], sk["sdir"], sk["slev"], sk["sgap"]))

    def flat_close(bs):
        nonlocal pos, cash, stp
        if pos != 0.0:
            px = c[bs - 1] if bs > 0 else o[0]
            cash += pos * px
            stp += cc * abs(pos) * px
            pos = 0.0

    for (b, d, lv, g) in steps:
        while widx < len(W) and W[widx][0] <= b:
            bs, be = W[widx]
            if active:
                flat_close(bs)
                out.append((max(bs - 1, 0), cash + adv, adv, fee, stp, nf, 1))
                active = False
            resume_at = max(resume_at, be)
            widx += 1
        if not active:
            if b < resume_at:
                level = lv
                continue
            active = True
            center = level
            u = 1.0 / ((K - 1) * A * math.exp(center * delta))
            pos = cash = adv = fee = stp = 0.0
            nf = 0
            skip = None
        if skip is not None and skip == (b, d) and g:
            center = level = lv
            u = 1.0 / ((K - 1) * A * math.exp(center * delta))
            continue
        skip = None
        if abs(lv - center) < K:
            px = o[b] if g else A * math.exp(lv * delta)
            if not g:
                adv += eps * px * u
            cash += d * u * px
            pos -= d * u
            fee += maker * u * px
            nf += 1
        else:
            px = o[b] if g else A * math.exp(lv * delta) * (1.0 + d * eps)
            cash += pos * px
            stp += cc * abs(pos) * px
            pos = 0.0
            out.append((b, cash + adv, adv, fee, stp, nf, 0))
            center = lv
            u = 1.0 / ((K - 1) * A * math.exp(center * delta))
            cash = adv = fee = stp = 0.0
            nf = 0
            if g:
                skip = (b, d)
        level = lv
    while active and widx < len(W) and W[widx][0] < nb:
        bs, be = W[widx]
        flat_close(bs)
        out.append((max(bs - 1, 0), cash + adv, adv, fee, stp, nf, 1))
        active = False
        widx += 1
    if active:
        if pos != 0.0:
            cash += pos * c[-1]
            pos = 0.0
        out.append((nb - 1, cash + adv, adv, fee, stp, nf, 2))
    return out


res = dict(cases=0, mismatches=0, max_abs_diff=0.0, examples=[])
for trial in range(400):
    n = int(rng.integers(30, 400))
    gap = rng.random(n) < 0.04
    t = np.cumsum(np.where(gap, 3_600_000, 60_000)).astype(np.int64)
    vol = 0.004 if trial % 2 else 0.012
    lr = rng.standard_normal(n) * vol + np.where(gap, rng.standard_normal(n) * 0.02, 0.0)
    cl = 80 * np.exp(np.cumsum(lr))
    op = np.concatenate([[80.0], cl[:-1]]) * np.exp(np.where(gap, rng.standard_normal(n) * 0.01, 0.0))
    hi = np.maximum(op, cl) * np.exp(np.abs(rng.standard_normal(n)) * vol)
    lo = np.minimum(op, cl) * np.exp(-np.abs(rng.standard_normal(n)) * vol)
    if trial % 5 == 0:
        hi = np.where(rng.random(n) < 0.3, np.maximum(op, cl), hi)
        lo = np.where(rng.random(n) < 0.3, np.minimum(op, cl), lo)
    bars, _ = GL.sanitize_bars(t, op, hi, lo, cl)
    nw = int(rng.integers(0, 5))
    pts = sorted(set(rng.integers(0, n, size=2 * nw).tolist()))
    wins = []
    for k in range(0, len(pts) - 1, 2):
        if pts[k + 1] > pts[k]:
            wins.append((pts[k], pts[k + 1]))
    if trial % 7 == 0:
        wins = [(0, int(rng.integers(1, 10)))] + [w for w in wins if w[0] > 10]
    if trial % 11 == 0:
        wins = [w for w in wins if w[1] < n - 5] + [(n - 3, n)]
    for d in (0.0025, 0.01):
        for ph in (0.0, 0.5):
            A = float(bars["o"][0]) * math.exp(-ph * d)
            for order in ("near", "fewest"):
                sk = GL.skeleton(bars, A, d, order=order)
                if not sk["sbar"]:
                    continue
                for K in (2, 4):
                    ep = GL.walk(sk, K, bars, A, d, windows=wins)
                    rf = ref_walk2(sk, K, bars, A, d, GL.EPS, GL.MAKER, GL.TAKER, GL.SLIP, wins)
                    res["cases"] += 1
                    a = np.column_stack([ep["end_bar"], ep["G"], ep["adv"], ep["fee"], ep["stop"], ep["nfill"], ep["kind"]])
                    b = np.array(rf, dtype=float).reshape(-1, 7)
                    if a.shape != b.shape or not np.allclose(a, b, rtol=1e-12, atol=1e-15):
                        res["mismatches"] += 1
                        if len(res["examples"]) < 3:
                            res["examples"].append(dict(trial=trial, d=d, ph=ph, K=K, order=order, wins=wins,
                                                        gl=a.tolist()[:6], ref=b.tolist()[:6]))
                    else:
                        res["max_abs_diff"] = max(res["max_abs_diff"], float(np.max(np.abs(a - b))) if a.size else 0.0)

A0 = 100.0
anch = {}
for ph in GL.PHASES:
    A = A0 * math.exp(-ph * 0.01)
    j0 = int(math.floor(math.log(A0 / A) / 0.01 + 0.5))
    anch[str(ph)] = dict(j0=j0, first_open_in_level_units=round(math.log(A0 / A) / 0.01, 3),
                         nearest_up_trigger_dist_bp=round(1e4 * (A * math.exp((j0 + 1) * 0.01) * (1 + GL.EPS) / A0 - 1), 2),
                         nearest_dn_trigger_dist_bp=round(1e4 * (1 - A * math.exp((j0 - 1) * 0.01) * (1 - GL.EPS) / A0), 2))
res["phase_anchor"] = anch

tt = np.array([1704067199999, 1704067200000, 1704672000000 - 1, 1704672000000], dtype=np.int64)
res["keys"] = dict(month=GL.month_key(tt).tolist(), week=GL.week_key(tt).tolist())

mu = dict(mean_G=0.0, sd_mean_G=0.0, h1=0.0, h2=0.0, recent=0.0, sd_recent=float("nan"), trim=0.0, perp_mean_G=0.0)
x = dict(mean_G=1.0, se=0.0, h1=1.0, h2=1.0, recent=1.0, trim=1.0, perp_mean_G=1.0)
c1 = GL.centered(x, mu)
c2 = GL.centered(dict(x, se=float("nan")), dict(mu, sd_mean_G=float("nan")))
c3 = GL.centered(x, {k: v for k, v in mu.items() if not k.startswith("sd_")})
res["centered_edge"] = dict(sd0=c1, sdnan=c2, missing_sd=c3,
                            decide_on_nan=GL.decide(dict(z=float("nan"), ann_net=1.0, R1=True, R2=True, R3=True, R4=True, R5=True), 2.6, 1.8))
(HERE / "i_code_checks.json").write_text(json.dumps(res, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
print(json.dumps({k: res[k] for k in ("cases", "mismatches", "max_abs_diff")}, indent=0))
print(json.dumps(res["examples"], default=str)[:3000])
print(json.dumps({k: res[k] for k in ("phase_anchor", "keys", "centered_edge")}, ensure_ascii=False, indent=0, default=str))
