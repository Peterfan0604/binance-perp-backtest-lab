# -*- coding: utf-8 -*-
from __future__ import annotations

import math

import numpy as np
from scipy.signal import lfilter

from g6common import GL


def bar_net(bars):
    o, c = bars["o"], bars["c"]
    g = np.zeros(len(o))
    g[1:] = np.log(o[1:] / c[:-1])
    return g + np.log(c / o)


def ss_signs(v, model, rng, phi=0.0, hl=1.0, beta=0.0):
    n = len(v)
    m = np.abs(v)
    u = rng.random(n)
    if model == "null":
        d = np.where(u < 0.5, 1.0, -1.0)
    elif model == "ou":
        kap = math.log(2.0) / hl
        z = rng.standard_normal(n) * math.sqrt(max(0.0, 1.0 - phi))
        ml, ul, zl = m.tolist(), u.tolist(), z.tolist()
        dl = [0.0] * n
        x = 0.0
        for i in range(n):
            mi = ml[i]
            if mi > 0.0:
                p = 0.5 - kap * x / (2.0 * mi)
                p = 1.0 if p > 1.0 else (0.0 if p < 0.0 else p)
            else:
                p = 0.5
            di = 1.0 if ul[i] < p else -1.0
            dl[i] = di
            x += (di - zl[i]) * mi
        d = np.asarray(dl)
    elif model == "ouv":
        kap = math.log(2.0) / hl
        m2bar = float(np.mean(m * m))
        z = rng.standard_normal(n) * math.sqrt(max(0.0, 1.0 - phi))
        ml, ul, zl = m.tolist(), u.tolist(), z.tolist()
        dl = [0.0] * n
        x = 0.0
        c0 = kap / (2.0 * m2bar)
        for i in range(n):
            mi = ml[i]
            p = 0.5 - c0 * mi * x
            p = 1.0 if p > 1.0 else (0.0 if p < 0.0 else p)
            di = 1.0 if ul[i] < p else -1.0
            dl[i] = di
            x += (di - zl[i]) * mi
        d = np.asarray(dl)
    elif model == "mom":
        a = 1.0 - 2.0 ** (-1.0 / hl)
        ml, ul = m.tolist(), u.tolist()
        dl = [0.0] * n
        y = e = 0.0
        for i in range(n):
            sg = y - e
            p = 0.5 + (beta if sg > 0 else (-beta if sg < 0 else 0.0))
            di = 1.0 if ul[i] < p else -1.0
            dl[i] = di
            y += di * ml[i]
            e += a * (y - e)
        d = np.asarray(dl)
    else:
        raise ValueError(model)
    sv = np.sign(v)
    return np.where(sv != 0, d * sv, d)


def envelope(bars, win=31):
    r = np.log(bars["h"] / bars["l"])
    k = np.ones(win) / win
    pad = win // 2
    rp = np.concatenate([np.full(pad, r[:pad].mean()), r, np.full(pad, r[-pad:].mean())])
    env = np.convolve(rp, k, mode="valid")
    return np.maximum(env, 1e-6)


def session_gap_mag(bars, gap_ms=GL.GAP_MS):
    t, o, c = bars["t"], bars["o"], bars["c"]
    g = np.zeros(len(o))
    g[1:] = np.abs(np.log(o[1:] / c[:-1]))
    sess = np.zeros(len(o), dtype=bool)
    sess[1:] = np.diff(t) > gap_ms
    return np.where(sess, g, 0.0), sess


def gen_w(t, env, gapmag, rng, M=20, df=4.0, rho=0.0, scale=0.62, p0=85.0, tick_rel=1.25e-4, ou_phi=0.0, ou_hl=1.0,
          chunk=200_000, price_mart=True, return_sub=False):
    n = len(t)
    o = np.empty(n); h = np.empty(n); l = np.empty(n); c = np.empty(n)
    lp = math.log(p0)
    zi = np.zeros(1)
    tsd = math.sqrt((df - 2.0) / df)
    kap = math.log(2.0) / ou_hl if ou_phi > 0 else 0.0
    xo = 0.0
    sub_store = [] if return_sub else None
    for s0 in range(0, n, chunk):
        e0 = min(n, s0 + chunk)
        nb = e0 - s0
        sig_b = scale * env[s0:e0]
        sig_rw = sig_b * math.sqrt(1.0 - ou_phi)
        eps = rng.standard_t(df, size=nb * M) * tsd
        if rho != 0:
            eps, zi = lfilter([math.sqrt(1 - rho * rho)], [1.0, -rho], eps, zi=zi * 1.0)
        inc = eps.reshape(nb, M) * (sig_rw / math.sqrt(M))[:, None]
        jump = gapmag[s0:e0] * np.where(rng.random(nb) < 0.5, 1.0, -1.0)
        inc[:, 0] += jump
        if ou_phi > 0:
            zz = rng.standard_normal(nb) * math.sqrt(ou_phi) * sig_b
            xs = lfilter([1.0], [1.0, -(1.0 - kap)], zz, zi=np.array([(1.0 - kap) * xo]))[0]
            xprev = np.concatenate([[xo], xs[:-1]])
            inc += ((xs - xprev) / M)[:, None]
            xo = float(xs[-1])
        if price_mart:
            inc -= 0.5 * (inc * inc)
        path = lp + np.cumsum(inc.ravel()).reshape(nb, M)
        lp = path[-1, -1]
        px = np.exp(np.round(path / tick_rel) * tick_rel)
        if return_sub:
            sub_store.append(px.copy())
        o[s0:e0] = px[:, 0]
        h[s0:e0] = px.max(axis=1)
        l[s0:e0] = px.min(axis=1)
        c[s0:e0] = px[:, -1]
    out = dict(t=np.asarray(t, dtype=np.int64), o=o, h=h, l=l, c=c)
    if return_sub:
        out["sub"] = np.concatenate(sub_store, axis=0)
    return out


def within_bar_continuation(bars, thr):
    o, h, l, c = bars["o"], bars["h"], bars["l"], bars["c"]
    up = h >= o * (1 + thr)
    dn = l <= o * (1 - thr)
    only_up = up & ~dn
    only_dn = dn & ~up
    a = np.log(c[only_up] / (o[only_up] * (1 + thr)))
    b = -np.log(c[only_dn] / (o[only_dn] * (1 - thr)))
    x = np.concatenate([a, b])
    return float(1e4 * x.mean()) if len(x) else float("nan"), int(len(x))
