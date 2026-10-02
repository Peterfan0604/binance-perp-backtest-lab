# -*- coding: utf-8 -*-
import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_k, "1")
import sys, json, time, math
import numpy as np
sys.dont_write_bytecode = True
try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass
HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
sys.path.insert(0, REPO)
HOUR_MS = 3_600_000
T0_MS = 1577836800000
RANK_LO, RANK_HI, MIN_QVOL = 21, 150, 100_000.0

DEFAULTS = dict(
    T=17520, N0=150, n_new=130, p_dead_init=0.25, p_dead_new=0.35,
    sig_lo=0.005, sig_hi=0.015, beta_sd=0.3, alt_sd=0.0035, btc_sd=0.005, mkt_mu=0.0,
    p_jump=0.0008, jump_lo=5.0, jump_hi=10.0,
    garch=False, g_alpha=0.10, g_beta=0.88, gm_alpha=0.06, gm_beta=0.92,
    bounce=None,
    rev_phi=0.0, rev_L=48,
    chase_lo=0.0016, chase_hi=0.0038, chase_dn=1.2, A_sd=0.00027, A_phi=0.85, C_w=0.6, fnoise=0.00009,
    mania_p=0.0015, mania_lo=0.0008, mania_hi=0.003, mania_pos=0.7,
    new_drift=0.0, settle_x=0.0, hod_amp=0.0,
    spike_rate=0.0, spike_lo=0.10, spike_hi=0.40, spike_vol=2.0,
    delist_decline=False, delist_win=720, delist_to=0.03,
    jump_rev=0.0, f_edge=0.0, f_q=0.001, l_edge=0.0,
    kappa=2.0, vol_med=2.0e6, vol_sd=1.0,
)


def _t4(rng, size):
    zz = rng.standard_normal(size, dtype=np.float32)
    g = rng.standard_gamma(2.0, size, dtype=np.float32)
    zz /= np.sqrt(g / np.float32(2.0))
    zz *= np.float32(1.0 / math.sqrt(2.0))
    return zz


def _ar1(rng, n, phi, sd, size=None, heavy=False):
    k = sd * math.sqrt(1.0 - phi * phi)
    if heavy:
        e = k * rng.standard_t(4, n if size is None else (n, size)) / math.sqrt(2.0)
        x = np.empty(e.shape)
        x[0] = sd * rng.standard_t(4, e.shape[1:] if size is not None else None) / math.sqrt(2.0)
        for t in range(1, n):
            x[t] = phi * x[t - 1] + e[t]
        return x
    if size is None:
        e = rng.normal(0.0, k, n)
        x = np.empty(n)
        x[0] = rng.normal(0.0, sd)
        for t in range(1, n):
            x[t] = phi * x[t - 1] + e[t]
        return x
    e = rng.normal(0.0, k, (n, size))
    x = np.empty((n, size))
    x[0] = rng.normal(0.0, sd, size)
    for t in range(1, n):
        x[t] = phi * x[t - 1] + e[t]
    return x


def _garch(z, sig, a, b, J=None):
    T, K = z.shape
    sig = np.asarray(sig, dtype=np.float64)
    w = sig * sig * (1.0 - a - b)
    h = sig * sig
    u = np.empty((T, K), dtype=np.float32)
    s = np.empty((T, K), dtype=np.float32)
    for t in range(T):
        st = np.sqrt(h)
        s[t] = st
        ut = st * z[t]
        if J is not None:
            ut = ut + J[t]
        u[t] = ut
        h = w + a * ut * ut + b * h
    return u, s


def _lagsum(X, L, alive=None, chunk=64):
    T, N = X.shape
    M = np.zeros((T, N), dtype=np.float32)
    for c0 in range(0, N, chunk):
        sl = slice(c0, min(N, c0 + chunk))
        x = X[:, sl].astype(np.float64)
        if alive is not None:
            x = np.where(alive[:, sl], x, 0.0)
        cs = np.zeros((T + 1, x.shape[1]))
        cs[1:] = np.cumsum(x, axis=0)
        lo = np.maximum(np.arange(T) - L, 0)
        M[:, sl] = (cs[np.arange(T)] - cs[lo]).astype(np.float32)
    return M


def world(seed, with_open=False, **kw):
    P = dict(DEFAULTS)
    P.update(kw)
    rng = np.random.default_rng(int(seed))
    T, N0, n_new = int(P["T"]), int(P["N0"]), int(P["n_new"])
    N = N0 + n_new
    f32 = np.float32
    tt = np.arange(T)
    first = np.zeros(N, dtype=np.int64)
    last = np.full(N, T - 1, dtype=np.int64)
    first[N0:] = np.sort(rng.integers(720, T - 24 * 21, n_new))
    dead0 = rng.random(N0) < P["p_dead_init"]
    dead0[0] = False
    last[:N0][dead0] = rng.integers(T // 6, T - 48, int(dead0.sum()))
    deadn = rng.random(n_new) < P["p_dead_new"]
    life = (24 * np.exp(rng.uniform(math.log(30), math.log(720), n_new))).astype(np.int64)
    last[N0:] = np.where(deadn, np.minimum(first[N0:] + life, T - 48), T - 1)
    last[N0:] = np.maximum(last[N0:], np.minimum(first[N0:] + 24 * 10, T - 1))
    alive = (tt[:, None] >= first[None, :]) & (tt[:, None] <= last[None, :])
    lv = _ar1(rng, T, 0.9995, 0.35)
    volt = np.exp(lv - 0.35 ** 2 / 2.0)
    zb = rng.standard_t(4, T) / math.sqrt(2.0)
    if P["garch"]:
        mu_, ms = _garch(zb[:, None].astype(f32), [P["btc_sd"]], P["gm_alpha"], P["gm_beta"])
        m = mu_[:, 0].astype(np.float64)
        msd = ms[:, 0].astype(np.float64)
    else:
        m = P["btc_sd"] * volt * zb
        msd = P["btc_sd"] * volt
    m = m + P["mkt_mu"]
    asd = P["alt_sd"] * volt
    calt = asd * (rng.standard_t(4, T) / math.sqrt(2.0))
    sig = rng.uniform(P["sig_lo"], P["sig_hi"], N)
    sig[0] = 0.0
    beta = np.clip(1.0 + rng.normal(0.0, P["beta_sd"], N), 0.2, 2.5)
    beta[0] = 1.0
    gam = rng.uniform(0.5, 1.5, N)
    gam[0] = 0.0
    z = _t4(rng, (T, N))
    jm = rng.random((T, N), dtype=f32) < P["p_jump"]
    jm[:, 0] = False
    jm &= alive
    ti, ji = np.nonzero(jm)
    del jm
    jsz = rng.choice(np.array([-1.0, 1.0]), len(ti)) * rng.uniform(P["jump_lo"], P["jump_hi"], len(ti)) * sig[ji]
    if not P["garch"]:
        jsz = jsz * volt[ti]
    J = np.zeros((T, N), dtype=f32)
    J[ti, ji] = jsz.astype(f32)
    if P["garch"]:
        u, sdp = _garch(z, np.where(sig > 0, sig, 1e-6), P["g_alpha"], P["g_beta"], J)
        del z
        sdp[:, 0] = 0.0
    else:
        sdp = (sig[None, :].astype(f32) * volt[:, None].astype(f32))
        u = z
        u *= sdp
        u += J
        del z
    u[~alive] = 0.0
    if P["rev_phi"]:
        u += f32(P["rev_phi"] / P["rev_L"]) * _lagsum(u, int(P["rev_L"]), alive)
    if P["jump_rev"]:
        u += f32(-P["jump_rev"] / 12.0) * _lagsum(J, 12, alive)
    del J
    r = u
    r += beta[None, :].astype(f32) * m[:, None].astype(f32)
    r += gam[None, :].astype(f32) * calt[:, None].astype(f32)
    r[:, 0] = m.astype(f32)
    if P["new_drift"]:
        mu_n = (1.0 + P["new_drift"]) ** (1.0 / 8760.0) - 1.0
        r[:, N0:] += f32(mu_n)
    if P["l_edge"]:
        for j in range(N0, N):
            a = int(first[j]) + 25
            b = min(a + 168, int(last[j]) + 1)
            if b > a:
                r[a:b, j] -= f32(P["l_edge"] / 168.0)
    if P["settle_x"]:
        xj = (P["settle_x"] * rng.uniform(0.5, 1.5, N)).astype(f32)
        xj[0] = 0.0
        pre = np.nonzero((tt + 1) % 8 == 0)[0]
        post = np.nonzero(tt % 8 == 0)[0]
        r[pre] += xj[None, :]
        r[post] -= xj[None, :]
    if P["hod_amp"]:
        ph = rng.uniform(0, 2 * math.pi)
        s_ = (P["hod_amp"] * np.sin(2 * math.pi * (tt % 24) / 24.0 + ph)).astype(f32)
        r[:, 1:] += s_[:, None]
    if P["delist_decline"]:
        mu_d = P["delist_to"] ** (1.0 / P["delist_win"]) - 1.0
        for j in np.nonzero(last < T - 1)[0]:
            a = max(int(first[j]) + 1, int(last[j]) - int(P["delist_win"]) + 1)
            r[a:int(last[j]) + 1, j] += f32(mu_d)
    r[~alive] = 0.0
    taus = np.arange(8, T, 8)
    nS = len(taus)
    R24 = np.zeros((nS, N), dtype=np.float64)
    for c0 in range(0, N, 64):
        sl = slice(c0, min(N, c0 + 64))
        cs = np.zeros((T + 1, sl.stop - sl.start))
        cs[1:] = np.cumsum(r[:, sl].astype(np.float64), axis=0)
        R24[:, sl] = cs[taus] - cs[np.maximum(taus - 24, 0)]
    C = _ar1(rng, nS, P["A_phi"], 1.0, heavy=True)
    a_ = _ar1(rng, nS, P["A_phi"], 1.0, N, heavy=True)
    A = P["A_sd"] * (P["C_w"] * C[:, None] + math.sqrt(1.0 - P["C_w"] ** 2) * a_)
    if P["mania_p"]:
        jmp = (rng.random((nS, N)) < P["mania_p"]) * np.where(rng.random((nS, N)) < P["mania_pos"], 1.0, -1.0)             * rng.uniform(P["mania_lo"], P["mania_hi"], (nS, N))
        Mn = np.zeros((nS, N))
        Mn[0] = jmp[0]
        for k in range(1, nS):
            Mn[k] = P["A_phi"] * Mn[k - 1] + jmp[k]
        A = A + Mn
        del jmp, Mn
    chase = rng.uniform(P["chase_lo"], P["chase_hi"], N)
    ch = chase[None, :] * np.where(R24 > 0, R24, P["chase_dn"] * R24)
    rate = 0.0001 + A + ch + P["fnoise"] * rng.normal(0.0, 1.0, (nS, N))
    rate = np.clip(rate, -0.0075, 0.0075)
    valid = (taus[:, None] >= first[None, :] + 8) & (taus[:, None] <= last[None, :])
    si, sj = np.nonzero(valid)
    fund_h = taus[si].astype(np.int64)
    fund_j = sj.astype(np.int64)
    fund_rate = rate[si, sj]
    del R24, a_, A, ch, rate, valid
    if P["f_edge"]:
        ext = np.abs(fund_rate) >= P["f_q"]
        eh, ej = fund_h[ext], fund_j[ext]
        v = -np.sign(fund_rate[ext]) * P["f_edge"] / 24.0
        for c0 in range(0, N, 64):
            sl = slice(c0, min(N, c0 + 64))
            mm = (ej >= sl.start) & (ej < sl.stop)
            D = np.zeros((T + 25, sl.stop - sl.start))
            np.add.at(D, (eh[mm], ej[mm] - sl.start), v[mm])
            np.add.at(D, (eh[mm] + 24, ej[mm] - sl.start), -v[mm])
            r[:, sl] += np.cumsum(D, axis=0)[:T].astype(f32)
        r[~alive] = 0.0
    np.clip(r, -0.9, 3.0, out=r)
    r[first, np.arange(N)] = 0.0
    mid = np.empty((T, N), dtype=f32)
    for c0 in range(0, N, 64):
        sl = slice(c0, min(N, c0 + 64))
        mid[:, sl] = (50.0 * np.exp(np.cumsum(np.log1p(r[:, sl].astype(np.float64)), axis=0))).astype(f32)
    close = mid.copy()
    opn = np.empty((T, N), dtype=f32)
    if P["bounce"]:
        lo_, hi_ = P["bounce"]
        rho = rng.uniform(lo_, hi_, N)
        var = np.array([float(np.var(r[first[j] + 1:last[j] + 1, j].astype(np.float64))) for j in range(N)])
        h = np.sqrt(np.maximum(-rho * var / (1.0 + 2.0 * rho), 0.0)).astype(f32)
        h[0] = 0.0
        q = np.where(rng.random((T, N), dtype=f32) < 0.5, f32(-1.0), f32(1.0))
        q *= h[None, :]
        close *= np.exp(q)
        q = np.where(rng.random((T, N), dtype=f32) < 0.5, f32(-1.0), f32(1.0))
        q *= h[None, :]
        opn[1:] = mid[:-1] * np.exp(q[1:])
        opn[0] = mid[0]
        del q
    else:
        opn[1:] = close[:-1]
        opn[0] = close[0]
    sp_i = sp_j = None
    if P["spike_rate"]:
        spm = (rng.random((T, N), dtype=f32) < P["spike_rate"] / 720.0) & alive
        spm[:, 0] = False
        spm[first, np.arange(N)] = False
        spm[last, np.arange(N)] = False
        spm[1:] &= ~spm[:-1]
        sp_i, sp_j = np.nonzero(spm)
        del spm
        sg = rng.choice(np.array([-1.0, 1.0]), len(sp_i))
        fct = 1.0 + sg * rng.uniform(P["spike_lo"], P["spike_hi"], len(sp_i))
        close[sp_i, sp_j] = (mid[sp_i, sp_j] * fct).astype(f32)
        opn[sp_i + 1, sp_j] = mid[sp_i, sp_j]
    del mid
    sd_tot = np.empty((T, N), dtype=f32)
    mv = msd ** 2
    av = asd ** 2
    for c0 in range(0, N, 64):
        sl = slice(c0, min(N, c0 + 64))
        sd_tot[:, sl] = np.sqrt((beta[sl] ** 2)[None, :] * mv[:, None] + (gam[sl] ** 2)[None, :] * av[:, None]
                                + sdp[:, sl].astype(np.float64) ** 2).astype(f32)
    del sdp
    e1 = np.abs(rng.standard_normal((T, N), dtype=f32))
    e1 *= f32(0.6)
    e1 *= sd_tot
    high = np.maximum(opn, close)
    high *= (f32(1.0) + e1)
    e1 = np.abs(rng.standard_normal((T, N), dtype=f32))
    e1 *= f32(0.6)
    e1 *= sd_tot
    low = np.minimum(opn, close)
    low *= np.maximum(f32(1.0) - e1, f32(0.05))
    del e1
    if P["garch"]:
        sd_ref = np.sqrt((beta ** 2) * P["btc_sd"] ** 2 + (gam ** 2) * P["alt_sd"] ** 2 + sig ** 2).astype(f32)
        rel = np.abs(r) / sd_ref[None, :]
    else:
        rel = np.abs(r) / np.maximum(sd_tot, f32(1e-9))
    del sd_tot, r
    base = np.exp(rng.normal(math.log(P["vol_med"]), P["vol_sd"], N))
    base[0] = 1e9
    act = np.exp(0.5 * lv).astype(f32)
    qv = rel
    qv *= f32(P["kappa"])
    qv += f32(1.0)
    qv *= act[:, None]
    qv *= base[None, :].astype(f32)
    nz = rng.standard_normal((T, N), dtype=f32)
    nz *= f32(0.35)
    qv *= np.exp(nz)
    del nz
    if len(ti):
        qv[ti, ji] *= np.exp(rng.normal(math.log(4.0), 0.5, len(ti))).astype(f32)
    if sp_i is not None and len(sp_i):
        qv[sp_i, sp_j] *= np.exp(rng.normal(math.log(P["spike_vol"]), 0.7, len(sp_i))).astype(f32)
    for j in range(N0, N):
        qv[first[j]:first[j] + 24, j] *= f32(3.0)
    nal = ~alive
    qv[nal] = np.nan
    close[nal] = np.nan
    high[nal] = np.nan
    low[nal] = np.nan
    opn[nal] = np.nan
    del nal
    panel = dict(hours=T0_MS + tt.astype(np.int64) * HOUR_MS, symbols=np.array(["BTCUSDT"] + ["S%03dUSDT" % j for j in range(1, N)], dtype=object),
                 close=close, high=high, low=low, qvol=qv, alive=alive, first_hour=first, last_hour=last,
                 fund_h=fund_h, fund_j=fund_j, fund_rate=fund_rate, fund_iv=np.full(len(fund_h), 8.0), btc_index=0)
    if with_open:
        panel["open"] = opn
    else:
        del opn
    return panel


RF = dict(chase_lo=0.0008, chase_hi=0.0022, chase_dn=1.0, A_sd=0.0002, A_phi=0.9, mania_p=0.005, mania_lo=0.001, mania_hi=0.006, mania_pos=0.35)

SCEN = {
    "W1_base":     dict(),
    "W2_garch":    dict(garch=True),
    "W3_bounce":   dict(bounce=(-0.10, -0.05)),
    "W4_reversal": dict(rev_phi=-0.10, rev_L=48, chase_lo=0.0036, chase_hi=0.0066, A_sd=0.00011, mania_p=0.0005),
    "W5_newdrift": dict(new_drift=-0.5),
    "W6_settle":   dict(settle_x=0.0015, hod_amp=0.0005),
    "W7_spike":    dict(spike_rate=1.0),
    "W8_delist":   dict(delist_decline=True, p_dead_init=0.40, p_dead_new=0.50),
    "P1_rev":      dict(jump_rev=0.2),
    "P2_f":        dict(f_edge=0.01),
    "P3_l":        dict(new_drift=-0.5, l_edge=0.05),
    "W1r_base":    dict(RF),
    "W4r_reversal": dict(RF, rev_phi=-0.10, rev_L=48),
    "P2r_f":       dict(RF, f_edge=0.01),
}
TRUE_FAMS = {"W4_reversal": ("R",), "W4r_reversal": ("R",), "P1_rev": ("R",), "P2_f": ("F",), "P2r_f": ("F",), "P3_l": ("L",)}


def _init():
    try:
        import ctypes
        k32 = ctypes.windll.kernel32
        k32.GetCurrentProcess.restype = ctypes.c_void_p
        k32.SetPriorityClass.argtypes = [ctypes.c_void_p, ctypes.c_uint32]
        k32.SetPriorityClass(k32.GetCurrentProcess(), 0x00000040)
    except Exception:
        pass


def gate(hl, prep, n_null, seed=777):
    fams = list(hl.FAMILIES)
    cfgs = hl.all_configs(fams)
    prims = hl.primary_configs(fams)
    real = {c["id"]: hl.evaluate(prep, c["family"], c) for c in cfgs}
    si = {c["id"]: real[c["id"]].get("s0", 0) for c in prims}
    null = hl.run_null(prep, prims, n_null, seed, si)
    pR = dict(hl.FAMILIES["R"]["primary"])
    vol = {}
    for vm in hl.VOL_MULT_ALT:
        vol[vm] = hl.evaluate(prep, "R", pR, vol_mult=vm)
    pF = dict(hl.FAMILIES["F"]["primary"])
    tF, jF, dF = hl.events_for(prep, "F", pF)
    c8 = hl.f_increment_t(prep, tF, jF, dF, int(pF["H"]), control=True)
    c8r = hl.f_increment_t(prep, tF, jF, dF, int(pF["H"]), control=False)

    def _ann(x):
        return x.get("ann_ret", -1.0) if isinstance(x, dict) and x.get("active") else -1.0
    extra = {"R": dict(vol2_ann=_ann(vol.get(2.0)), vol5_ann=_ann(vol.get(5.0))), "F": dict(c8_t=c8, c8_t_raw=c8r)}
    fam, thr, zmax, stats = hl.judge(real, null, fams, extra=extra)
    iv = hl.threshold_interval(zmax)
    diag = {}
    try:
        ids = [c["id"] + "@rot" for c in prims if real[c["id"]].get("active")]
        Z = []
        for i in ids:
            gs = stats[hl.gross_id(i)]
            Z.append((np.asarray(null[hl.gross_id(i)], dtype=float) - max(float(gs["mean"]), 0.0)) / (float(gs["sd"]) if gs["sd"] > 0 else 1.0))
        Z = np.vstack(Z)
        if Z.shape[0] >= 2:
            C = np.corrcoef(Z)
            diag["null_corr"] = {"%s-%s" % (ids[a][0], ids[b][0]): float(C[a, b]) for a in range(len(ids)) for b in range(a + 1, len(ids))}
            prng = np.random.default_rng(12345)
            thr_i = [float(np.percentile(np.vstack([z[prng.permutation(len(z))] for z in Z]).max(axis=0), 95)) for _ in range(200)]
            diag["thr_indep"] = float(np.median(thr_i))
            diag["thr_common_recalc"] = float(np.percentile(Z.max(axis=0), 95))
    except Exception as e:
        diag["err"] = str(e)[:120]
    return dict(real=real, null=null, fam=fam, thr=thr, iv=iv, stats=stats, vol=vol, prims=prims, si=si, fams=fams, extra=extra, diag=diag)


def fam_record(hl, g):
    out = {}
    st = g["stats"]
    for f in g["fams"]:
        jg = g["fam"][f]
        pid = jg["primary"]
        r = g["real"][pid]
        d = dict(active=bool(jg.get("active")), n_events=int(r.get("n_events", 0)))
        if jg.get("active"):
            cr, cf = pid + "@rot", pid + "@flip"
            gf = st.get(hl.gross_id(cf), {})
            d.update(enough=jg["enough"], z_rot=jg["z_rot"], z_flip=jg["z_flip"],
                     z_rot_net=hl.z_of(r["t_stat"], st[cr], hl.null_center(st, cr)),
                     c1=jg["c1_gate"], c2=jg["c2_halves"], c3=jg["c3_grid"], c4=jg["c4_alpha"], c5=jg["c5_cost2x"], c6=jg["c6_volmult"],
                     c7=jg["c7_funding"], c8=jg["c8_increment"], c8_t=jg.get("c8_t"), c8_t_raw=jg.get("c8_t_raw"),
                     passed=jg["pass_prereg"], grid_pos=jg["grid_pos"],
                     t_stat=r["t_stat"], t_gross=r["t_gross"], t_plain=r["t_plain"],
                     null_rot_gmean=jg["null_rot_gross_mean"], null_rot_gsd=jg["null_rot_gross_sd"], null_rot_mean=jg["null_rot_mean"], null_rot_sd=jg["null_rot_sd"],
                     null_flip_mean=jg["null_flip_mean"], null_flip_sd=jg["null_flip_sd"], null_flip_center=jg["null_flip_center"], null_flip_gmean=gf.get("mean"),
                     ann_ret=r["ann_ret"], ann_gross=r["ann_gross"], ann_cost=r["ann_cost"], ann_cost_rng=r["ann_cost_rng"], ann_fund=r["ann_fund"],
                     ann_net_fund=r["ann_net_fund"], ann_ret_cost2x=r["ann_ret_cost2x"], half1=r["half1_ann"], half2=r["half2_ann"],
                     alpha_btc=r["alpha_btc"], alpha_ew=r["alpha_ew"], gross_exposure=r["gross_exposure"], net_exposure=r["net_exposure"],
                     in_market=r["in_market"], n_long=r["n_long"], n_short=r["n_short"], sharpe=r["sharpe"])
        out[f] = d
    return out


def run_world(scen, seed, n_null, kw=None, probe=False):
    import hourly_lab as hl
    t0 = time.time()
    params = dict(SCEN[scen])
    params.update(kw or {})
    panel = world(seed, with_open=True, **params)
    t_world = time.time() - t0
    prep = hl.prepare(panel, rank_lo=RANK_LO, rank_hi=RANK_HI, min_qvol=MIN_QVOL)
    for k in ("high", "low", "open"):
        panel.pop(k, None)
    t_prep = time.time() - t0 - t_world
    fr = panel["fund_rate"]
    ok_u = prep["U"][np.minimum((panel["fund_h"] - 1) // 24, prep["U"].shape[0] - 1), panel["fund_j"]]
    fq = dict(n=int(ok_u.sum()), p_ge10=float((np.abs(fr[ok_u]) >= 0.001).mean()) if ok_u.any() else 0.0,
              p_ge20=float((np.abs(fr[ok_u]) >= 0.002).mean()) if ok_u.any() else 0.0,
              pos_share=float((fr[ok_u] >= 0.001).sum() / max(1, (np.abs(fr[ok_u]) >= 0.001).sum())), mean=float(fr[ok_u].mean()) if ok_u.any() else 0.0)
    usz = prep["U"].sum(axis=1)
    base = dict(scen=scen, seed=int(seed), method=hl.METHOD_VERSION, T=int(prep["T"]), N=int(prep["N"]), n_null=int(n_null),
                candF=int(len(prep["candF"]["t"])), candR=int(len(prep["candR"]["t"])), candL=int(len(prep["candL"]["t"])), spikes=int(prep["spikes"]),
                univ_mean=float(usz[usz > 0].mean()) if (usz > 0).any() else 0.0, fund=fq, sec_world=round(t_world, 1), sec_prep=round(t_prep, 1),
                n_dead=int(prep["dead"].sum()))
    if probe:
        ev = {}
        for c in hl.primary_configs():
            t, j, d = hl.events_for(prep, c["family"], c)
            ev[c["id"]] = dict(n=int(len(t)), long=int((d > 0).sum()), short=int((d < 0).sum()))
        base["events"] = ev
        tq = time.time()
        hl.run_null(prep, hl.primary_configs(), 3, 777, {c["id"]: 0 for c in hl.primary_configs()})
        base["sec_null_per_run"] = round((time.time() - tq) / 3.0, 2)
        base["sec"] = round(time.time() - t0, 1)
        return base
    g = gate(hl, prep, n_null)
    out = dict(base)
    out.update(thr=g["thr"], thr_iv=list(g["iv"]), fams=g["fams"], diag=g.get("diag"))
    out["fam"] = fam_record(hl, g)
    out["R_vol"] = {("%g" % k): (dict(ann=v.get("ann_ret"), t=v.get("t_stat"), n=v.get("n_events")) if v.get("active") else None) for k, v in g["vol"].items()}
    out["delay1"] = {}
    for c in g["prims"]:
        r1 = hl.evaluate(prep, c["family"], c, delay=1)
        out["delay1"][c["family"]] = dict(t=r1.get("t_stat"), t_gross=r1.get("t_gross"), ann=r1.get("ann_ret")) if r1.get("active") else None
    out["sec"] = round(time.time() - t0, 1)
    return out


def work(args):
    scen, seed, n_null, kw = args
    if os.path.exists(os.path.join(HERE, "STOP")):
        return None
    try:
        return run_world(scen, seed, n_null, kw)
    except Exception as e:
        import traceback
        return dict(scen=scen, seed=seed, error="%s: %s" % (type(e).__name__, str(e)[:200]), tb=traceback.format_exc()[-800:])


def wilson(k, n, z=1.96):
    if n == 0:
        return (0, 0)
    p = k / n
    d = 1 + z * z / n
    c = p + z * z / (2 * n)
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return ((c - h) / d, (c + h) / d)


def _pct(k, n, ci=True):
    if n == 0:
        return "—"
    lo, hi = wilson(k, n)
    return ("%.1f%% [%.1f, %.1f]" % (100 * k / n, 100 * lo, 100 * hi)) if ci else "%.1f%%" % (100 * k / n)


def _sd(a):
    a = np.asarray([x for x in a if x is not None], dtype=float)
    return float(a.std(ddof=1)) if len(a) > 1 else 0.0


def _m(a):
    a = np.asarray([x for x in a if x is not None], dtype=float)
    return float(a.mean()) if len(a) else float("nan")


def load_rows(path):
    rows = [json.loads(l) for l in open(path, encoding="utf-8") if l.strip()]
    errs = [r for r in rows if "error" in r]
    rows = [r for r in rows if "error" not in r]
    return rows, errs


def summarize(path):
    rows, errs = load_rows(path)
    n = len(rows)
    if not n:
        print("%s: 無結果(錯誤 %d)" % (path, len(errs)))
        if errs:
            print(errs[0].get("tb", errs[0]["error"]))
        return
    scen = rows[0]["scen"]
    fams = rows[0]["fams"]
    if "c8" not in next(iter(r["fam"][f] for r in rows for f in fams if r["fam"][f].get("active")), {"c8": 0}):
        print("%s:這是修正前(hourly_lab-1)的紀錄,請用 commit d9137f9 的 hl_fpr.py 重印" % path)
        return
    true_f = TRUE_FAMS.get(scen, ())
    fp_f = [f for f in fams if f not in true_f]
    a = sum(any(r["fam"][f].get("c1") for f in fams) for r in rows)
    b = sum(any(r["fam"][f].get("passed") for f in fams) for r in rows)
    a2 = sum(any(r["fam"][f].get("c1") for f in fp_f) for r in rows)
    b2 = sum(any(r["fam"][f].get("passed") for f in fp_f) for r in rows)
    print("=== %s(%s;%s): %d worlds(錯誤 %d)| 任一家族 c1 %s | 任一家族 pass %s | 不含 %s:c1 %s pass %s | 門檻中位 %.2f(區間中位 %.2f~%.2f)| %.0f s/world | 候選 F %.0f R %.0f L %.0f | universe %.0f | 下市 %.0f 檔" % (
        scen, rows[0].get("method"), os.path.basename(path), n, len(errs), _pct(a, n), _pct(b, n), "/".join(true_f) or "—", _pct(a2, n), _pct(b2, n),
        np.median([r["thr"] for r in rows]), np.median([r["thr_iv"][0] for r in rows]), np.median([r["thr_iv"][1] for r in rows]),
        np.mean([r["sec"] for r in rows]), np.mean([r["candF"] for r in rows]), np.mean([r["candR"] for r in rows]), np.mean([r["candL"] for r in rows]),
        np.mean([r["univ_mean"] for r in rows]), np.mean([r.get("n_dead", 0) for r in rows])), flush=True)
    fq = [r["fund"] for r in rows]
    print("   資金費(universe 內結算):|r8| ≥ 0.1%% %.1f%%、≥ 0.2%% %.2f%%、極端中正值占 %.0f%%" % (
        100 * _m([x["p_ge10"] for x in fq]), 100 * _m([x["p_ge20"] for x in fq]), 100 * _m([x["pos_share"] for x in fq])))
    for f in fams:
        act = [r for r in rows if r["fam"][f].get("active")]
        if not act:
            print("   %s 無部位" % f)
            continue
        X = [r["fam"][f] for r in act]
        c1 = sum(bool(x["c1"]) for x in X)
        ps = sum(bool(x["passed"]) for x in X)
        zr_pass = sum(x["z_rot"] > r["thr"] for x, r in zip(X, act))
        zf_pass = sum(x["z_flip"] > r["thr"] for x, r in zip(X, act))
        sdr = np.array([x["null_rot_gsd"] for x in X])
        sdf = np.array([x["null_flip_sd"] for x in X])
        print("   %s 事件 %.0f | c1 %s(旋轉過 %d、翻轉過 %d)| pass %d (%.1f%%) | z_rot(毛)%+.2f ± %.2f | z_flip(淨)%+.2f ± %.2f | 修正前淨對淨旋轉 z %+.2f | "
              "t 淨 %+.2f ± %.2f 毛 %+.2f ± %.2f | 旋轉毛 null 平均 %+.2f sd 中位 %.2f(<1 %.0f%%)| 翻轉 null 淨平均 %+.2f sd 中位 %.2f | 成本拖累 t 真實 %.2f / 翻轉 %.2f" % (
                  f, _m([x["n_events"] for x in X]), _pct(c1, n), zr_pass, zf_pass, ps, 100 * ps / n, _m([x["z_rot"] for x in X]), _sd([x["z_rot"] for x in X]),
                  _m([x["z_flip"] for x in X]), _sd([x["z_flip"] for x in X]), _m([x["z_rot_net"] for x in X]),
                  _m([x["t_stat"] for x in X]), _sd([x["t_stat"] for x in X]), _m([x["t_gross"] for x in X]), _sd([x["t_gross"] for x in X]),
                  _m([x["null_rot_gmean"] for x in X]), np.median(sdr), 100 * (sdr < 1).mean(), _m([x["null_flip_mean"] for x in X]), np.median(sdf),
                  _m([x["t_gross"] - x["t_stat"] for x in X]), _m([(x["null_flip_gmean"] - x["null_flip_mean"]) for x in X if x.get("null_flip_gmean") is not None])), flush=True)
        extra = ""
        if f == "F":
            c8t = [x.get("c8_t") for x in X if x.get("c8_t") is not None]
            extra = " | c8 t %+.2f ± %.2f(> 2 占 %.0f%%;不控制 %+.2f)" % (_m(c8t), _sd(c8t), 100 * np.mean([v > 2 for v in c8t]) if c8t else float("nan"),
                                                                     _m([x.get("c8_t_raw") for x in X]))
        print("        年化淨 %+.1f%% 毛 %+.1f%% 成本 %.1f%%(振幅 %.1f%%)資金費 %+.1f%% | 曝險 %.2f 淨 %+.2f 在場 %.0f%% | c2 %.0f%% c3 %.0f%% c4 %.0f%% c5 %.0f%% c6 %.0f%% c7 %.0f%% c8 %.0f%% | enough %.0f%%%s" % (
            100 * _m([x["ann_ret"] for x in X]), 100 * _m([x["ann_gross"] for x in X]), 100 * _m([x["ann_cost"] for x in X]), 100 * _m([x["ann_cost_rng"] for x in X]),
            100 * _m([x["ann_fund"] for x in X]), _m([x["gross_exposure"] for x in X]), _m([x["net_exposure"] for x in X]), 100 * _m([x["in_market"] for x in X]),
            100 * _m([bool(x["c2"]) for x in X]), 100 * _m([bool(x["c3"]) for x in X]), 100 * _m([bool(x["c4"]) for x in X]), 100 * _m([bool(x["c5"]) for x in X]),
            100 * _m([bool(x["c6"]) for x in X]), 100 * _m([bool(x["c7"]) for x in X]), 100 * _m([bool(x["c8"]) for x in X]), 100 * _m([bool(x["enough"]) for x in X]), extra), flush=True)
        d1 = [r["delay1"].get(f) for r in act if r.get("delay1", {}).get(f)]
        if d1:
            print("        延後 1 根:t 淨 %+.2f 毛 %+.2f" % (_m([x["t"] for x in d1]), _m([x["t_gross"] for x in d1])), flush=True)
    rv = [r["R_vol"] for r in rows if r.get("R_vol")]
    if rv:
        print("   R 成交額門檻 2 倍 / 5 倍(c6):年化淨 %+.1f%% / %+.1f%%;t %+.2f / %+.2f" % (
            100 * _m([(x.get("2") or {}).get("ann") for x in rv]), 100 * _m([(x.get("5") or {}).get("ann") for x in rv]),
            _m([(x.get("2") or {}).get("t") for x in rv]), _m([(x.get("5") or {}).get("t") for x in rv])), flush=True)


def _parse_kw(args):
    kw = {}
    for a in args:
        if "=" in a:
            k, v = a.split("=", 1)
            try:
                kw[k] = float(v) if ("." in v or "e" in v.lower()) else int(v)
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
    if sys.argv[1] == "probe":
        scen = sys.argv[2]
        seed = int(sys.argv[3]) if len(sys.argv) > 3 else 1
        kw = _parse_kw(sys.argv[4:])
        res = run_world(scen, 300000 + seed, 3, kw, probe=True)
        print(json.dumps(res, ensure_ascii=False, indent=1))
        sys.exit(0)
    scen, n_worlds, n_null, workers = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), min(int(sys.argv[4]), 3)
    kw = _parse_kw(sys.argv[5:])
    tag = scen + ("".join("_%s%g" % (k, v) for k, v in sorted(kw.items())) if kw else "") + os.environ.get("HL_TAG", "")
    seed0 = int(os.environ.get("HL_SEED0", "300000"))
    prefix = os.environ.get("HL_PREFIX", "hl2")
    path = os.path.join(HERE, "%s_%s.jsonl" % (prefix, tag))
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
    t0 = time.time()
    k = 0
    with mp.Pool(workers, initializer=_init, maxtasksperchild=4) as pool, open(path, "a", encoding="utf-8") as fo:
        for res in pool.imap_unordered(work, todo, chunksize=1):
            if res is None:
                continue
            fo.write(json.dumps(res) + "\n")
            fo.flush()
            k += 1
            if k % 5 == 0:
                print("  %s %d/%d  %.0fs" % (tag, k, len(todo), time.time() - t0), flush=True)
    print("DONE %s %d worlds in %.0fs" % (tag, k, time.time() - t0), flush=True)
    summarize(path)
