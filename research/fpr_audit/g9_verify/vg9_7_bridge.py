# -*- coding: utf-8 -*-
from vg9_fast import *

L0, X0 = yf("SOXL"), yf("SOXX"); X0 = X0[X0.index <= L0.index[-1]]
ix = L0.index; o, h, l, c = (L0[k].to_numpy() for k in "ohlc")
fl = feats_f(c); fx = {k: pd.Series(v, index=X0.index).reindex(ix).to_numpy() for k, v in feats_f(X0.c.to_numpy()).items()}
pc = np.concatenate([[np.nan], c[:-1]]); tr = np.nanmax([h - l, np.abs(h - pc), np.abs(l - pc)], axis=0); tr[0] = h[0] - l[0]
atr = pd.Series(tr).ewm(alpha=1 / 14, adjust=False).mean().to_numpy(); atr_s = pd.Series(tr).rolling(14).mean().to_numpy()
day = ix.to_numpy().astype("datetime64[D]")


def run(f, thr=10, stop=None, ent="open", ext="open", hold_rule="entrybar"):
    n = len(c); E = (f["c"] > f["s200"]) & (f["r2"] < thr); XX = f["c"] > f["s5"]; out = []; i = 0
    while i < n - 1:
        if not E[i]: i += 1; continue
        e = i + 1 if ent == "open" else i; pe = o[e] if ent == "open" else c[e]
        sl = pe - stop[i] * 3 if stop is not None else -np.inf
        j = e if ent == "open" else e + 1; done = None
        while j < n:
            if l[j] <= sl: done = (min(o[j], sl), j, "stop"); break
            held = j - e + 1 if ent == "open" else j - e
            if j == n - 1: done = (c[j], j, "open"); break
            if XX[j] or held >= 10:
                done = (o[j + 1], j + 1, "sig") if ext == "open" else (c[j], j, "sig"); break
            j += 1
        if done is None: break
        px, jx, why = done; days = (day[jx] - day[e]).astype(int)
        out.append((e, jx, px / pe - 1 - FUND * days - BASE, why)); i = jx if (why == "stop" or ext == "close") else j + 1 if False else (jx - 1 if ext == "open" and why == "sig" else jx)
        if out[-1][0] >= i and ent == "close": i = out[-1][1]
        i = max(i, e + (0 if ent == "open" else 1)) if ent == "open" else i
    t = pd.DataFrame(out, columns=["e", "x", "net", "why"]); return t


def p(nm, t, base=[None]):
    v = pf(t.net); d = "" if base[0] is None else "  Δ %+.2f" % (v - base[0]); base[0] = v; print("%-44s n %3d PF %.3f%s" % (nm, len(t), v, d))


for a, nm in ((atr, "Wilder ATR"), (atr_s, "簡單平均 ATR")):
    print("--", nm)
    base = [None]
    p("D2 原樣(SOXL 訊號、<10、停損、隔日開盤進出)", run(fl, 10, a), base)
    p("+ SOXX 訊號", run(fx, 10, a), base)
    p("+ 拿掉停損", run(fx, 10, None), base)
    p("+ 收盤進場", run(fx, 10, None, "close", "open"), base)
    p("+ 收盤出場", run(fx, 10, None, "close", "close"), base)
    p("+ 門檻 5", run(fx, 5, None, "close", "close"), base)
print("換一個順序(看拆解是否依賴順序):")
base = [None]
p("D2 原樣", run(fl, 10, atr), base); p("+ 門檻 5(先)", run(fl, 5, atr), base); p("+ 收盤進出", run(fl, 5, atr, "close", "close"), base); p("+ 拿掉停損", run(fl, 5, None, "close", "close"), base); p("+ SOXX 訊號", run(fx, 5, None, "close", "close"), base)
