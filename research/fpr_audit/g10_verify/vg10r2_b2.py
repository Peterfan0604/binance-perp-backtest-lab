# -*- coding: utf-8 -*-
import sys
from vg10_core2 import *

CH = ["INTC", "AMD", "TXN", "AMAT", "ADI", "KLAC", "MU", "LRCX", "TER"]
vxo = pd.read_csv(os.path.join(RAW, "fred_VXOCLS.csv"), parse_dates=["day"]).set_index("day").close
VX = pd.concat([vxo[vxo.index < "1990-01-02"], VIX[VIX.index >= "1990-01-02"]])


def chips(w0, end):
    ds = {c: load(c) for c in CH}; f = lambda k: pd.DataFrame({c: d[k] / d.close.shift(1) for c, d in ds.items()}); cl = f("close") - 1; m = (cl.index >= w0) & (cl.index <= end)
    r = cl[m].clip(-.5, 1).mean(axis=1).fillna(0); ew = (1 + r).cumprod(); pv = ew.shift(1).fillna(1); hi, lo, op = (f(k)[m].mean(axis=1) for k in ("high", "low", "open"))
    return pd.DataFrame(dict(close=ew, high=np.maximum(pv * hi, ew), low=np.minimum(pv * lo, ew), open=pv * op))


def prep(px, beg):
    v = VX.reindex(px.index).ffill().fillna(0).values; I, pa, pb, A, B = signals(px, v, beg=pd.Timestamp(beg)); k = px.index >= beg; r = np.nan_to_num(synth3(px.close.values, px.index)[k]); r[0] = 0
    w = target(pa.mean(1), pb.mean(1), I["sd20"])[k]; pc = px.close.shift(1); lo, hi, op = (3 * (px[c] / pc - 1)[k].fillna(0).values for c in ("low", "high", "open")); return px.index[k], w, r, lo, hi, op


def guard(idx, w, r, lo, hi, cap=None, slip=.01, stay=True, cost=.0014, risk=1.):
    cd = caldays(idx); h = 0.; p = np.zeros(len(w)); H = np.zeros(len(w)); hits = []; stop = False
    for i in range(len(w)):
        if h and i:
            bad = h * (lo[i] if h > 0 else hi[i])
            if cap is not None and bad <= -cap:
                p[i] = -cap - abs(h) * slip - abs(h) * cost / 2 - max(h, 0) * .00039 * cd[i]; h = 0.; hits.append((i, stop)); stop = stay
                H[i] = 0.; continue
            p[i] = h * r[i] - max(h, 0) * .00039 * cd[i]; h *= 1 + r[i]
        if stop: h = 0.; continue
        k = risk * w[i]
        if (k == 0 and h) or k * h < 0 or abs(k - h) > .25 * max(abs(k), abs(h), 1e-12): p[i] -= abs(k - h) * cost / 2; h = k
        H[i] = h
    return pd.Series(p, idx), pd.Series(H, idx), hits


if __name__ == "__main__":
    a, b = pd.Timestamp("1987-10-12"), pd.Timestamp("1987-10-23"); d0 = pd.Timestamp("1987-10-19"); px = {"9檔半導體": chips("1985-01-01", "1995-05-31"), "^NDX": load("^NDX"), "^GSPC": load("^GSPC"), "^RUT": load("^RUT")}
    for n, q in px.items():
        q = q[q.index <= "1995-05-31"]; line = []
        for beg, end in (("1986-01-02", "1989-12-31"), ("1990-01-02", "1995-05-31")):
            z = q[q.index <= end]; z = z[z.index >= "1984-06-01"]
            if (z.index < beg).sum() < 20 and n != "9檔半導體" and beg[:4] == "1986": line.append("(1986 段資料不足:首日 %s)" % z.index[0].date()) if n == "^RUT" else None
            if n == "^RUT" and beg[:4] == "1986": continue
            idx, w, r, lo, hi, op = prep(z, beg); p, H, _ = guard(idx, w, r, lo, hi); s = stats(p); line.append("%s–%s S %.2f 回撤 %.0f%%" % (beg[:4], end[:4], s["S"], s["dd"] * 100))
            if beg[:4] == "1986":
                h0 = H.shift(1)[d0]; day = p[d0]; two = p[a:b].sum(); g = []
                gap = h0 * op[idx.get_loc(d0)]
                for slip in (.01, .05, .10):
                    pg, Hg, hit = guard(idx, w, r, lo, hi, cap=.10, slip=slip); q_ = pg[a:b]; first = [str(idx[i].date()) for i, _ in hit][:2]; g.append("再差%.0f%%:最差日 %.1f%% 兩週 %.1f%% (觸發 %s)" % (slip * 100, q_.min() * 100, q_.sum() * 100, first))
                g2 = []
                for slip in (.01, .05, .10):
                    j = idx >= "1987-10-01"; w2 = w.copy(); pg, Hg, hit = guard(idx[j], w[j], r[j], lo[j], hi[j], cap=.10, slip=slip); q_ = pg[a:b]; g2.append("再差%.0f%%:最差日 %.1f%% 兩週 %.1f%% %s" % (slip * 100, q_.min() * 100, q_.sum() * 100, [str(idx[j][i].date()) for i, _ in hit]))
                print("%s 1987-10-16 收盤部位 %.0f%%;10-19 三倍 收 %.0f%% 開 %.0f%% 低 %.0f%%;當天 %.1f%%(2 倍 %.0f%% 3 倍 %.0f%%)兩週 %.1f%%;開盤跳空就已虧 %.1f%% 權益" % (n, h0 * 100, r[idx.get_loc(d0)] * 100, op[idx.get_loc(d0)] * 100, lo[idx.get_loc(d0)] * 100, day * 100, day * 200, day * 300, two * 100, gap * 100)); print("    全段跑(觸發就永遠停):", "; ".join(g)); print("    從 1987-10-01 起跑:", "; ".join(g2)); print("    10-12~10-23 逐日:", {str(k.date())[5:]: (round(float(H.shift(1)[k]) * 100), round(float(v) * 100, 1)) for k, v in p[a:b].items()})
        print("%-8s" % n, " | ".join(line))
