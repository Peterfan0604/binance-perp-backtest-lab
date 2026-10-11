# -*- coding: utf-8 -*-
import time, numpy as np
from g6common import GL, load_hd_cached, signs_like_null, flip_with_signs, low_priority
from worlds import envelope, session_gap_mag, gen_w, within_bar_continuation
low_priority()
bars, W = load_hd_cached()
nb = flip_with_signs(bars, signs_like_null(len(bars["o"]), 99))
env = envelope(bars)
gm, sess = session_gap_mag(bars)
def shape(b, nm):
    r = np.log(b["h"] / b["l"]) * 1e4
    eq = lambda x, y: float(np.mean(x == y))
    w05 = within_bar_continuation(b, 0.0005); w30 = within_bar_continuation(b, 0.003)
    print("%-22s range med %.2f mean %.2f p90 %.2f zero %.3f | O=H %.3f H=C %.3f | cont@0.05%% %.2fbp (n%d) @0.3%% %.2fbp (n%d)" % (
        nm, np.median(r), r.mean(), np.quantile(r, .9), np.mean(r == 0), eq(b["h"], b["o"]), eq(b["h"], b["c"]),
        w05[0], w05[1], w30[0], w30[1]), flush=True)
sl = slice(0, len(bars["o"]))
shape(nb, "flipped real")
rng = np.random.default_rng(1)
for scale, M, df, rho in [(0.70, 20, 4.0, 0.0), (0.42, 20, 4.0, 0.5)]:
    t0 = time.time()
    w = gen_w(bars["t"], env, gm, rng, M=M, df=df, rho=rho, scale=scale)
    shape(w, "W s%.2f M%d df%.0f rho%.1f" % (scale, M, df, rho))
    print("   gen %.1fs  last px %.2f min px %.2f" % (time.time() - t0, w["c"][-1], w["l"].min()), flush=True)
