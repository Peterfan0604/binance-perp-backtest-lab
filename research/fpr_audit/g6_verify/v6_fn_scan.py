# -*- coding: utf-8 -*-
import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
BT = HERE.parents[1]
sys.path.insert(0, str(BT))
sys.path.insert(0, str(HERE))
import v2_indep_grid as V
import grid_lab as GL


class GridKpre(V.GridK):

    def __init__(self, *a, **k):
        super().__init__(*a, **k)
        self.open_stops = []

    def cross(self, b, d, n, gap, is_open, ob):
        if self.skip is not None and not (self.skip == (b, d) and is_open):
            pass
        k = n - self.center
        if (self.skip is None or not (self.skip == (b, d) and is_open)) and not (-self.K < k < self.K) and is_open:
            trig = self.L(n) * (1.0 + d * V.EPS)
            self.open_stops.append((b, bool(gap), ob, trig, abs(self.pos)))
            if not gap and self.mode == "pre":
                if self.skip is not None:
                    self.skip = None
                self.cash += self.pos * trig
                self.cnot += abs(self.pos) * trig
                self.pos = 0.0
                self._close(b, 0)
                self.start(n, False)
                return
        super().cross(b, d, n, gap, is_open, ob)


def run(mode, hd, W, keys):
    res = {}
    stops = {}
    for ph in V.PHASES:
        orig = V.GridK

        class _G(GridKpre):
            pass
        _G.mode = mode
        V.GridK = _G
        try:
            M, _ = V.run_engine(hd["t"], hd["o"], hd["h"], hd["l"], hd["c"], 0.02, ph, (8, 16), W)
        finally:
            V.GridK = orig
        for m in M:
            E = V.episodes_frame(m, hd["t"])
            P = V.period_table(E, keys, V.month_of) / len(V.PHASES)
            res[m.K] = P if m.K not in res else res[m.K] + P
            os_ = pd.DataFrame(m.open_stops, columns=["bar", "gap", "open", "trig", "abspos"])
            stops.setdefault(m.K, []).append(os_)
            if mode == "L4":
                res.setdefault(("E", m.K), []).append(E)
    return res, stops


hd = GL.load_hd_wti()
wms, _ = GL.roll_windows_wti(hd)
W = V.bars_from_windows(hd["t"], wms)
keys = sorted(set(V.month_of(hd["t"]).tolist()))
out = {}
resL4, stL4 = run("L4", hd, W, keys)
resPre, _ = run("pre", hd, W, keys)
for K in (8, 16):
    P, Q = resL4[K], resPre[K]
    S = pd.concat(stL4[K])
    S["slip_vs_trig"] = (S.open / S.trig - 1.0) * np.sign(S.open - S.trig)
    out["K%d" % K] = dict(
        ann_gross_L4=12 * float(P.G.mean()), ann_net_L4=12 * float(P.N.mean()),
        ann_gross_preL4=12 * float(Q.G.mean()), ann_net_preL4=12 * float(Q.N.mean()),
        L4_effect_on_ann_net=12 * float(P.N.mean() - Q.N.mean()),
        open_stops_per_phase=len(S) / 4, gap_open_stops_per_phase=float(S.gap.sum()) / 4,
        nongap_open_stops_per_phase=float((~S.gap).sum()) / 4,
        nongap_open_beyond_trigger_median=float(S[~S.gap].slip_vs_trig.median()) if (~S.gap).any() else None,
    )
    Es = pd.concat(resL4[("E", K)])
    Es = Es[~Es.empty_restart]
    Es["key"] = V.month_of(Es.t_end.to_numpy())
    by = Es.groupby("kind").agg(n=("G", "size"), G_sum=("G", "sum"), N_sum=("N", "sum"), G_mean=("G", "mean"))
    nyears = len(keys) / 12
    out["K%d" % K]["by_kind_per_year_phase_avg"] = {
        str(k): dict(episodes_per_phase=float(r.n) / 4, G_per_year=float(r.G_sum) / 4 / nyears,
                     N_per_year=float(r.N_sum) / 4 / nyears, G_mean_per_episode=float(r.G_mean))
        for k, r in by.iterrows()}
    out["K%d" % K]["cost_split_per_year"] = dict(
        adv_embedded_in_fills=12 * float(P.adv.mean()), maker=12 * V.MAKER * float(P.fnot.mean()),
        close_cost_total=12 * (V.TAKER + V.SLIP) * float(P.cnot.mean()),
        check_net_equals_cash_minus_costs=float(np.max(np.abs(
            P.N.to_numpy() - (P.cash - V.MAKER * P.fnot - (V.TAKER + V.SLIP) * P.cnot).to_numpy()))),
        check_G_minus_adv_equals_cash=float(np.max(np.abs((P.G - P.adv - P.cash).to_numpy()))))
    N = P.N.to_numpy()
    G = P.G.to_numpy()
    worst = np.argsort(N)[:5]
    out["K%d" % K]["worst_months"] = [(int(keys[i]), float(N[i]), float(G[i])) for i in worst]
    keep = np.ones(len(N), bool)
    keep[np.argsort(N)[:3]] = False
    out["K%d" % K]["descr_drop_worst3_months"] = dict(ann_gross=12 * float(G[keep].mean()),
                                                      ann_net=12 * float(N[keep].mean()))
    yrs = np.array(keys) // 100
    out["K%d" % K]["by_year_ann_gross"] = {int(y): 12 * float(G[yrs == y].mean()) for y in sorted(set(yrs))}
(HERE / "v6_fn_scan.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
print(json.dumps(out, ensure_ascii=False, indent=1))
