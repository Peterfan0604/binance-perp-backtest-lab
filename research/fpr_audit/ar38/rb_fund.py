# -*- coding: utf-8 -*-
import os, json
from rb_common import *
from rb_lib import *
import pandas as pd

set_idle()
P = load_panel(big=("qv", "rng", "retp"))
prep_fund(P)
T = int(P["T"]); N = int(P["N"]); syms = [str(s) for s in P["syms"]]
E = pd.read_csv(os.path.join(OUT, "rb_L_unit_events2.csv"))
D = pd.read_csv(os.path.join(OUT, "rb_L_data.csv"))
OUTJ = {}
f = E.fund.values
OUTJ["fund_event"] = dict(mean=float(f.mean()), median=float(np.median(f)), frac_pay=float((f < 0).mean()), q=[float(x) for x in np.percentile(f, [1, 5, 25, 50, 75, 95, 99])],
                          sum_neg=float(f[f < 0].sum()), sum_pos=float(f[f > 0].sum()), worst10_share=float(np.sort(f)[:10].sum() / f.sum()))
print("fund per event (unit, CW):", OUTJ["fund_event"])
w = E.sort_values("fund").head(12)
print(w[["sym", "t", "fund", "fund_bh", "min_rate", "iv_min", "n_settle", "raw", "bh"]].assign(t=lambda d: d.t.map(ts)).round(4).to_string())
E["ivc"] = E.iv_min.fillna(8).map(lambda x: "1h" if x <= 1 else ("2-4h" if x <= 4 else "8h"))
g = E.groupby("ivc").agg(n=("fund", "size"), fund_mean=("fund", "mean"), fund_median=("fund", "median"), frac_pay=("fund", lambda s: float((s < 0).mean())),
                         h=("h", "mean"), hnet=("hnet", "mean"))
print(g.round(4).to_string()); OUTJ["by_iv"] = g.reset_index().to_dict(orient="records")
g2 = E.groupby("year").agg(n=("fund", "size"), fund_mean=("fund", "mean"), fund_median=("fund", "median"), frac_pay=("fund", lambda s: float((s < 0).mean())),
                           hnet=("hnet", "mean"), hnet_fund=("hnet", lambda s: float((s + E.loc[s.index, "fund"]).mean())),
                           iv4=("ivc", lambda s: float((s == "2-4h").mean())), iv1=("ivc", lambda s: float((s == "1h").mean())))
print(g2.round(4).to_string()); OUTJ["by_year"] = g2.reset_index().to_dict(orient="records")
print("min single settlement rate paid by shorts (most negative):", E.min_rate.min(), "events with any rate <= -0.5%:", int((E.min_rate <= -0.005).sum()),
      "<= -1%:", int((E.min_rate <= -0.01).sum()), "<= -2%:", int((E.min_rate <= -0.02).sum()))
OUTJ["rate_extremes"] = dict(min_rate=float(E.min_rate.min()), n_le_0_5pct=int((E.min_rate <= -0.005).sum()), n_le_1pct=int((E.min_rate <= -0.01).sum()),
                             n_le_2pct=int((E.min_rate <= -0.02).sum()))
c = np.corrcoef(E.raw, E.fund)[0, 1]
print("corr(raw short ret, funding) %.3f" % c)
q = pd.qcut(E.raw, 5, labels=False)
print(E.groupby(q).agg(raw=("raw", "mean"), fund=("fund", "mean")).round(4).to_string())
OUTJ["corr_raw_fund"] = float(c)
D2 = D.set_index("sym")
fq = D.fill_qv.values
OUTJ["exec"] = dict(fill_qv_q=[float(x) for x in np.percentile(fq, [1, 5, 10, 25, 50])], dec_rng_med=float(D.dec_rng.median()), fill_rng_med=float(D.fill_rng.median()),
                    slip_cost_med=float(0.0007 + 0.02 * D.dec_rng.median()), cost_roundtrip_med=float(E.cost.median()),
                    share_500=float(np.median(50 / fq)), share_5000=float(np.median(500 / fq)), share_5000_p1=float(np.percentile(500 / fq, 99)),
                    fill_trades_q=[float(x) for x in np.percentile(D.fill_trades.dropna(), [1, 5, 50])])
print("exec", OUTJ["exec"])
sim = simulate(P, E.t.values, E.j.values, -np.ones(len(E)), 168)
n = sim["n"]
OUTJ["concurrency"] = dict(max_n=int(n.max()), p99=float(np.percentile(n[n > 0], 99)), frac_n_gt10=float((n > 10).mean()), mean_gexp=float(sim["gexp"][n > 0].mean()),
                           max_gexp=float(sim["gexp"].max()))
print("concurrency", OUTJ["concurrency"])
E2 = E.merge(D[["sym", "dec_rng", "fill_qv"]], on="sym", how="left")
print(E2.groupby("year").agg(dec_rng=("dec_rng", "median"), fill_qv=("fill_qv", "median"), cost=("cost", "median")).round(4).to_string())
json.dump(OUTJ, open(os.path.join(OUT, "rb_fund.json"), "w", encoding="utf-8"), indent=1, ensure_ascii=False, default=str)
