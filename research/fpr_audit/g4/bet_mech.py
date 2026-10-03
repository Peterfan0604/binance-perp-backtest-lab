# -*- coding: utf-8 -*-
import os, sys, json
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "ar38"))
from rb_common import *
from rb_lib import l_candidates, keep_entry, prep_fund, FIX, COEF
from rb_events import MIGR
import pandas as pd

set_idle()
OUTD = os.path.dirname(os.path.abspath(__file__))
P = load_panel(big=("op", "hi", "cl", "qv", "retp", "rng"))
prep_fund(P)
T = int(P["T"]); N = int(P["N"]); syms = [str(s) for s in P["syms"]]
op, hi, cl, rng, lh = P["op"], P["hi"], P["cl"], P["rng"], P["lh"]
fk, fr, fiv = P["_fkeys"], P["_frates"], P["_fiv_by_key"]
t_all, j_all, fd_all = l_candidates(P)
k = keep_entry(P, t_all, j_all)
t_all, j_all, fd_all = t_all[k], j_all[k], fd_all[k]
H = 168
print("events", len(t_all))


def fund_at(m, jj):
    key = m * N + jj
    p = int(np.searchsorted(fk, key))
    if p < len(fk) and fk[p] == key:
        return float(fr[p]), float(fiv[p])
    return 0.0, float("nan")


def sim_event(a, jj, stop="A", cap=0.25, exit1h=False, disaster=None):
    b = min(a + H - 1, int(lh[jj]) - 1)
    E0 = float(op[a + 1, jj])
    last_bar = b + 1
    dead_exit = (b + 1 == int(lh[jj]))
    x_prev = 1.0
    fund = 0.0
    incs = []
    reason = "time"
    exit_x = None
    exit_rng = None
    mae = 0.0
    n1h = 0
    for m in range(a + 1, last_bar + 1):
        o = float(op[m, jj]) / E0
        if m >= a + 2:
            if stop == "A" and cap is not None and o - 1.0 >= cap:
                reason, exit_x, exit_rng = "stop", o, float(np.nan_to_num(rng[m - 1, jj]))
                break
            if exit1h and n1h > 0:
                reason, exit_x, exit_rng = "fund1h", o, float(np.nan_to_num(rng[m - 1, jj]))
                break
        h_ = float(hi[m, jj]) / E0
        if np.isfinite(h_):
            mae = max(mae, h_ - 1.0)
        trig = None
        if stop == "B" and cap is not None and np.isfinite(h_) and h_ - 1.0 >= cap:
            trig = max(o, 1.0 + cap)
        if disaster is not None and np.isfinite(h_) and h_ - 1.0 >= disaster:
            tr2 = max(o, 1.0 + disaster)
            trig = tr2 if trig is None else min(trig, tr2)
        if trig is not None:
            incs.append((m, x_prev - trig))
            reason = "stop" if (stop == "B" and cap is not None and trig <= max(o, 1.0 + cap) + 1e-12) else "disaster"
            exit_x, exit_rng = trig, float(np.nan_to_num(rng[m, jj]))
            x_prev = trig
            break
        if m == last_bar and dead_exit:
            x_next = float(cl[m, jj]) / E0
        else:
            x_next = float(op[m + 1, jj]) / E0 if m + 1 < T else float(cl[m, jj]) / E0
        if not np.isfinite(x_next):
            x_next = x_prev
        r_, iv_ = fund_at(m, jj)
        f = x_next * r_
        fund += f
        if np.isfinite(iv_) and iv_ <= 1.0 + 1e-9:
            n1h += 1
        incs.append((m, (x_prev - x_next) + f))
        x_prev = x_next
    if exit_x is None:
        exit_x = x_prev
        xr = min(last_bar + 1, T - 1) if not dead_exit else last_bar
        exit_rng = float(np.nan_to_num(rng[min(last_bar, T - 1), jj]))
    c_in = FIX + COEF * float(np.nan_to_num(rng[a, jj]))
    c_out = (FIX + COEF * exit_rng) * exit_x
    price = 1.0 - exit_x
    net = price + fund - c_in - c_out
    return dict(price=price, fund=fund, cost=c_in + c_out, net=net, reason=reason, exit_x=exit_x, mae=mae,
                held=len(incs), n1h=n1h, incs=incs, c_in=c_in, c_out=c_out)


hrs = pd.to_datetime(H0 + t_all.astype(np.int64) * HOUR, unit="ms", utc=True)
years = hrs.year.values
cls = np.array(["migr" if syms[x] in MIGR else "new" for x in j_all])

VARIANTS = {
    "BH 不停損": dict(stop=None, cap=None),
    "A 開盤檢查 25%": dict(stop="A", cap=0.25),
    "A 開盤檢查 50%": dict(stop="A", cap=0.50),
    "B 盤中觸發 25%": dict(stop="B", cap=0.25),
    "B 盤中觸發 50%": dict(stop="B", cap=0.50),
    "A25 + 1h 出場": dict(stop="A", cap=0.25, exit1h=True),
    "B25 + 1h 出場": dict(stop="B", cap=0.25, exit1h=True),
    "A25 + 保險 100%": dict(stop="A", cap=0.25, disaster=1.0),
    "A25 + 1h + 保險 100%": dict(stop="A", cap=0.25, exit1h=True, disaster=1.0),
}

def portfolio(evs, s=0.05, kmax=None, sel=None):
    idx = np.arange(len(evs)) if sel is None else np.nonzero(sel)[0]
    order = idx[np.argsort(t_all[idx], kind="stable")]
    start = int(t_all[order[0]]) + 1
    skipped = 0
    taken = []
    ev_by_entry = {}
    for i in order:
        ev_by_entry.setdefault(int(t_all[i]) + 1, []).append(i)
    eq_path = np.ones(T + 2)
    level = 1.0
    active = []
    hourly = np.zeros(T + 2)
    for h in range(start, T):
        for i in ev_by_entry.get(h, []):
            active = [x for x in active if x[0] >= h]
            if kmax is not None and len(active) >= kmax:
                skipped += 1
                continue
            e = evs[i]
            size = s * level
            hourly[h] -= size * e["c_in"]
            for (m, v) in e["incs"]:
                hourly[m] += size * v
            last_m = e["incs"][-1][0] if e["incs"] else h
            hourly[last_m] -= size * e["c_out"]
            active.append([last_m, size])
            taken.append(i)
        level += hourly[h]
        eq_path[h] = level
    eqs = eq_path[start:T]
    return eqs, skipped, taken


def pstats(eqs, start_h):
    r = np.diff(eqs) / eqs[:-1]
    ann = (eqs[-1] / eqs[0]) ** (ANN / len(eqs)) - 1.0
    pk = np.maximum.accumulate(eqs)
    dd = float(np.max(1.0 - eqs / pk))
    sh = float(r.mean() / r.std(ddof=1) * np.sqrt(ANN)) if r.std() > 0 else 0.0
    t_ = nw_t(r, 168)
    return dict(cagr=float(ann), maxdd=dd, sharpe=sh, t=t_, end=float(eqs[-1]))


def main():
    rows = []
    EVS = {}
    for vname, kw in VARIANTS.items():
        evs = [sim_event(int(a), int(jj), **kw) for a, jj in zip(t_all, j_all)]
        EVS[vname] = evs
        for i, e in enumerate(evs):
            rows.append(dict(variant=vname, i=i, sym=syms[j_all[i]], t=int(t_all[i]), year=int(years[i]), cls=cls[i],
                             price=e["price"], fund=e["fund"], cost=e["cost"], net=e["net"], reason=e["reason"],
                             exit_x=e["exit_x"], mae=e["mae"], held=e["held"], n1h=e["n1h"]))
    D = pd.DataFrame(rows)
    D.to_csv(os.path.join(OUTD, "bet_events.csv"), index=False)


    OUTJ = {"n_events": int(len(t_all)), "per_year_events": {int(y): int((years == y).sum()) for y in np.unique(years)},
            "n_migr": int((cls == "migr").sum())}
    summ = []
    for vname in VARIANTS:
        d = D[D.variant == vname]
        for per, m in (("全部", np.ones(len(d), bool)), ("2020~24", d.year.values <= 2024), ("2025~26", d.year.values >= 2025),
                       ("2025", d.year.values == 2025), ("2026", d.year.values == 2026), ("排除換幣", d.cls.values == "new")):
            x = d[m]
            if not len(x):
                continue
            summ.append(dict(variant=vname, period=per, n=len(x), mean_net=x.net.mean(), median_net=x.net.median(), sd_net=x.net.std(ddof=1),
                             t_event=x.net.mean() / (x.net.std(ddof=1) / np.sqrt(len(x))), win=(x.net > 0).mean(),
                             mean_price=x.price.mean(), mean_fund=x.fund.mean(), mean_cost=x.cost.mean(),
                             stop_rate=(x.reason == "stop").mean(), fund1h_rate=(x.reason == "fund1h").mean(), disaster_rate=(x.reason == "disaster").mean(),
                             worst=x.net.min(), best=x.net.max(), p05=x.net.quantile(0.05), p95=x.net.quantile(0.95),
                             any1h=(x.n1h > 0).mean()))
    S = pd.DataFrame(summ)
    S.to_csv(os.path.join(OUTD, "bet_summary.csv"), index=False)
    pd.set_option("display.width", 250)
    print(S[["variant", "period", "n", "mean_net", "median_net", "t_event", "win", "mean_price", "mean_fund", "mean_cost", "stop_rate", "fund1h_rate", "worst"]].round(4).to_string())
    OUTJ["event_summary"] = S.to_dict(orient="records")

    port = []
    for vname in ("BH 不停損", "A 開盤檢查 25%", "B 盤中觸發 25%", "A25 + 1h 出場", "B25 + 1h 出場", "A25 + 1h + 保險 100%"):
        for s in (0.05, 0.10):
            for kmax in (None, 6, 10):
                for per, sel in (("全部", None), ("2025~26", years >= 2025)):
                    eqs, skipped, taken = portfolio(EVS[vname], s=s, kmax=kmax, sel=sel)
                    st_ = pstats(eqs, 0)
                    port.append(dict(variant=vname, size=s, kmax=kmax if kmax else 0, period=per, skipped=skipped, taken=len(taken), **st_))
    PT = pd.DataFrame(port)
    PT.to_csv(os.path.join(OUTD, "bet_portfolio.csv"), index=False)
    print(PT.round(4).to_string())
    OUTJ["portfolio"] = PT.to_dict(orient="records")

    evs = EVS["A25 + 1h 出場"]
    occ = np.zeros(T + 2, int)
    for i, e in enumerate(evs):
        if e["incs"]:
            occ[int(t_all[i]) + 1: e["incs"][-1][0] + 1] += 1
    for per, (lo_, hi_) in (("全部", (0, T)), ("2025~26", (int((pd.Timestamp("2025-01-01", tz="UTC").value // 10**6 - H0) // HOUR), T))):
        o = occ[lo_:hi_]
        o = o[o > 0] if (o > 0).any() else o
        OUTJ["occupancy_" + per] = dict(mean_when_any=float(o.mean()), p95=float(np.percentile(o, 95)), max=int(o.max()))
    print("occupancy", {k_: v for k_, v in OUTJ.items() if k_.startswith("occupancy")})

    json.dump(OUTJ, open(os.path.join(OUTD, "bet_mech.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1, default=float)
    print("done")


if __name__ == "__main__":
    main()
