# -*- coding: utf-8 -*-
import os, re, json
from rb_common import *
from rb_lib import *
import pandas as pd

set_idle()
P = load_panel()
T = int(P["T"]); N = int(P["N"]); syms = [str(s) for s in P["syms"]]
ev = pd.read_csv(os.path.join(OUT, "rb_L_events_H168.csv"))
fh, lh = P["fh"], P["lh"]
op, hi, cl, qv, rg = P["op"], P["hi"], P["cl"], P["qv"], P["rng"]
onb = P["onboard"]


def fname(sym):
    return sym if re.fullmatch(r"[A-Za-z0-9_]+", sym) else "hex_" + sym.encode("utf-8").hex()


rows = []
for _, e in ev.iterrows():
    j = int(e.j); a = int(e.t0); r0 = int(e.dec)
    df = pd.read_csv(os.path.join(KDIR, fname(syms[j]) + ".csv")).sort_values("open_time")
    first_row_ms = int(df.open_time.iloc[0])
    pre_zero = int(((df.open_time < H0 + a * HOUR) & (df.volume <= 0)).sum())
    pre_any = int((df.open_time < H0 + a * HOUR).sum())
    sub = df[(df.open_time >= H0 + a * HOUR) & (df.open_time < H0 + (a + 200) * HOUR)].reset_index(drop=True)
    tr = sub.trades.values
    ob = int(onb[j])
    ob_h = (ob - H0) / HOUR if ob > 0 else np.nan
    o0 = float(op[a, j]); c23 = float(cl[a + 23, j]); c24 = float(cl[a + 24, j])
    oent = float(op[r0 + 1, j])
    xr = int(e.exit_row) + 1
    if xr + 1 <= lh[j]:
        oex = float(op[xr + 1, j]) if xr + 1 < T else np.nan
    else:
        oex = float(cl[lh[j], j])
    hmax = float(np.nanmax(hi[r0 + 1:min(xr + 1, lh[j] + 1), j]))
    lmin_close = float(np.nanmin(cl[r0 + 1:min(xr + 1, lh[j] + 1), j]))
    rows.append(dict(sym=syms[j], j=j, list_time=ts(a), onboard=(ts(int(round(ob_h))) if np.isfinite(ob_h) else ""), list_minus_onboard_h=(a - ob_h) if np.isfinite(ob_h) else np.nan,
                     csv_first=ts((first_row_ms - H0) // HOUR) if first_row_ms >= H0 else str(pd.to_datetime(first_row_ms, unit="ms"))[:16],
                     pre_rows=pre_any, pre_zero=pre_zero,
                     o_t0=o0, h_t0=float(hi[a, j]), firstbar_rng=float(rg[a, j]), firstday_ret=c23 / o0 - 1, day1_close_to_dec=c24 / o0 - 1,
                     fd_qv=float(np.nansum(qv[a:a + 24, j])), dec_qv=float(qv[r0, j]), fill_qv=float(qv[r0 + 1, j]), dec_rng=float(rg[r0, j]), fill_rng=float(rg[r0 + 1, j]),
                     fill_trades=float(tr[25]) if len(tr) > 25 else np.nan, dec_trades=float(tr[24]) if len(tr) > 24 else np.nan,
                     zero_bars_first8d=int((sub.volume.values[:193] <= 0).sum()),
                     entry_px=oent, exit_px=oex, bh_ret_short=-(oex / oent - 1), cw_sum_short=-float(np.nansum(P["retp"][r0 + 1:xr + 1, j])),
                     mae_high=hmax / oent - 1, min_close=lmin_close / oent - 1, dead=bool(e.dead), status=str(P["status"][j])))
D = pd.DataFrame(rows)
D.to_csv(os.path.join(OUT, "rb_L_data.csv"), index=False)
print("events", len(D))
print("onboard available:", D.onboard.ne("").sum())
x = D.list_minus_onboard_h.dropna()
print("list - onboard (h): quantiles", x.quantile([0, .01, .05, .5, .95, .99, 1]).round(2).to_dict())
print("|diff| > 1h:", int((x.abs() > 1).sum()), " > 24h:", int((x.abs() > 24).sum()))
print(D.loc[D.list_minus_onboard_h.abs() > 1, ["sym", "list_time", "onboard", "list_minus_onboard_h", "pre_rows", "pre_zero", "fd_qv"]].to_string())
print("pre rows (csv rows before first volume):", int((D.pre_rows > 0).sum()), "events; pre_zero", int((D.pre_zero > 0).sum()))
print(D.loc[D.pre_rows > 0, ["sym", "list_time", "csv_first", "pre_rows", "pre_zero"]].head(30).to_string())
print("zero bars in first 8 days:", D.zero_bars_first8d.describe().to_dict())
print("first-bar range quantiles", D.firstbar_rng.quantile([.5, .9, .99, 1]).round(3).to_dict())
print("first-day return quantiles", D.firstday_ret.quantile([0, .01, .05, .25, .5, .75, .95, .99, 1]).round(3).to_dict())
print("fill bar qvol (USDT) quantiles", D.fill_qv.quantile([0, .01, .05, .1, .25, .5, .75, .9]).round(0).to_dict())
print("fill bar trades quantiles", D.fill_trades.quantile([0, .01, .05, .1, .5]).round(0).to_dict())
print("dec bar range quantiles", D.dec_rng.quantile([.1, .25, .5, .75, .9, .99, 1]).round(4).to_dict())
print("fill bar range quantiles", D.fill_rng.quantile([.1, .25, .5, .75, .9, .99, 1]).round(4).to_dict())
print("BH short ret: mean %.4f median %.4f; CW sum short mean %.4f median %.4f" % (D.bh_ret_short.mean(), D.bh_ret_short.median(), D.cw_sum_short.mean(), D.cw_sum_short.median()))
print("MAE(high) quantiles", D.mae_high.quantile([.5, .75, .9, .95, .99, 1]).round(3).to_dict())
print("status counts", D.status.value_counts().to_dict())
