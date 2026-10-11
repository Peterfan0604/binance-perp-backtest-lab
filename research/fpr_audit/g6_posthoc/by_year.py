# -*- coding: utf-8 -*-
import sys, json, os
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(HERE))
os.environ.setdefault("OMP_NUM_THREADS", "1")
import grid_lab as GL

cells = [(0.02, 8), (0.02, 16), (0.01, 8), (0.005, 16)]
hd = GL.load_hd_wti()
wins, _ = GL.roll_windows_wti(hd)
W = GL.windows_to_bars(hd["t"], wins)
r = GL.run_series(hd, cells=cells, windows=W)
keys = np.asarray(r["keys"])
years = keys // 100
nf = json.loads((HERE / "research_out" / "grid_lab" / "null_maxz.json").read_text(encoding="utf-8"))
th = GL.null_thresholds({int(k): v for k, v in nf["reps"].items()})
mk = GL.month_key(hd["t"])
yb = mk // 100
px = {}
for y in sorted(set(yb.tolist())):
    m = yb == y
    c = hd["c"][m]
    px[int(y)] = dict(first=float(c[0]), last=float(c[-1]), lo=float(hd["l"][m].min()), hi=float(hd["h"][m].max()),
                      chg=float(c[-1] / c[0] - 1))
out = dict(note="事後診斷,不是登記的閘;λ = 1、簡單加總;拖累 = 無優勢世界平均年化毛 G", cells={}, wti=px)
for d, k in cells:
    nm = GL.cell_name(d, k)
    s = r["cells"]["main"][nm]
    N = GL.net_of(s)
    rows = {}
    for y in sorted(set(years.tolist())):
        m = years == y
        rows[int(y)] = dict(gross=float(s["G"][m].sum()), net=float(N[m].sum()), episodes=float(s["n_ep"][m].sum()),
                            months=int(m.sum()))
    cum = np.cumsum(N)
    out["cells"][nm] = dict(drag_per_year=th["mu"][nm]["mean_G"] * 12, by_year=rows,
                            total_net=float(N.sum()), worst_cum=float(cum.min()), end_cum=float(cum[-1]))
(Path(__file__).parent / "by_year.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
L = ["# G6 事後診斷:逐年(不是登記的閘;λ = 1、簡單加總)", ""]
hdr = "| 年 | WTI 年初→年末 | 年內高低 | " + " | ".join("%s 毛 / 淨 / 輪" % GL.cell_name(d, k) for d, k in cells) + " |"
L += [hdr, "|" + "---|" * (3 + len(cells))]
for y in sorted(px):
    p = px[y]
    cols = []
    for d, k in cells:
        nm = GL.cell_name(d, k)
        q = out["cells"][nm]["by_year"].get(y)
        cols.append("%+.1f%% / %+.1f%% / %.1f" % (q["gross"] * 100, q["net"] * 100, q["episodes"]) if q else "—")
    L.append("| %d | %.1f → %.1f(%+.0f%%) | %.1f ~ %.1f | %s |" % (y, p["first"], p["last"], p["chg"] * 100, p["lo"], p["hi"],
                                                              " | ".join(cols)))
L.append("")
for d, k in cells:
    nm = GL.cell_name(d, k)
    c = out["cells"][nm]
    L.append("- %s:無優勢拖累 %+.1f%%/年;13 年淨合計 %+.0f%%(λ = 1);累積最低 %+.0f%%" %
             (nm, c["drag_per_year"] * 100, c["total_net"] * 100, c["worst_cum"] * 100))
(Path(__file__).parent / "by_year.md").write_text("\n".join(L) + "\n", encoding="utf-8")
print("\n".join(L))
