# -*- coding: utf-8 -*-
import json
import sys
try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass
from pathlib import Path

HERE = Path(__file__).resolve().parent


def J(name):
    p = HERE / name
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None


def pct(x):
    return "—" if x is None else "%.1f%%" % (100 * x)


def ci(c):
    return "[%.1f, %.1f]" % (100 * c[0], 100 * c[1])


L = []
e1 = J("e1_null_loo.json")
ss = J("ss_analyze.json") or {}
L.append("## 誤報率")
L.append("| 世界 | 次數 | 通過誤報率 [95% CI] | 邊緣以上誤報率 [95% CI] | 備註 |")
L.append("|---|---|---|---|---|")
if e1:
    r = e1["loo"]["zc"]
    L.append("| 整根翻轉(正式 null,留一法,§10) | %d | %s %s(上界:R4/R5 未算) | %s %s | 命中格:%s |" % (
        r["n"], pct(r["pass_loo_upper"]), ci(r["pass_loo_ci"]), pct(r["marginal_loo"]), ci(r["marginal_loo_ci"]),
        r["marginal_hit_cells"]))
    r = e1["loo"]["zc_se"]
    L.append("| 同上,舊定義 z_c(SE)(參考) | %d | %s %s | %s %s | %s |" % (
        r["n"], pct(r["pass_loo_upper"]), ci(r["pass_loo_ci"]), pct(r["marginal_loo"]), ci(r["marginal_loo_ci"]),
        r["marginal_hit_cells"]))
if "ssnull" in ss:
    s = ss["ssnull"]
    L.append("| 整根翻轉(新種子,完整判定含 R4/R5) | %d | %s %s | %s %s | %s |" % (
        s["n"], pct(s["pass_rate"]), ci(s["pass_ci"]), pct(s["marg_or_better"]), ci(s["marg_or_better_ci"]), s["verdicts"]))
for w in ("W1", "W2", "W3"):
    a = J("w_analyze_%s.json" % w)
    if a:
        f = a["fpr_X_own_null"]
        g = a["fpr_X_official_thresholds"]
        h = a["fpr_f_in_sample"]
        L.append("| %s(自己的翻轉 null 定門檻) | %d | %s %s | %s %s | 翻轉樣本內 通過 %s、邊緣 %s;改用正式門檻:通過 %s、邊緣 %s |" % (
            w, f["n"], pct(f["pass_rate"]), ci(f["pass_ci"]), pct(f["marginal_rate"]), ci(f["marginal_ci"]),
            pct(h["pass_rate"]), pct(h["marginal_rate"]), pct(g["pass_rate"]), pct(g["marginal_rate"])))
L.append("")
L.append("## 檢定力(方向選擇世界:真實振幅 + 植入方向動態;正式 null 精確適用)")
L.append("| 世界 | 次數 | VR(1天) | VR(5天) | 最好格子 z_c 中位 [q10, q90] | δ2%K8 z_c 平均 | δ2%K16 z_c 平均 | δ0.25%K4 z_c 平均 | 判定 通過/邊緣/不成立 |")
L.append("|---|---|---|---|---|---|---|---|---|")
order = sorted([k for k in ss if k.startswith("ou")], key=lambda k: (k.split("_")[0], float(k.split("_")[2]), float(k.split("_")[1])))
order += sorted([k for k in ss if k.startswith("mom_")])
for k in order:
    s = ss[k]
    vr = s.get("vr_mean") or {}
    L.append("| %s | %d | %s | %s | %.2f [%.2f, %.2f] | %+.2f | %+.2f | %+.2f | %d / %d / %d |" % (
        k, s["n"], ("%.3f" % vr["1380"]) if "1380" in vr else "—", ("%.3f" % vr["6900"]) if "6900" in vr else "—",
        s["best_zc_median"], s["best_zc_q"][0], s["best_zc_q"][2], s["cells"]["d2.00%_K8"]["zc_mean"],
        s["cells"]["d2.00%_K16"]["zc_mean"], s["cells"]["d0.25%_K4"]["zc_mean"],
        s["verdicts"]["通過"], s["verdicts"]["邊緣"], s["verdicts"]["不成立"]))
x = J("x_extra.json")
if x:
    L.append("")
    L.append("## 門檻家族試算(x_extra)")
    for fam in ("family_all12", "family_live", "family_coarse_d2"):
        f = x[fam]
        L.append("- %s:格子 %s;z80 %.3f、z95 %.3f(Bonferroni 下限 %.3f);留一法 邊緣 %s %s、通過上界 %s %s" % (
            fam, f["cells"] if len(f["cells"]) < 6 else "12 格", f["z80"], f["z95"], f["bonf_floor"], pct(f["marginal_loo"]),
            ci(f["marginal_ci"]), pct(f["pass_loo_upper"]), ci(f["pass_ci"])))
    L.append("")
    L.append("| 世界 | 12 格家族 通過/邊緣/不成立 | 可能淨正格子家族 | 只 δ2% 家族 |")
    L.append("|---|---|---|---|")
    for k, row in x["ss_by_family"].items():
        L.append("| %s | %s | %s | %s |" % (k, *["%d/%d/%d" % (row[f]["通過"], row[f]["邊緣"], row[f]["不成立"])
                                              for f in ("all12", "live", "coarse_d2")]))
for w in ("W1", "W2", "W3"):
    a = J("w_analyze_%s.json" % w)
    if a:
        L.append("")
        L.append("## %s 成對偏差(X − 自己的翻轉;單位 = 翻轉樣本 sd)" % w)
        L.append("| 格子 | 偏差 | t | 尺標 sd(X)/sd(f) [95%] | 年化拖累 f | 年化拖累 X |")
        L.append("|---|---|---|---|---|---|")
        for nm, c in a["cells"].items():
            L.append("| %s | %+.2f | %+.1f | %.2f [%.2f, %.2f] | %+.1f%% | %+.1f%% |" % (
                nm, c["bias_in_sdF"], c["bias_t"], c["scale_ratio"], c["scale_ci"][0], c["scale_ci"][1],
                100 * c["drag_ann_F"], 100 * c["drag_ann_X"]))
e4 = J("e4_spread.json")
if e4:
    L.append("")
    L.append("## E4 注入(z_c 位移,單位 = 正式 null sd)")
    cells = list(next(iter(e4.values())).keys())
    L.append("| 注入 | " + " | ".join(c.replace("%", "") for c in cells) + " |")
    L.append("|---|" + "---|" * len(cells))
    for k, row in e4.items():
        L.append("| %s | " % k + " | ".join("%+.2f" % row[c]["shift_z"] for c in cells) + " |")
e5 = J("e5_order.json")
if e5:
    L.append("")
    L.append("## E5 盤中順序(1 年合成;年化毛 G 差,單位 = 正式 null 13 年年化 sd)")
    for w, d in e5.items():
        L.append("- %s:near 規則在模糊 K 線猜對 %s;det 規則一致 %s" % (
            w, ", ".join("%.3f" % o["near_correct"] for o in d["order"]),
            all(o["det_h_consistent"] and o["det_l_consistent"] for o in d["order"])))
        L.append("  " + "; ".join("%s A−真 %+.2fσ、B−A %+.2fσ" % (nm.replace("%", ""), c["A_minus_true_in_null13y_sd"],
                                                              c["B_minus_A_in_null13y_sd"]) for nm, c in d["cells"].items()))
print("\n".join(L))
(HERE / "z_tables.md.txt").write_text("\n".join(L), encoding="utf-8")
