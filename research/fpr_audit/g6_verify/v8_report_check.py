# -*- coding: utf-8 -*-
import json
import re
from pathlib import Path

HERE = Path(__file__).resolve().parent
RS = json.loads((HERE / "orig" / "results.json").read_text(encoding="utf-8"))
MD = (HERE / "orig" / "report.md").read_text(encoding="utf-8").splitlines()
cells = {c["cell"]: c for c in RS["cells"]}


def num(s):
    s = s.strip().replace("%", "")
    return float(s)


def ok_round(shown, value, nd, scale=1.0):
    v = value * scale
    return abs(shown - v) <= 0.5 * 10 ** (-nd) + 1e-9


checks = []
main_cols = [("z", 2, 1), ("z_c_se", 2, 1), ("z_raw", 2, 1), ("null_drag", 1, 100), ("null_sd_ann", 1, 100),
             ("ann_gross", 1, 100), ("ann_gross_adj", 1, 100), ("ann_net", 1, 100), ("cost_per_year", 1, 100),
             ("mdd_net", 1, 100), ("ep_per_month", 1, 1), ("half1_G_adj", 1, 100), ("half2_G_adj", 1, 100),
             ("recent_z_c", 2, 1), ("perps/CLUSDT/z_c", 2, 1), ("trim_G_adj", 1, 100), ("orderB_net", 1, 100),
             ("stress_net", 1, 100)]
perp_cols = [("perps/CLUSDT/z", 2, 1), ("perps/CLUSDT/z_c", 2, 1), ("perps/CLUSDT/ann_gross", 1, 100),
             ("perps/CLUSDT/ann_net", 1, 100), ("perps/CLUSDT/ann_fund", 1, 100), ("perps/CLUSDT/ep_per_week", 1, 1),
             ("perps/BZUSDT/z", 2, 1), ("perps/BZUSDT/ann_net", 1, 100)]


def get(c, path):
    x = c
    for p in path.split("/"):
        x = x[p]
    return x


section = "main"
for line in MD:
    if line.startswith("## 幣安永續"):
        section = "perp"
    if not line.startswith("| d"):
        continue
    parts = [p.strip() for p in line.strip().strip("|").split("|")]
    nm = parts[0]
    c = cells[nm]
    if section == "main":
        vals = parts[2:2 + len(main_cols)]
        for (key, nd, sc), s in zip(main_cols, vals):
            checks.append((section, nm, key, s, get(c, key), ok_round(num(s), get(c, key), nd, sc)))
        checks.append((section, nm, "role", parts[1], c["role"], parts[1] == c["role"]))
        checks.append((section, nm, "verdict", parts[-1], c["verdict"], parts[-1] == c["verdict"]))
    else:
        vals = parts[1:1 + len(perp_cols)]
        for (key, nd, sc), s in zip(perp_cols, vals):
            checks.append((section, nm, key, s, get(c, key), ok_round(num(s), get(c, key), nd, sc)))
head = "\n".join(MD[:12])
th = RS["thresholds"]
m = re.search(r"邊緣 z_c ≥ ([\d.]+)、通過 z_c ≥ ([\d.]+)\(Bonferroni 下限 ([\d.]+)\)", head)
checks.append(("head", "-", "z80", m.group(1), th["z80"], ok_round(float(m.group(1)), th["z80"], 2)))
checks.append(("head", "-", "z95", m.group(2), th["z95"], ok_round(float(m.group(2)), th["z95"], 2)))
checks.append(("head", "-", "z_bonf", m.group(3), th["z_bonf"], ok_round(float(m.group(3)), th["z_bonf"], 2)))
m = re.search(r"誤報率:邊緣 \+([\d.]+)%、通過 ≤ \+([\d.]+)%", head)
checks.append(("head", "-", "fpr_marginal", m.group(1), th["fpr_marginal"], ok_round(float(m.group(1)), th["fpr_marginal"], 1, 100)))
checks.append(("head", "-", "fpr_pass_upper", m.group(2), th["fpr_pass_upper"], ok_round(float(m.group(2)), th["fpr_pass_upper"], 1, 100)))
m = re.search(r"\((\d+) 根、(\d+) 個月、換約窗口 (\d+) 個\)", head)
checks.append(("head", "-", "bars", m.group(1), RS["hd"]["bars"], int(m.group(1)) == RS["hd"]["bars"]))
checks.append(("head", "-", "months", m.group(2), RS["hd"]["months"], int(m.group(2)) == RS["hd"]["months"]))
checks.append(("head", "-", "roll_windows", m.group(3), RS["hd"]["roll_windows"], int(m.group(3)) == RS["hd"]["roll_windows"]))
m = re.search(r"無優勢世界 (\d+) 次", head)
checks.append(("head", "-", "n_null", m.group(1), th["n_null"], int(m.group(1)) == th["n_null"]))
checks.append(("head", "-", "family", "、".join(th["family"]), th["family"], all(f in head for f in th["family"])))
checks.append(("head", "-", "overall", RS["overall"], RS["overall"], ("**整體判定:%s**" % RS["overall"]) in "\n".join(MD)))
checks.append(("head", "-", "prereg_sha12", RS["prereg_sha256"][:12], RS["prereg_sha256"], RS["prereg_sha256"][:12] in head))
bad = [c for c in checks if not c[-1]]
out = dict(n_checked=len(checks), n_bad=len(bad), bad=bad,
           n_numeric=sum(1 for c in checks if c[2] not in ("role", "verdict", "family", "overall", "prereg_sha12")),
           n_perp_table=sum(1 for c in checks if c[0] == "perp"),
           sample=[c for c in checks if (c[1] in ("d2.00%_K8", "d2.00%_K16"))][:60])
(HERE / "v8_report_check.json").write_text(json.dumps(out, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
print("檢查 %d 項(數字 %d、永續表 %d),不一致 %d" % (out["n_checked"], out["n_numeric"], out["n_perp_table"], out["n_bad"]))
for c in bad:
    print("  不一致:", c)
