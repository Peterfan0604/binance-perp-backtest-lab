# -*- coding: utf-8 -*-
import argparse, json, math, os, statistics, sys
try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
import research_path

MIN_N = 15
Z_CLOSE_ONLY = -1.5
Z_DELIST = -2.0


def load_live_pnl(log_path):
    by_lane = {}
    if not os.path.exists(log_path):
        return by_lane
    for line in open(log_path, encoding="utf-8"):
        try:
            e = json.loads(line)
        except Exception:
            continue
        t = e.get("type")
        if t == "close":
            if e.get("booked") is False:
                continue
            actual = bool(e.get("pnl_actual"))
            pnl = e.get("pnl") if actual else e.get("pnl_est")
        elif t == "settle_backfill":
            actual, pnl = True, e.get("pnl")
        else:
            continue
        lane = e.get("lane")
        notional = float(e.get("notional") or 0.0)
        if lane and pnl is not None:
            by_lane.setdefault(lane, []).append((float(pnl), notional, actual))
    return by_lane


def load_champion_oos(champion_path):
    try:
        obj = json.load(open(champion_path, encoding="utf-8"))
    except Exception:
        return {}
    lanes = obj.get("portfolio", obj if isinstance(obj, list) else [])
    out = {}
    for s in lanes:
        sid = s.get("id")
        oos = s.get("oos", {})
        if sid and isinstance(oos, dict) and oos.get("n"):
            out[sid] = {"ev": float(oos.get("ev", 0)), "sd": float(oos.get("sd", 0)),
                        "n": int(oos["n"]), "total": float(oos.get("total", 0))}
    return out


def _cusum_lower(ratios, ev_oos, sd_oos):
    if sd_oos <= 0 or not ratios:
        return 0.0, False
    k = 0.5 * sd_oos
    h = 5.0 * sd_oos
    s = 0.0
    for x in ratios:
        s = max(0.0, s + (ev_oos - x) - k)
    return s, s > h


def analyze(live_pnl, champion_oos, specs_by_id):
    rows = []
    for lane, samples in sorted(live_pnl.items()):
        pnls = [p for p, _n, _a in samples]
        n = len(pnls)
        n_est = sum(1 for _p, _n, a in samples if not a)
        total = sum(pnls)
        avg = total / n if n else 0.0
        oos = champion_oos.get(lane, {})
        ev_oos = oos.get("ev", 0)
        sd_oos = oos.get("sd", 0)
        n_oos = oos.get("n", 0)

        if n >= 2:
            live_sd = statistics.stdev(pnls)
            live_se = live_sd / math.sqrt(n) if n > 0 else 0
            z_vs_zero = (avg / live_se if live_se > 0
                         else (float("inf") if avg > 0 else float("-inf") if avg < 0 else 0.0))
        else:
            z_vs_zero = None

        ratios = [p / nt for p, nt, _a in samples if nt > 0]
        n_ratio = len(ratios)
        z_vs_oos = None
        cusum_val = 0.0
        cusum_alert = False
        cusum_sigma = None
        if n_ratio >= 2 and sd_oos > 0:
            mean_ratio = sum(ratios) / n_ratio
            se_ratio = sd_oos / math.sqrt(n_ratio)
            z_vs_oos = (mean_ratio - ev_oos) / se_ratio
            cusum_val, cusum_alert = _cusum_lower(ratios, ev_oos, sd_oos)
            cusum_sigma = cusum_val / sd_oos

        primary_z = z_vs_oos if z_vs_oos is not None else z_vs_zero
        primary_n = n_ratio if z_vs_oos is not None else n
        suggestion = None
        if primary_z is not None and primary_n >= MIN_N:
            if primary_z <= Z_DELIST:
                suggestion = "建議下架"
            elif primary_z <= Z_CLOSE_ONLY:
                suggestion = "建議 close_only"
        if cusum_alert and suggestion is None:
            suggestion = "CUSUM劣化警示"

        direction_match = None
        if ev_oos != 0 and n >= 5:
            direction_match = (avg > 0) == (ev_oos > 0)

        rows.append({
            "lane": lane, "n_live": n, "n_ratio": n_ratio, "n_est": n_est,
            "sum_pnl": round(total, 4), "avg_pnl": round(avg, 4),
            "z_vs_zero": round(z_vs_zero, 3) if z_vs_zero is not None else None,
            "z_vs_oos": round(z_vs_oos, 3) if z_vs_oos is not None else None,
            "cusum_sigma": round(cusum_sigma, 2) if cusum_sigma is not None else None,
            "cusum_alert": cusum_alert,
            "oos_ev": ev_oos, "oos_sd": sd_oos, "oos_n": n_oos,
            "direction_match": direction_match, "suggestion": suggestion,
        })
    rows.sort(key=lambda r: (r.get("z_vs_oos") if r.get("z_vs_oos") is not None
                              else r.get("z_vs_zero") or 0))
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", default="real")
    ap.add_argument("--champion", default=None)
    a = ap.parse_args()
    log_path = os.path.join(ROOT, "logs", f"live_{a.mode}_log.jsonl")
    champ_path = a.champion or research_path.research_file("research_out", "stock_portfolio.json")
    live_pnl = load_live_pnl(log_path)
    champion_oos = load_champion_oos(champ_path)
    specs_by_id = {}
    try:
        obj = json.load(open(champ_path, encoding="utf-8"))
        for s in obj.get("portfolio", obj if isinstance(obj, list) else []):
            specs_by_id[s.get("id")] = s
    except Exception:
        pass
    rows = analyze(live_pnl, champion_oos, specs_by_id)
    rep = {"source_log": log_path, "champion": champ_path, "n_lanes": len(rows),
           "thresholds": {"z_close_only": Z_CLOSE_ONLY, "z_delist": Z_DELIST, "min_n": MIN_N},
           "lanes": rows}
    outp = os.path.join(ROOT, "logs", "live_degradation_report.json")
    tmp = outp + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(rep, f, ensure_ascii=False, indent=1)
        f.flush(); os.fsync(f.fileno())
    os.replace(tmp, outp)
    print(f"[degradation] {len(rows)} lanes → {outp}")
    hdr = (f"{'lane':<30}{'n':>4}{'nr':>4}{'est':>4}{'sum':>9}{'avg':>8}"
           f"{'z_oos':>7}{'z_0':>6}{'cusum':>7}{'oos_ev':>8}{'dir?':>5}  suggestion")
    print(hdr)
    print("-" * 106)
    for r in rows:
        z_oos_s = f"{r['z_vs_oos']:+.2f}" if r['z_vs_oos'] is not None else "     —"
        z0_s = f"{r['z_vs_zero']:+.2f}" if r['z_vs_zero'] is not None else "    —"
        cs_s = (f"{r['cusum_sigma']:+.1f}{'!' if r['cusum_alert'] else ' '}"
                if r['cusum_sigma'] is not None else "     —")
        d = ("Y" if r["direction_match"] else "N") if r["direction_match"] is not None else "—"
        sug = r["suggestion"] or ""
        flag = " ◀" if r["suggestion"] else ""
        est_mark = "*" if r["n_est"] else " "
        print(f"{r['lane']:<30}{r['n_live']:>4}{r['n_ratio']:>4}{r['n_est']:>3}{est_mark:1}"
              f"{r['sum_pnl']:>+9.3f}{r['avg_pnl']:>+8.4f}"
              f"{z_oos_s:>7}{z0_s:>6}{cs_s:>7}{r['oos_ev']*100:>+7.3f}%{d:>4}  {sug}{flag}")
    flagged = [r for r in rows if r["suggestion"]]
    if flagged:
        print(f"\n⚠ {len(flagged)} 條 lane 有建議(alert-only,不自動動 champion):")
        for r in flagged:
            z_main = r.get("z_vs_oos") if r.get("z_vs_oos") is not None else r.get("z_vs_zero")
            z_src = "oos" if r.get("z_vs_oos") is not None else "zero"
            cs_info = (f", cusum={r['cusum_sigma']:+.1f}σ{'(!)' if r['cusum_alert'] else ''}"
                       if r.get('cusum_sigma') is not None else "")
            print(f"  {r['lane']}: z_{z_src}={z_main:+.2f}, n={r['n_live']}{cs_info} → {r['suggestion']}")
    else:
        print("\n全部 lane 在統計門檻內(或樣本不足)。")
    return 0


if __name__ == "__main__":
    sys.exit(main())
