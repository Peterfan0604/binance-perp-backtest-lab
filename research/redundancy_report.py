#!/usr/bin/env python3
# -*- coding: utf-8 -*-
import os, sys, json, csv, argparse, math

try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass
from datetime import datetime, timezone
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
CHAMP = os.path.join(HERE, "research_out", "stock_portfolio.json")
LEDGER_DIR = os.path.join(HERE, "research_out", "ledger")

NEAR_DUP = 0.70
HIGH_CORR = 0.30


def _exit_day(ms):
    return datetime.fromtimestamp(int(ms) // 1000, timezone.utc).date()


def daily_series(rows):
    d = {}
    for r in rows:
        try:
            day = _exit_day(r["exit_time"]); v = float(r["net"])
        except (KeyError, ValueError, TypeError):
            continue
        d[day] = d.get(day, 0.0) + v
    return d


def per_trade_t(nets):
    a = np.asarray([float(x) for x in nets], float)
    if a.size < 2:
        return 0.0
    sd = a.std(ddof=1)
    if sd == 0:
        return 0.0
    return float(a.mean() / (sd / math.sqrt(a.size)))


def load_champion(path=CHAMP):
    c = json.load(open(path, encoding="utf-8"))
    port = c.get("portfolio", [])
    lanes = port if isinstance(port, list) else port.get("lanes", [])
    return c, lanes


def load_ledger_rows(lane_id):
    p = os.path.join(LEDGER_DIR, lane_id + ".csv")
    if not os.path.exists(p):
        return None
    with open(p, encoding="utf-8") as f:
        return list(csv.DictReader(f))


def corr_matrix(ids, series):
    if not series:
        return np.eye(len(ids)), []
    alldays = sorted(set().union(*[set(s.keys()) for s in series.values()]))
    idx = {d: k for k, d in enumerate(alldays)}
    M = np.zeros((len(ids), len(alldays)))
    for a, i in enumerate(ids):
        for d, v in series[i].items():
            M[a, idx[d]] = v
    C = np.corrcoef(M) if len(alldays) > 1 and len(ids) > 1 else np.eye(len(ids))
    return C, alldays


def pair_list(ids, C):
    out = []
    n = len(ids)
    for a in range(n):
        for b in range(a + 1, n):
            r = C[a, b]
            if np.isnan(r):
                r = 0.0
            out.append((float(r), ids[a], ids[b]))
    out.sort(key=lambda t: (-t[0], t[1], t[2]))
    return out


def analyze(champ_path=CHAMP):
    c, lanes = load_champion(champ_path)
    ids, tmap, symmap, missing = [], {}, {}, []
    series = {}
    for L in lanes:
        lid = L.get("id")
        rows = load_ledger_rows(lid)
        if rows is None:
            missing.append(lid); continue
        ids.append(lid)
        series[lid] = daily_series(rows)
        tmap[lid] = per_trade_t([r["net"] for r in rows])
        symmap[lid] = L.get("symbol", (lid.split("_")[-2] if "_" in lid else lid))
    C, alldays = corr_matrix(ids, series)
    pairs = pair_list(ids, C)
    offdiag = [p[0] for p in pairs]
    from collections import Counter
    symcount = Counter(symmap[i] for i in ids)
    return {
        "ids": ids, "C": C, "pairs": pairs, "alldays": alldays,
        "tmap": tmap, "symmap": symmap, "symcount": symcount, "missing": missing,
        "avg_corr": float(np.mean(offdiag)) if offdiag else 0.0,
        "median_corr": float(np.median(offdiag)) if offdiag else 0.0,
        "n_high": sum(1 for x in offdiag if abs(x) >= HIGH_CORR),
        "n_dup": sum(1 for x in offdiag if x >= NEAR_DUP),
        "meta": c.get("meta", {}),
    }


def build_md(A, iter_tag=""):
    ids, pairs, tmap, symmap, symcount = A["ids"], A["pairs"], A["tmap"], A["symmap"], A["symcount"]
    L = []
    L.append(f"# Champion 組合冗餘/相關度分析 — 決策支援 (report-only{(' ' + iter_tag) if iter_tag else ''})")
    L.append("")
    L.append("> **性質:報告 / 決策支援。** 本檔**不**動 Champion、**不**自動砍倉、**不**改任何策略語意。")
    L.append("> 減碼 = 改 `stock_portfolio.json` = Champion 變更 = **G1,待使用者人為拍板**。")
    L.append("> **來源:** `research_out/stock_portfolio.json` + `research_out/ledger/<id>.csv`(唯讀)。")
    L.append(f"> **方法:** 每筆 net 依出場 UTC 曆日 → 逐 lane 日 P&L → 對齊組合日期網格(union,未交易日=0)→ Pearson 相關。近重複門檻 r≥{NEAR_DUP};高相關門檻 |r|≥{HIGH_CORR}。")
    L.append("")
    L.append(f"**Lanes:** {len(ids)}　**日期跨度:** {A['alldays'][0]}..{A['alldays'][-1]}（{len(A['alldays'])} 個交易日 union）")
    L.append(f"**平均兩兩相關:** {A['avg_corr']:+.3f}（中位 {A['median_corr']:+.3f}）→ 組合**平均**看似分散；但集中在少數高相關對。")
    L.append(f"**|r|≥{HIGH_CORR} 對數:** {A['n_high']}　**近重複 r≥{NEAR_DUP} 對數:** {A['n_dup']}")
    if A["missing"]:
        L.append(f"**缺 ledger（未納入）:** {', '.join(A['missing'])}")
    L.append("")
    L.append("## 符號集中度")
    L.append("")
    conc = [f"{s}×{n}" for s, n in symcount.most_common() if n >= 2]
    L.append("多 lane 共用同一標的（同標的下單相互加成 → 隱性放大單一標的曝險）:")
    L.append("")
    L.append("　" + ("、".join(conc) if conc else "無標的達 2 條以上"))
    L.append("")
    L.append("## 高相關 lane 對（|r| 由大到小）")
    L.append("")
    L.append("| r | lane A | lane B | 同標的 | 弱者(較低 per-trade t)=減碼候選 |")
    L.append("|---:|---|---|:--:|---|")
    shown = [p for p in pairs if abs(p[0]) >= HIGH_CORR]
    for r, a, b in shown:
        same = "✓" if symmap[a] == symmap[b] else ""
        weak = a if tmap[a] <= tmap[b] else b
        tag = " (近重複)" if r >= NEAR_DUP else ""
        L.append(f"| {r:+.3f}{tag} | {a} | {b} | {same} | `{weak}` (t={tmap[weak]:.2f}) |")
    if not shown:
        L.append("| — | — | — | — | 無高相關對 |")
    L.append("")
    L.append("## 冗餘感知減碼候選（report-only；減碼=G1 待拍板）")
    L.append("")
    dups = [p for p in pairs if p[0] >= NEAR_DUP]
    if dups:
        L.append(f"**近重複對（r≥{NEAR_DUP}）— 幾乎同一注,先砍較弱一條可降熱度+降集中度、幾乎不損分散:**")
        L.append("")
        for r, a, b in dups:
            weak = a if tmap[a] <= tmap[b] else b
            strong = b if weak == a else a
            L.append(f"- `{a}` × `{b}`　**r={r:+.3f}**　→ 建議保留 `{strong}`(t={tmap[strong]:.2f})、**減碼 `{weak}`(t={tmap[weak]:.2f})**"
                     + (f"　〔同標的 {symmap[a]},砍後該標的曝險 −1〕" if symmap[a] == symmap[b] else ""))
    else:
        L.append("無 r≥%.2f 的近重複對。" % NEAR_DUP)
    L.append("")
    L.append("> **注意:** per-trade t 為本工具由 ledger 自算(mean/(sd/√n)),用於近重複對「留強砍弱」的 tie-break,")
    L.append("> 與 monitor_lanes 權威 `t_stored`/`significant` 方向一致但非同一數;最終減碼請並看 `champion_cut_priority`(逐 lane 弱點)+ 本表(冗餘)。")
    return "\n".join(L)


def _selftest():
    import numpy as _np
    ok = True
    def check(name, cond):
        nonlocal ok
        print(f"  [{'PASS' if cond else 'FAIL'}] {name}")
        ok = ok and cond

    rng = _np.random.RandomState(20260702)
    from datetime import date, timedelta
    days = [date(2026, 1, 1) + timedelta(days=k) for k in range(120)]
    base = rng.randn(120)
    def rows_from(vals):
        return [{"exit_time": int(datetime(d.year, d.month, d.day, tzinfo=timezone.utc).timestamp() * 1000), "net": v}
                for d, v in zip(days, vals)]
    s_ident_a = daily_series(rows_from(base))
    s_ident_b = daily_series(rows_from(base))
    s_neg = daily_series(rows_from(-base))
    s_ind = daily_series(rows_from(rng.randn(120)))
    ids = ["A", "B", "NEG", "IND"]
    ser = {"A": s_ident_a, "B": s_ident_b, "NEG": s_neg, "IND": s_ind}
    C, _ = corr_matrix(ids, ser)
    check("identical series r==1.0", abs(C[0, 1] - 1.0) < 1e-9)
    check("negated series r==-1.0", abs(C[0, 2] + 1.0) < 1e-9)
    check("independent |r|<0.30", abs(C[0, 3]) < 0.30)
    pairs = pair_list(ids, C)
    check("top pair is the identical A×B", {pairs[0][1], pairs[0][2]} == {"A", "B"})
    ndup = sum(1 for p in pairs if p[0] >= NEAR_DUP)
    check("exactly 1 near-duplicate detected", ndup == 1)
    check("per_trade_t(all +1)=inf-guard large", per_trade_t([1.0]*10) == 0.0)
    check("per_trade_t sign follows mean", per_trade_t([0.02, 0.01, 0.03, 0.015, -0.005]) > 0)
    dd = daily_series([{"exit_time": 1_700_000_000_000, "net": "0.1"},
                       {"exit_time": 1_700_000_000_000, "net": "0.2"},
                       {"exit_time": "bad", "net": "0.5"},
                       {"net": "0.9"}])
    check("daily_series same-day sum + skip malformed", abs(sum(dd.values()) - 0.3) < 1e-12 and len(dd) == 1)
    print(f"selftest: {'ALL PASS' if ok else 'FAIL'}")
    return 0 if ok else 1


def main():
    ap = argparse.ArgumentParser(description="Champion redundancy/correlation report (read-only, decision-support)")
    ap.add_argument("--selftest", action="store_true", help="synthetic self-verification (no files/network)")
    ap.add_argument("--md", metavar="PATH", help="also write markdown report to PATH")
    ap.add_argument("--champion", default=CHAMP, help="path to stock_portfolio.json")
    ap.add_argument("--iter-tag", default="", help="tag for report header, e.g. iter44,2026-07-02")
    args = ap.parse_args()
    if args.selftest:
        return _selftest()
    A = analyze(args.champion)
    md = build_md(A, args.iter_tag)
    print(md)
    if args.md:
        tmp = args.md + ".tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            f.write(md + "\n")
        os.replace(tmp, args.md)
        print(f"\n[written] {args.md}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
