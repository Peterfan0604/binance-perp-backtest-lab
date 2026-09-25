#!/usr/bin/env python3
# -*- coding: utf-8 -*-
import contextlib
import importlib
import io
import json
import math
import os
import shutil
import sys
import tempfile

try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass

BASE = os.path.dirname(os.path.abspath(__file__))
if BASE not in sys.path:
    sys.path.insert(0, BASE)

import gen_research_lanes as grl

RESULTS = []


def check(name, cond, detail=""):
    cond = bool(cond)
    RESULTS.append((name, cond))
    print(f"  {'PASS' if cond else '*** FAIL ***'} {name}" + (f"  ← {detail}" if (detail and not cond) else ""))
    return cond


def _row(symbol="AAAUSDT", interval="1h", strategy="rsi2", status="VALID", reasons=(),
         n=30, t=2.5, robust=0.5, ev_lcb=0.003, total=0.3, oos_none=False, **extra):
    r = dict(symbol=symbol, interval=interval, strategy=strategy, family="mean_reversion",
             params={"rsi_n": 2, "atr_mult": 2.0, "rr": 1.5},
             exit={"exit_mode": "fixed", "be_trigger": 0.0, "trail_k": 0.0},
             robust=robust, validation_status=status, rejection_reasons=list(reasons),
             note="", train={}, insample_=None,
             oos=None if oos_none else dict(n=n, wr=0.55, ev=0.005, tstat=t, total=total,
                                             maxdd=0.05, ev_lcb=ev_lcb, ci_excludes_zero=True))
    r.update(extra)
    return r


def _filt(rows, sort_by="ev_lcb", preset="strict", **over):
    kw = dict(grl.PRESETS[preset])
    kw.update(over)
    return grl.filter_and_sort(rows, sort_by=sort_by, **kw)


def _ids(rows):
    return [r["symbol"] for r in rows]


def test_defaults():
    print("── A. strict 預設值與 CLI 預設 ──")
    check("PRESETS.strict = t≥2.0 n≥20 robust≥0.3 ev_lcb>0",
          grl.PRESETS["strict"] == dict(min_oos_n=20, min_tstat=2.0, min_robust=0.3,
                                        ev_lcb_positive=True, min_wr=0.0, max_mdd=1.0),
          repr(grl.PRESETS["strict"]))
    check("moderate / loose 仍保留（顯式可選）", {"moderate", "loose"} <= set(grl.PRESETS))
    a = grl.build_parser().parse_args([])
    check("--preset 預設 strict", a.preset == "strict", a.preset)
    check("--sort 預設 ev_lcb", a.sort_by == "ev_lcb", a.sort_by)
    check("--min-trades 預設 20", a.min_trades == 20, a.min_trades)
    check("--min-days 預設 14", a.min_days == 14.0, a.min_days)
    check("--allow-fail 預設 False", a.allow_fail is False)
    check("--risk-pct 預設 None（paper 0.0025 / live 0.01 於執行期決定）",
          a.risk_pct is None and grl.PAPER_RISK_PCT == 0.0025 and grl.LIVE_RISK_PCT == 0.01)
    check("--paper-log 預設 None（→ --state 同目錄）", a.paper_log is None)
    b = grl.build_parser().parse_args(["--sort", "total", "--risk", "0.02"])
    check("--sort / --risk 同義旗標可用", b.sort_by == "total" and b.risk_pct == 0.02)
    eng = _module_const("qr_engine.py", "HARD_REJECT")
    check("HARD_REJECT 鏡像 qr_engine.HARD_REJECT（漂移即紅）",
          eng is not None and grl.HARD_REJECT == set(eng), f"{grl.HARD_REJECT} vs {eng}")
    lcb_z = _config_kw("qr_data.py", "lcb_z")
    check("LCB_Z = qr_data CONFIG.lcb_z（=1.0）", lcb_z == 1.0 and grl.LCB_Z == lcb_z, (grl.LCB_Z, lcb_z))
    mto = _config_kw("qr_data.py", "min_trades_oos")
    check("ENGINE_MIN_TRADES_OOS = qr_data CONFIG.min_trades_oos（=20；漂移即紅）",
          mto == 20 and grl.ENGINE_MIN_TRADES_OOS == mto, (grl.ENGINE_MIN_TRADES_OOS, mto))
    check("fmt_params 函式體與 qr_engine.fmt_params AST 逐字相同（results.csv params 欄格式鏡像）",
          _func_body_dump("qr_engine.py", "fmt_params") == _func_body_dump("gen_research_lanes.py", "fmt_params")
          and grl.fmt_params({"a": 1, "b": 2.5}) == "a=1 b=2.5")
    check("--include-hard-rejected 預設 False", a.include_hard_rejected is False)
    check("OVERRIDABLE_REJECT ⊂ HARD_REJECT 且不含 FULL_SAMPLE_FIT",
          grl.OVERRIDABLE_REJECT < grl.HARD_REJECT and "FULL_SAMPLE_FIT" not in grl.OVERRIDABLE_REJECT)


def _module_const(fname, name):
    import ast
    tree = ast.parse(open(os.path.join(BASE, fname), encoding="utf-8").read())
    for n in tree.body:
        if isinstance(n, ast.Assign) and any(isinstance(t, ast.Name) and t.id == name for t in n.targets):
            v = n.value
            if isinstance(v, ast.Call) and getattr(v.func, "id", None) == "frozenset" and v.args:
                v = v.args[0]
            try:
                return ast.literal_eval(v)
            except Exception:
                return None
    return None


def _func_body_dump(fname, name):
    import ast
    tree = ast.parse(open(os.path.join(BASE, fname), encoding="utf-8").read())
    for n in tree.body:
        if isinstance(n, ast.FunctionDef) and n.name == name:
            body = n.body
            if body and isinstance(body[0], ast.Expr) and isinstance(getattr(body[0], "value", None), ast.Constant) \
                    and isinstance(body[0].value.value, str):
                body = body[1:]
            return "\n".join(ast.dump(b) for b in body)
    return None


def _config_kw(fname, key):
    import ast
    tree = ast.parse(open(os.path.join(BASE, fname), encoding="utf-8").read())
    for n in tree.body:
        if isinstance(n, ast.Assign) and any(isinstance(t, ast.Name) and t.id == "CONFIG" for t in n.targets):
            if isinstance(n.value, ast.Call):
                for kw in n.value.keywords:
                    if kw.arg == key:
                        try:
                            return ast.literal_eval(kw.value)
                        except Exception:
                            return None
    return None


def test_filter():
    print("\n── B. filter_and_sort：INVALID/HARD_REJECT 排除（含失敗注入 + 負控）──")
    inv_only  = _row("INVONLY", status="INVALID", reasons=[], n=40, t=5.0, robust=0.9, ev_lcb=0.05, total=1.4)
    fsf_only  = _row("FSFONLY", status="VALID", reasons=["FULL_SAMPLE_FIT"],
                     n=40, t=5.0, robust=0.9, ev_lcb=0.05, total=1.4)
    noos_only = _row("NOOSONLY", status="VALID", reasons=[], oos_none=True)
    clean = _row("CLEAN")
    check("[失敗注入] status=INVALID、無拒絕碼、數字漂亮 → strict 必排除且原因=INVALID",
          _ids(_filt([inv_only, clean])) == ["CLEAN"] and grl.hard_reject_reason(inv_only) == "INVALID",
          (_ids(_filt([inv_only, clean])), grl.hard_reject_reason(inv_only)))
    check("[失敗注入] 同列 loose 也必排除（不靠數值門檻）",
          _ids(_filt([inv_only, clean], preset="loose")) == ["CLEAN"], _ids(_filt([inv_only, clean], preset="loose")))
    check("[失敗注入] VALID + FULL_SAMPLE_FIT、數字漂亮 → loose 也排除且原因=FULL_SAMPLE_FIT",
          _ids(_filt([fsf_only, clean], preset="loose")) == ["CLEAN"] and grl.hard_reject_reason(fsf_only) == "FULL_SAMPLE_FIT",
          grl.hard_reject_reason(fsf_only))
    check("VALID、無拒絕碼、oos=None → 排除且原因=NO_OOS",
          _ids(_filt([noos_only, clean], preset="loose")) == ["CLEAN"] and grl.hard_reject_reason(noos_only) == "NO_OOS")
    pretty_valid = dict(inv_only, validation_status="VALID", rejection_reasons=[])
    check("[負控] 同列改 VALID/無拒絕碼 → 必須進來",
          _ids(_filt([pretty_valid, clean])) == ["INVONLY", "CLEAN"], _ids(_filt([pretty_valid, clean])))
    real_invalid = _row("REALINV", status="INVALID", reasons=["FULL_SAMPLE_FIT"], oos_none=True,
                        insample_={"n": 40, "tstat": 5.0, "ev_lcb": 0.05})
    check("INVALID+FULL_SAMPLE_FIT 且 oos=None（真實 results.json 型態）→ 排除且不炸",
          _ids(_filt([real_invalid, clean], preset="loose")) == ["CLEAN"])
    check("VALID + INSUFFICIENT_OOS_TRADES → loose 也排除（預設路徑）",
          _ids(_filt([_row("INS", reasons=["INSUFFICIENT_OOS_TRADES"], n=13), clean], preset="loose")) == ["CLEAN"])
    check("VALID + NEGATIVE_OOS_TOTAL → 排除（預設路徑）",
          _ids(_filt([_row("NEG", reasons=["NEGATIVE_OOS_TOTAL"], total=-0.1), clean], preset="loose")) == ["CLEAN"])
    check("只有軟性 MT_FAIL → 不得誤殺",
          _ids(_filt([_row("MT", reasons=["MT_FAIL"]), clean])) == ["MT", "CLEAN"])
    check("hard_reject_reason 多碼合併字串 / 非 dict",
          grl.hard_reject_reason(_row("Z", reasons=["NEGATIVE_OOS_TOTAL", "INSUFFICIENT_OOS_TRADES"]))
          == "INSUFFICIENT_OOS_TRADES+NEGATIVE_OOS_TOTAL"
          and grl.hard_reject_reason("not-a-dict") == "NOT_A_DICT")
    check("strict: t=1.99 排除、t=2.0 進來",
          _ids(_filt([_row("T199", t=1.99), _row("T200", t=2.0)])) == ["T200"])
    check("strict: n=19 排除、n=20 進來",
          _ids(_filt([_row("N19", n=19), _row("N20", n=20)])) == ["N20"])
    check("strict: robust=0.29 排除、0.3 進來",
          _ids(_filt([_row("R29", robust=0.29), _row("R30", robust=0.3)])) == ["R30"])
    check("strict: ev_lcb=0 排除、>0 進來",
          _ids(_filt([_row("L0", ev_lcb=0.0), _row("LP", ev_lcb=1e-9)])) == ["LP"])
    check("moderate: t=1.2/n=12/robust=0.15 且無拒絕碼 → 進來（合成列；真實引擎不會產出 n<20 卻無 INSUFFICIENT 的列）",
          _ids(_filt([_row("MOD", t=1.2, n=12, robust=0.15, ev_lcb=-0.001)], preset="moderate")) == ["MOD"])
    ins12 = _row("INS12", reasons=["INSUFFICIENT_OOS_TRADES"], n=12, t=1.2, robust=0.15, ev_lcb=-0.001)
    check("[失敗注入] moderate: n=12 但帶 INSUFFICIENT_OOS_TRADES（真實型態）→ 預設仍排除（n≥10 是死設定）",
          _ids(_filt([ins12, clean], preset="moderate")) == ["CLEAN"] and _ids(_filt([ins12, clean], preset="loose")) == ["CLEAN"])
    r_none = _row("TNONE")
    r_none["oos"]["tstat"] = None
    check("oos.tstat=None 不炸（視為 0 → strict 排除）", _ids(_filt([r_none, clean])) == ["CLEAN"])

    neg = _row("NEG", reasons=["NEGATIVE_OOS_TOTAL"], total=-0.1, ev_lcb=-0.002, n=30, t=0.3, robust=0.2)
    got = _filt([ins12, neg, inv_only, fsf_only, noos_only, clean], preset="moderate", include_hard_rejected=True)
    check("include_hard_rejected + moderate：INS12(n=12≥10) 進來、NEG(t=0.3<1.0) 數值門檻仍擋、INVALID/FSF/NO_OOS 仍排除",
          _ids(got) == ["CLEAN", "INS12"], _ids(got))
    inv_ins = _row("INVINS", status="INVALID", reasons=["INSUFFICIENT_OOS_TRADES"], n=15, t=5.0, robust=0.9, ev_lcb=0.05)
    check("[失敗注入] include_hard_rejected 對 INVALID / INVALID+INSUFFICIENT / FULL_SAMPLE_FIT / oos=None 無效（不論旗標一律排除）",
          _ids(_filt([inv_only, inv_ins, fsf_only, noos_only, real_invalid], preset="loose", include_hard_rejected=True)) == [],
          _ids(_filt([inv_only, inv_ins, fsf_only, noos_only, real_invalid], preset="loose", include_hard_rejected=True)))
    got_l = _filt([ins12, neg, clean], preset="loose", include_hard_rejected=True)
    check("include_hard_rejected + loose：INS12 與 NEG 都進來、複本帶 hard_reject 原因、原列不被改動",
          _ids(got_l) == ["CLEAN", "INS12", "NEG"]
          and {r["symbol"]: r.get("hard_reject") for r in got_l}
          == {"CLEAN": None, "INS12": "INSUFFICIENT_OOS_TRADES", "NEG": "NEGATIVE_OOS_TOTAL"}
          and "hard_reject" not in ins12 and "hard_reject" not in neg, [(r["symbol"], r.get("hard_reject")) for r in got_l])
    check("include_hard_rejected + strict：INS12 n=12<20 仍被數值門檻擋（旗標只解硬排除，不解數值門檻）",
          _ids(_filt([ins12, clean], preset="strict", include_hard_rejected=True)) == ["CLEAN"])
    check("hard_reject_overridable 真值表（INS/NEG 可；INVALID/FSF/NO_OOS/乾淨列/FSF+INS 混合/非 dict 不可）",
          grl.hard_reject_overridable(ins12) and grl.hard_reject_overridable(neg)
          and not grl.hard_reject_overridable(inv_only) and not grl.hard_reject_overridable(fsf_only)
          and not grl.hard_reject_overridable(inv_ins)
          and not grl.hard_reject_overridable(noos_only) and not grl.hard_reject_overridable(clean)
          and not grl.hard_reject_overridable(_row("MIX", reasons=["FULL_SAMPLE_FIT", "INSUFFICIENT_OOS_TRADES"]))
          and not grl.hard_reject_overridable("x"))
    bd = grl.reject_breakdown([ins12, neg, inv_only, fsf_only, noos_only, clean, real_invalid,
                               _row("Z2", reasons=["NEGATIVE_OOS_TOTAL", "INSUFFICIENT_OOS_TRADES"])])
    check("reject_breakdown 分項計數（每列歸一主因：INVALID 2 / FSF 1 / INSUFFICIENT 2 / NEGATIVE 1 / NO_OOS 1）",
          bd == {"INVALID": 2, "FULL_SAMPLE_FIT": 1, "INSUFFICIENT_OOS_TRADES": 2, "NEGATIVE_OOS_TOTAL": 1, "NO_OOS": 1}, bd)
    lane_ok, lane_hr = grl.result_to_lane(got_l[0], 1, 0.0025), grl.result_to_lane(got_l[1], 2, 0.0025)
    check("result_to_lane：覆寫者 source 含 hard_reject_override=…、oos.hard_reject_override；正常列無此鍵（位元相同）",
          "hard_reject_override=INSUFFICIENT_OOS_TRADES" in lane_hr["source"]
          and lane_hr["oos"]["hard_reject_override"] == "INSUFFICIENT_OOS_TRADES"
          and "hard_reject_override" not in lane_ok["oos"] and "hard_reject_override" not in lane_ok["source"],
          (lane_hr["source"], lane_ok["source"]))
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        grl.print_table([(1, got_l[0]), (2, got_l[1]), (3, got_l[2])], set(), 30)
    check("print_table：硬排除覆寫列 note 印 HARD:<原因>",
          "HARD:INSUFFICIENT_OOS_TRADES" in buf.getvalue() and "HARD:NEGATIVE_OOS_TOTAL" in buf.getvalue())


def test_sort():
    print("\n── C. 排序：ev_lcb 預設、total 挑極值 ──")
    rows = [_row("A", ev_lcb=0.01, total=0.9), _row("B", ev_lcb=0.03, total=0.1), _row("C", ev_lcb=0.02, total=0.5)]
    check("sort=ev_lcb → B, C, A", _ids(_filt(rows, sort_by="ev_lcb")) == ["B", "C", "A"])
    check("sort=total → A, C, B（舊預設；證明兩者真的不同）", _ids(_filt(rows, sort_by="total")) == ["A", "C", "B"])
    check("未知 sort_by → 退回 ev_lcb", _ids(_filt(rows, sort_by="bogus")) == ["B", "C", "A"])


def test_mt_universe(tmp):
    print("\n── D. mtU（universe 級多重檢定）顯示與 sidecar ──")
    csv_path = os.path.join(tmp, "results.csv")
    P = "rsi_n=2 atr_mult=2.0 rr=1.5"
    with open(csv_path, "w", encoding="utf-8-sig", newline="") as f:
        f.write("symbol,interval,strategy,params,oos_n,mt_pass_universe,mt_t_universe\n")
        f.write(f"AAAUSDT,1h,rsi2,{P},30.0,True,4.71\n")
        f.write(f"BBBUSDT,1h,rsi2,{P},30,False,4.56\n")
        f.write(f"CCCUSDT,1h,rsi2,{P},30,,\n")
        f.write(f"NMIS,1h,rsi2,{P},31,True,4.71\n")
        f.write(f"PMIS,1h,rsi2,rsi_n=3 atr_mult=2.0 rr=1.5,30,True,4.71\n")
        f.write(f"EMPTYN,1h,rsi2,{P},,True,4.71\n")
    side = grl.load_mt_sidecar(csv_path)
    check("load_mt_sidecar 解析 bool/float/oos_n/params",
          side[("AAAUSDT", "1h", "rsi2")] == {"mt_pass": True, "mt_t": 4.71, "oos_n": 30.0, "params": P}
          and side[("BBBUSDT", "1h", "rsi2")]["mt_pass"] is False and side[("BBBUSDT", "1h", "rsi2")]["mt_t"] == 4.56
          and side[("CCCUSDT", "1h", "rsi2")]["mt_pass"] is None and side[("CCCUSDT", "1h", "rsi2")]["mt_t"] is None
          and side[("EMPTYN", "1h", "rsi2")]["oos_n"] is None, side.get(("AAAUSDT", "1h", "rsi2")))
    check("load_mt_sidecar 缺檔 → {}", grl.load_mt_sidecar(os.path.join(tmp, "nope.csv")) == {})
    ra, rb, rc = _row("AAAUSDT"), _row("BBBUSDT"), _row("CCCUSDT")
    rd = _row("DDDUSDT", mt_pass_universe=False, mt_t_universe=4.9)
    re_ = _row("EEEUSDT"); re_["oos"]["mt_pass_universe"] = True
    rn, rp, re2 = _row("NMIS"), _row("PMIS"), _row("EMPTYN")
    filled, mism = grl.fill_mt_universe([ra, rb, rc, rd, re_, rn, rp, re2], side)
    check("fill_mt_universe：同批 2 筆補到、自帶不覆蓋、無資料維持 None",
          filled == 2 and ra["mt_pass_universe"] is True and rb["mt_pass_universe"] is False
          and rc.get("mt_pass_universe") is None and rd["mt_pass_universe"] is False
          and re_["mt_pass_universe"] is True, (filled, rc.get("mt_pass_universe")))
    check("[失敗注入] 鍵命中但 oos_n 不符 / params 不符 / csv oos_n 空 → 不填（維持 ?）、mismatched=3",
          mism == 3 and rn.get("mt_pass_universe") is None and rp.get("mt_pass_universe") is None
          and re2.get("mt_pass_universe") is None and rn.get("mt_t_universe") is None,
          (mism, rn.get("mt_pass_universe"), rp.get("mt_pass_universe"), re2.get("mt_pass_universe")))
    check("sidecar_matches 純函式：同批 True；oos_n/params 不符、side 缺欄、json 無 oos → False",
          grl.sidecar_matches(ra, side[("AAAUSDT", "1h", "rsi2")])
          and not grl.sidecar_matches(rn, side[("NMIS", "1h", "rsi2")])
          and not grl.sidecar_matches(rp, side[("PMIS", "1h", "rsi2")])
          and not grl.sidecar_matches(ra, {"oos_n": 30.0}) and not grl.sidecar_matches(ra, None)
          and not grl.sidecar_matches(_row("X", oos_none=True), side[("AAAUSDT", "1h", "rsi2")]))
    old_csv = os.path.join(tmp, "results_old.csv")
    with open(old_csv, "w", encoding="utf-8-sig", newline="") as f:
        f.write("symbol,interval,strategy,mt_pass_universe,mt_t_universe\nAAAUSDT,1h,rsi2,True,4.71\n")
    ra2 = _row("AAAUSDT")
    check("舊格式 csv 缺 params/oos_n 欄（無法驗證同批）→ fail-closed 不填、計 mismatch",
          grl.fill_mt_universe([ra2], grl.load_mt_sidecar(old_csv)) == (0, 1) and ra2.get("mt_pass_universe") is None)
    check("mt_mark ✓/✗/?", (grl.mt_mark(ra), grl.mt_mark(rb), grl.mt_mark(rc)) == ("✓", "✗", "?"))
    n_pass, n_tot, n_unk, thr = grl.mt_summary([(1, ra), (2, rb), (3, rc), (4, rd), (5, re_)])
    check("mt_summary：2/5 過、1 筆無資料、門檻範圍 4.56~4.90",
          (n_pass, n_tot, n_unk, thr) == (2, 5, 1, "4.56~4.90"), (n_pass, n_tot, n_unk, thr))
    lane = grl.result_to_lane(ra, 1, 0.0025)
    check("result_to_lane：source 含 mtU=✓、oos.mt_pass_universe=True",
          "mtU=✓" in lane["source"] and lane["oos"]["mt_pass_universe"] is True, lane["source"])
    check("param_stability：無 wf → None；有 → 值",
          grl.param_stability(ra) is None and grl.param_stability(_row("W", wf={"param_stability": 0.42})) == 0.42)
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        grl.print_table([(1, ra), (2, rb), (3, rc)], {"RSI2_BBBUSDT_1H"}, 30)
    out = buf.getvalue()
    check("print_table 印出 mtU 欄與表尾統計", "mtU" in out and "過 universe 級多重檢定門檻" in out and "[已有]" in out)


def _spec(lane_id, symbol, family="trend", strategy="supertrend", risk=0.0025, **extra):
    s = dict(id=lane_id, symbol=symbol, timeframe="1h", strategy=strategy, family=family, side="both",
             params={"st_n": 10}, atr_mult=2.0, rr=2.0, exit_mode="trail", be_trigger=0.0, trail_k=3.0,
             max_hold_bars=48, risk_pct=risk, regime_gate={}, oos={"n": 30}, source="results.json rank=1")
    s.update(extra)
    return s


def _ts(day, hour=0):
    return f"2026-08-{day:02d}T{hour:02d}:00:00+00:00"


def test_paper_candidates():
    print("\n── E. paper 候選：大小寫合併、lcb 手算對照、三門檻 ──")
    specA = _spec("SUPERTREND_XUSDT_1H", "XUSDT")
    specs = {"supertrend_xusdt_1h": specA}
    scoreboard = {
        "SUPERTREND_XUSDT_1h": {"closed": 3, "wins": 2, "losses": 1, "realized": 100.0, "funding": 1.0},
        "SUPERTREND_XUSDT_1H": {"closed": 2, "wins": 1, "losses": 1, "realized": 50.0, "funding": 0.5},
        "NOSPEC_LANE_1h":      {"closed": 99, "wins": 99, "losses": 0, "realized": 999.0, "funding": 0.0},
    }
    log = {
        "SUPERTREND_XUSDT_1h": {"opens": [_ts(1)], "closes": [
            {"ts": _ts(2), "pnl": 10.0, "fund": 0.0, "reason": "tp", "notional": 1000},
            {"ts": _ts(4), "pnl": -5.0, "fund": 0.0, "reason": "sl", "notional": 1000},
            {"ts": _ts(6), "pnl": 20.0, "fund": 0.0, "reason": "tp", "notional": 1000}]},
        "SUPERTREND_XUSDT_1H": {"opens": [_ts(3)], "closes": [
            {"ts": _ts(8), "pnl": -3.0, "fund": 0.0, "reason": "sl", "notional": 1000},
            {"ts": _ts(16, 12), "pnl": 8.0, "fund": 0.0, "reason": "tp", "notional": 1000}]},
    }
    cands = grl.build_paper_candidates(scoreboard, specs, log)
    check("無 spec 的 lane 略過、大小寫變體合併成 1 個候選", len(cands) == 1, len(cands))
    c = cands[0]
    check("顯示 id = spec 的 id；members 記錄兩個變體",
          c["id"] == "SUPERTREND_XUSDT_1H" and c["members"] == ["SUPERTREND_XUSDT_1H", "SUPERTREND_XUSDT_1h"], c["members"])
    check("closed/wins/losses/realized/funding 相加",
          (c["closed"], c["wins"], c["losses"], c["realized"], c["funding"]) == (5, 3, 2, 150.0, 1.5))
    check("每筆 pnl 依 ts 串接 → n_log=5", c["n_log"] == 5, c["n_log"])
    check("[手算對照] pnl_mean=6、sd≈10.2225", abs(c["pnl_mean"] - 6.0) < 1e-9 and abs(c["pnl_sd"] - 10.22252) < 1e-4,
          (c["pnl_mean"], c["pnl_sd"]))
    check("[手算對照] ev_lcb = 6 − 10.22252/√5 ≈ 1.42835", abs(c["ev_lcb"] - 1.42835) < 1e-4, c["ev_lcb"])
    check("days = 首筆 open(08-01 00:00) → 末筆 close(08-16 12:00) = 15.5",
          abs(c["days"] - 15.5) < 1e-9, c["days"])
    n, mean, sd, lcb = grl.pnl_stats([10.0, -5.0, 20.0, -3.0, 8.0])
    check("pnl_stats 純函式與手算一致", n == 5 and abs(lcb - 1.42835) < 1e-4)
    check("pnl_stats n<2 → sd/lcb None；n=0 → (0,None,None,None)",
          grl.pnl_stats([7.0])[2:] == (None, None) and grl.pnl_stats([]) == (0, None, None, None))
    base = dict(c)
    def gate(**over):
        d = dict(base); d.update(over)
        return grl.paper_gate(d, 20, 14.0)
    check("PASS：n=25 days=20 lcb=1.0", gate(n_log=25, days=20.0, ev_lcb=1.0) == (True, []))
    check("[邊界] n=20 恰好進來", gate(n_log=20, days=20.0, ev_lcb=1.0) == (True, []), gate(n_log=20, days=20.0, ev_lcb=1.0))
    check("[邊界] days=14.0 恰好進來", gate(n_log=25, days=14.0, ev_lcb=1.0) == (True, []), gate(n_log=25, days=14.0, ev_lcb=1.0))
    check("[邊界] lcb=1e-9 微正進來", gate(n_log=25, days=20.0, ev_lcb=1e-9) == (True, []), gate(n_log=25, days=20.0, ev_lcb=1e-9))
    check("[邊界] n=20 但 min_trades=21 → FAIL n<21（門檻真的參數化，不是寫死 20）",
          grl.paper_gate(dict(base, n_log=20, days=20.0, ev_lcb=1.0), 21, 14.0) == (False, ["n<21"]))
    check("n<20 → FAIL reason n<20", gate(n_log=19, days=20.0, ev_lcb=1.0) == (False, ["n<20"]))
    check("days<14 → FAIL reason days<14", gate(n_log=25, days=13.99, ev_lcb=1.0) == (False, ["days<14"]))
    check("lcb=0 → FAIL reason lcb≤0", gate(n_log=25, days=20.0, ev_lcb=0.0) == (False, ["lcb≤0"]))
    check("lcb=None → FAIL reason lcb≤0", gate(n_log=25, days=20.0, ev_lcb=None) == (False, ["lcb≤0"]))
    check("三項全未過 → 三個 reason", gate(n_log=5, days=3.0, ev_lcb=-1.0) == (False, ["n<20", "days<14", "lcb≤0"]))
    check("min_realized 給定且未達 → 加 reason",
          grl.paper_gate(dict(base, n_log=25, days=20.0, ev_lcb=1.0, realized=5.0), 20, 14.0, min_realized=10.0)
          == (False, ["realized<10"]))
    cands_nolog = grl.build_paper_candidates(scoreboard, specs, None)
    c2 = cands_nolog[0]
    check("log 缺：n_log/days/ev_lcb 皆 None、log_available=False",
          c2["n_log"] is None and c2["days"] is None and c2["ev_lcb"] is None and c2["log_available"] is False)
    ok, reasons = grl.paper_gate(dict(c2, closed=25), 20, 14.0)
    check("log 缺：即使 scoreboard closed=25 也 FAIL（reason log n/a）", ok is False and reasons == ["log n/a"], reasons)
    specB = _spec("RSI2_YUSDT_1H", "YUSDT", family="mean_reversion", strategy="rsi2")
    specC = _spec("EMA_CROSS_ZUSDT_1H", "ZUSDT")
    specs3 = dict(specs, rsi2_yusdt_1h=specB, ema_cross_zusdt_1h=specC)
    sb3 = dict(scoreboard, RSI2_YUSDT_1H={"closed": 30, "wins": 20, "losses": 10, "realized": 300.0, "funding": 0},
               EMA_CROSS_ZUSDT_1H={"closed": 1, "wins": 1, "losses": 0, "realized": 5.0, "funding": 0})
    log3 = dict(log)
    log3["RSI2_YUSDT_1H"] = {"opens": [_ts(1)], "closes": [
        {"ts": _ts(1 + i % 27, 1), "pnl": 3.0 + (i % 3), "fund": 0.0, "reason": "tp", "notional": 100} for i in range(25)]}
    log3["EMA_CROSS_ZUSDT_1H"] = {"opens": [_ts(1)], "closes": []}
    ranked = grl.filter_paper_candidates(sb3, specs3, 20, 0.0, None, log3, 14.0)
    order = [c["id"] for _, c in ranked]
    check("排序 ev_lcb desc、lcb=None 最後",
          order == ["RSI2_YUSDT_1H", "SUPERTREND_XUSDT_1H", "EMA_CROSS_ZUSDT_1H"], order)
    passes = {c["id"]: c["pass"] for _, c in ranked}
    check("RSI2_YUSDT_1H PASS；SUPERTREND(n=5) FAIL；EMA_CROSS(無平倉) FAIL",
          passes == {"RSI2_YUSDT_1H": True, "SUPERTREND_XUSDT_1H": False, "EMA_CROSS_ZUSDT_1H": False}, passes)
    check("realized 最高（+300 舊排序第一）不再是唯一依據：min_trades=1 舊預設下 n=5 者仍 FAIL",
          not [c for _, c in ranked if c["id"] == "SUPERTREND_XUSDT_1H"][0]["pass"])
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        grl.print_paper_table(ranked, {"rsi2_yusdt_1h"}, 30)
    out = buf.getvalue()
    check("print_paper_table 印 gate/reason/[merged]/[已有]",
          "FAIL" in out and "[merged: SUPERTREND_XUSDT_1H+SUPERTREND_XUSDT_1h]" in out and "[已有]" in out and "n<20" in out)
    return ranked


def test_select(ranked):
    print("\n── F. select_candidates：未過門檻者預設拒、--allow-fail 才可選 ──")
    cands = [(1, {"id": "P1", "pass": True}), (2, {"id": "F2", "pass": False}), (3, {"id": "P3", "pass": True})]
    chosen, rejected = grl.select_candidates(cands, {1, 2}, allow_fail=False)
    check("allow_fail=False：選 {1,2} → chosen [1]、rejected [2]",
          [r for r, _ in chosen] == [1] and [r for r, _ in rejected] == [2])
    check("[失敗注入] FAIL 項在未給 --allow-fail 時絕不得進 chosen",
          not any(not c["pass"] for _, c in chosen))
    chosen2, rejected2 = grl.select_candidates(cands, {1, 2}, allow_fail=True)
    check("allow_fail=True：選 {1,2} → chosen [1,2]、rejected []",
          [r for r, _ in chosen2] == [1, 2] and rejected2 == [])
    chosen3, rejected3 = grl.select_candidates(cands, {2}, allow_fail=False)
    check("只選 FAIL 項且未覆寫 → chosen 空（呼叫端印『拒』）", chosen3 == [] and [r for r, _ in rejected3] == [2])
    ch, rj = grl.select_candidates(ranked, {1, 2, 3}, allow_fail=False)
    check("E 段候選 all 選取 → 只有 PASS 者進 chosen", [c["id"] for _, c in ch] == ["RSI2_YUSDT_1H"] and len(rj) == 2)


def test_warnings():
    print("\n── G. 集中度警告、risk 倍數警告 ──")
    existing = [{"id": "SUPERTREND_SOXLUSDT_1h", "symbol": "SOXLUSDT", "risk_pct": 0.02},
                {"id": "EMA_CROSS_SOXLUSDT_1h", "symbol": "soxlusdt", "risk_pct": 0.02},
                {"id": "ROC_MOM_AXTIUSDT_1H", "symbol": "AXTIUSDT", "risk_pct": 0.02}]
    w = grl.concentration_warnings([{"symbol": "SoxlUSDT"}], existing)
    check("同標的（大小寫不同）已在 Champion → 列出兩條既有 id",
          w == [("SoxlUSDT", ["EMA_CROSS_SOXLUSDT_1h", "SUPERTREND_SOXLUSDT_1h"])], w)
    check("不同標的 → 無警告", grl.concentration_warnings([{"symbol": "ETHUSDT"}], existing) == [])
    check("existing 含非 dict/無 symbol 不炸", grl.concentration_warnings([{"symbol": "AXTIUSDT"}], existing + [None, {}])
          == [("AXTIUSDT", ["ROC_MOM_AXTIUSDT_1H"])])
    check("risk 0.02 vs 研究 0.0025（8×）→ 警告", grl.risk_jump_warning(0.02, 0.0025) is not None)
    check("risk 0.01 vs 0.0025（=4×，不 >）→ 無警告", grl.risk_jump_warning(0.01, 0.0025) is None)
    check("spec risk None/0 → 無警告不炸", grl.risk_jump_warning(0.01, None) is None and grl.risk_jump_warning(0.01, 0) is None)


def test_promote():
    print("\n── H. promote_lane 假設 metadata 自動填 + champion_promotion_gate ──")
    import champion_promotion_gate as cpg
    spec = _spec("SUPERTREND_XUSDT_1H", "XUSDT", family="trend")
    p = grl.promote_lane(spec, 0.01)
    check("risk_pct 更新為 0.01、source 標 paper2live", p["risk_pct"] == 0.01 and p["source"].startswith("paper2live_"))
    check("hypothesis 以 '[auto] ' 開頭且 ≥10 字",
          p["hypothesis"].startswith("[auto] ") and len(p["hypothesis"].strip()) >= 10, p.get("hypothesis"))
    check("expected_regime / failure_regime 非空", bool(p["expected_regime"].strip()) and bool(p["failure_regime"].strip()))
    check("gate_check(promoted) = READY", cpg.gate_check(p)[0] == "READY", cpg.gate_check(p))
    check("gate_check(原 spec) = NOT-READY（證明自動填真的有作用）", cpg.gate_check(spec)[0] == "NOT-READY")
    check("gate_advice 回 ('READY', [])", grl.gate_advice(p) == ("READY", []), grl.gate_advice(p))
    keep = grl.promote_lane(dict(spec, hypothesis="人工寫的假設：這條 lane 靠資金費擁擠平倉賺錢"), 0.01)
    check("已有 hypothesis 不覆蓋", keep["hypothesis"].startswith("人工寫的假設"))
    unk = grl.promote_lane(_spec("FOO_Q_1H", "QUSDT", family="weird", strategy="foo"), 0.01)
    check("未知 family → 預設模板仍 READY", unk["hypothesis"].startswith("[auto] ") and cpg.gate_check(unk)[0] == "READY")
    check("每個 family 模板皆過 gate（hypothesis≥10、regime≥2）",
          all(cpg.gate_check(dict(strategy="x", **t))[0] == "READY" for t in grl.FAMILY_HYPOTHESIS.values()))
    check("FAMILY_HYPOTHESIS 鍵 = FAMILY_MAP 的 family 值集合",
          set(grl.FAMILY_HYPOTHESIS) == set(grl.FAMILY_MAP.values()), set(grl.FAMILY_MAP.values()) - set(grl.FAMILY_HYPOTHESIS))
    wl = _module_const("qr_core.py", "SPEC_KEYS_WHITELIST")
    check("promoted spec 鍵 ⊆ qr_core.SPEC_KEYS_WHITELIST（bot 載入不會被 assert_spec_keys 拒）",
          wl is not None and set(p) <= set(wl), sorted(set(p) - set(wl or [])))


def _no_tmp_left(d):
    return not [f for f in os.listdir(d) if ".tmp" in f]


def test_atomic_and_meta(tmp):
    print("\n── I. 原子寫 helper、refresh_meta、write_live_output ──")
    d = os.path.join(tmp, "atomic"); os.makedirs(d)
    pj = os.path.join(d, "x.json")
    grl._atomic_write_json(pj, {"a": 1, "中": "文"})
    check("_atomic_write_json：檔存在、內容正確、無 .tmp 殘留",
          json.load(open(pj, encoding="utf-8")) == {"a": 1, "中": "文"} and _no_tmp_left(d), os.listdir(d))
    pt = os.path.join(d, "sub", "y.txt")
    grl._atomic_write_text(pt, "hello")
    check("_atomic_write_text：自動建目錄、內容正確、無 .tmp 殘留",
          open(pt, encoding="utf-8").read() == "hello" and _no_tmp_left(os.path.dirname(pt)))
    orig_replace = os.replace
    def _boom(a, b): raise OSError("injected")
    os.replace = _boom
    raised = False
    try:
        grl._atomic_write_json(pj, {"a": 2})
    except OSError:
        raised = True
    finally:
        os.replace = orig_replace
    check("[失敗注入] os.replace 失敗 → 例外冒泡、原檔內容不變、tmp 已清",
          raised and json.load(open(pj, encoding="utf-8"))["a"] == 1 and _no_tmp_left(d), os.listdir(d))
    meta = {"approach": "LIVE Champion. 18 lanes", "risk_pct": 1, "note": "keep"}
    port = [{"id": "A", "risk_pct": 0.02}, {"id": "B", "risk_pct": 0.01}, {"id": "C"}]
    m = grl.refresh_meta(meta, port)
    check("refresh_meta：lanes=3、risk 列表、總和 0.03、updated ISO、既有鍵保留",
          m["lanes"] == 3 and m["risk_pct_per_lane"] == [0.02, 0.01, 0.0] and abs(m["total_risk_pct_if_all_open"] - 0.03) < 1e-9
          and "T" in m["updated"] and m["approach"] == meta["approach"] and m["note"] == "keep" and m["risk_pct"] == 1, m)
    check("refresh_meta 不改原 meta（純函式）", "lanes" not in meta)
    check("refresh_meta(None, []) 不炸", grl.refresh_meta(None, [])["lanes"] == 0)
    legacy = {"approach": "x", "lane_ids": ["OLD"], "meta_updated": "2026-01-01", "risk_pct_per_lane": 0.02}
    ml = grl.refresh_meta(legacy, port)
    check("refresh_meta：既有 lane_ids / meta_updated 一併刷新（不留落後鍵）、risk_pct_per_lane 固定 list 型",
          ml["lane_ids"] == ["A", "B", "C"] and ml["meta_updated"] == ml["updated"][:10]
          and ml["risk_pct_per_lane"] == [0.02, 0.01, 0.0] and legacy["lane_ids"] == ["OLD"], ml)
    check("refresh_meta：meta 無 lane_ids / meta_updated → 不新增（鍵集合不膨脹）",
          "lane_ids" not in m and "meta_updated" not in m)
    real_p = os.path.join(BASE, "research_out", "stock_portfolio.json")
    if os.path.exists(real_p):
        try:
            real = json.load(open(real_p, encoding="utf-8"))
            rm = real.get("meta") or {}
            rr = grl.refresh_meta(rm, real.get("portfolio", []))
            keys = ("lanes", "risk_pct_per_lane", "total_risk_pct_if_all_open", "updated")
            same_type = all(type(rm.get(k)) is type(rr[k]) for k in keys if k in rm)
            check("真實 stock_portfolio.json meta 機器鍵型別 = refresh_meta 輸出型別（schema 未再分叉）",
                  same_type, {k: type(rm.get(k)).__name__ for k in keys})
            if rm.get("lanes") != rr["lanes"] or rm.get("risk_pct_per_lane") != rr["risk_pct_per_lane"]:
                print(f"  INFO 真實 meta 機器鍵目前落後 portfolio（lanes {rm.get('lanes')} vs {rr['lanes']}）"
                      "——下次 --to live / --remove 會刷新；非本測試失敗條件")
        except Exception as e:
            check("真實 stock_portfolio.json 可解析（Champion 熱讀檔）", False, repr(e))
    live = os.path.join(d, "stock_portfolio.json")
    with open(live, "w", encoding="utf-8") as f:
        json.dump({"meta": meta, "_generated": {"old": True},
                   "portfolio": [{"id": "SUPERTREND_SOXLUSDT_1h", "symbol": "SOXLUSDT", "risk_pct": 0.02}]}, f)
    existing, ids, extra = grl.load_live_portfolio(live)
    merged, added = grl.write_live_output(
        live, [{"id": "supertrend_soxlusdt_1H", "symbol": "SOXLUSDT", "risk_pct": 0.01},
               {"id": "RSI2_GLWUSDT_15m", "symbol": "GLWUSDT", "risk_pct": 0.01}],
        overwrite=False, existing_lanes=existing, extra_keys=extra)
    obj = json.load(open(live, encoding="utf-8"))
    check("write_live_output：大小寫重複跳過、新增 1 條、merged=2",
          added == ["RSI2_GLWUSDT_15m"] and len(merged) == 2 and [s["id"] for s in obj["portfolio"]] == ["SUPERTREND_SOXLUSDT_1h", "RSI2_GLWUSDT_15m"])
    check("write_live_output：meta 刷新（lanes=2、total=0.03）且 approach 保留、_generated 換新",
          obj["meta"]["lanes"] == 2 and abs(obj["meta"]["total_risk_pct_if_all_open"] - 0.03) < 1e-9
          and obj["meta"]["approach"] == meta["approach"] and obj["_generated"]["tool"] == "gen_research_lanes.py --to live"
          and "old" not in obj["_generated"], obj.get("meta"))
    check("write_live_output 無 .tmp 殘留", _no_tmp_left(d))
    baks_p = [f for f in os.listdir(d) if "stock_portfolio.json.bak-promote-" in f]
    check("write_live_output 寫前留 .bak-promote-<時戳>（內容 = 寫前原檔 1 條）",
          len(baks_p) == 1 and [s["id"] for s in json.load(open(os.path.join(d, baks_p[0]), encoding="utf-8"))["portfolio"]]
          == ["SUPERTREND_SOXLUSDT_1h"], baks_p)
    bad = os.path.join(d, "bad.json")
    with open(bad, "w", encoding="utf-8") as f:
        f.write('{"meta": {"a": 1}, "portfolio": [{"id": "A"}, {"id": "B"}],}')
    raised = False
    try:
        grl.load_live_portfolio(bad)
    except grl.PortfolioFileError:
        raised = True
    check("[失敗注入] load_live_portfolio 壞 JSON → 拋 PortfolioFileError（不再靜默回空集合）", raised)
    raised = False
    try:
        grl.load_existing(bad)
    except grl.PortfolioFileError:
        raised = True
    check("[失敗注入] load_existing 壞 JSON → 拋 PortfolioFileError", raised)
    bad2 = os.path.join(d, "bad2.json")
    with open(bad2, "w", encoding="utf-8") as f:
        json.dump({"portfolio": "not-a-list"}, f)
    raised = False
    try:
        grl.load_existing(bad2)
    except grl.PortfolioFileError:
        raised = True
    check("portfolio 非陣列 → PortfolioFileError", raised)
    check("檔不存在 → 仍是合法空集合（與壞檔嚴格區分）",
          grl.load_live_portfolio(os.path.join(d, "nope.json")) == ([], set(), {})
          and grl.load_existing(os.path.join(d, "nope.json")) == ([], set()))
    err = io.StringIO(); code = None
    with contextlib.redirect_stderr(err):
        try:
            grl.load_target_or_exit(grl.load_live_portfolio, bad, "append")
        except SystemExit as e:
            code = e.code
    check("load_target_or_exit(append) 壞檔 → exit 1、stderr 印 [錯誤] 與 --overwrite 提示",
          code == 1 and "[錯誤]" in err.getvalue() and "--overwrite" in err.getvalue(), err.getvalue()[-200:])
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        res = grl.load_target_or_exit(grl.load_live_portfolio, bad, "overwrite")
    baks_c = [f for f in os.listdir(d) if "bad.json.bak-corrupt-" in f]
    check("load_target_or_exit(overwrite) 壞檔 → 回 None、印 [警告]、留 .bak-corrupt（顯式裁決才清空）",
          res is None and "[警告]" in out.getvalue() and len(baks_c) == 1, (res, baks_c))


def test_load_paper_log(tmp):
    print("\n── J. load_paper_log：pnl 取法、壞行、缺檔 ──")
    p = os.path.join(tmp, "log.jsonl")
    lines = [
        {"ts": _ts(1), "type": "open", "lane": "L1", "notional": 100},
        {"ts": _ts(2), "type": "close", "lane": "L1", "pnl_actual": True, "pnl": 7.5, "pnl_est": 1.0, "funding": 0.2, "reason": "tp", "notional": 100},
        {"ts": _ts(3), "type": "close", "lane": "L1", "pnl_actual": False, "pnl_est": -2.5, "funding": 0.0, "reason": "sl", "notional": 100},
        {"ts": _ts(4), "type": "close", "lane": "L1", "pnl": 4.0, "reason": "time"},
        {"ts": _ts(5), "type": "close", "lane": "L1"},
        {"ts": _ts(6), "type": "skip", "lane": "L1", "reason": "same_symbol_held"},
        {"ts": _ts(7), "type": "close"},
    ]
    with open(p, "w", encoding="utf-8-sig") as f:
        for ev in lines:
            f.write(json.dumps(ev) + "\n")
        f.write("{not json\n")
        f.write("[1,2,3]\n")
        f.write("\n")
    d = grl.load_paper_log(p)
    check("只留 L1；opens 1 筆、closes 4 筆", set(d) == {"L1"} and len(d["L1"]["opens"]) == 1 and len(d["L1"]["closes"]) == 4)
    pnls = [c["pnl"] for c in d["L1"]["closes"]]
    check("pnl 取法：pnl_actual→pnl(7.5)、否則 pnl_est(-2.5)、否則 pnl(4.0)、否則 0",
          pnls == [7.5, -2.5, 4.0, 0.0], pnls)
    check("funding/reason/notional 帶出", d["L1"]["closes"][0]["fund"] == 0.2 and d["L1"]["closes"][0]["reason"] == "tp")
    check("缺檔 → None", grl.load_paper_log(os.path.join(tmp, "nope.jsonl")) is None)
    check("span_days 解析 Z 後綴與 naive 時戳",
          abs(grl.span_days("2026-08-01T00:00:00Z", "2026-08-03T12:00:00") - 2.5) < 1e-9
          and grl.span_days("bad", _ts(1)) is None)


def _run_main_rc(argv):
    buf = io.StringIO()
    old = sys.argv
    sys.argv = ["gen_research_lanes.py"] + argv
    rc = 0
    try:
        with contextlib.redirect_stdout(buf), contextlib.redirect_stderr(buf):
            try:
                grl.main()
            except SystemExit as e:
                rc = int(e.code or 0)
    finally:
        sys.argv = old
    return buf.getvalue(), rc


def _run_main(argv):
    out, rc = _run_main_rc(argv)
    if rc:
        raise AssertionError(f"main() 非預期 exit {rc}: {out[-500:]}")
    return out


def test_end_to_end(tmp):
    print("\n── K. 端到端 --to live：gate 真的接了線（tempdir 複本，絕不碰真實檔）──")
    d = os.path.join(tmp, "e2e"); os.makedirs(d)
    lanes_p = os.path.join(d, "research_lanes.json")
    state_p = os.path.join(d, "live_paper_state.json")
    log_p   = os.path.join(d, "live_paper_log.jsonl")
    live_p  = os.path.join(d, "stock_portfolio.json")
    specA = _spec("SUPERTREND_XUSDT_1H", "XUSDT", family="trend")
    specB = _spec("RSI2_YUSDT_15m", "YUSDT", family="mean_reversion", strategy="rsi2")
    json.dump({"portfolio": [specA, specB]}, open(lanes_p, "w", encoding="utf-8"))
    json.dump({"stats": {
        "SUPERTREND_XUSDT_1h": {"closed": 12, "wins": 8, "losses": 4, "realized": 120.0, "funding": 0.0},
        "SUPERTREND_XUSDT_1H": {"closed": 13, "wins": 9, "losses": 4, "realized": 130.0, "funding": 0.0},
        "RSI2_YUSDT_15m":      {"closed": 4,  "wins": 4, "losses": 0, "realized": 999.0, "funding": 0.0},
    }}, open(state_p, "w", encoding="utf-8"))
    with open(log_p, "w", encoding="utf-8") as f:
        f.write(json.dumps({"ts": _ts(1), "type": "open", "lane": "SUPERTREND_XUSDT_1h"}) + "\n")
        for i in range(20):
            lane = "SUPERTREND_XUSDT_1h" if i % 2 else "SUPERTREND_XUSDT_1H"
            f.write(json.dumps({"ts": _ts(2 + i % 26, 3), "type": "close", "lane": lane,
                                "pnl_actual": False, "pnl_est": 12.0 if i % 4 else -6.0, "funding": 0.0,
                                "reason": "tp", "notional": 500}) + "\n")
        f.write(json.dumps({"ts": _ts(20), "type": "open", "lane": "RSI2_YUSDT_15m"}) + "\n")
        for i in range(4):
            f.write(json.dumps({"ts": _ts(21 + i), "type": "close", "lane": "RSI2_YUSDT_15m",
                                "pnl_actual": False, "pnl_est": (300.0 if i % 2 == 0 else -100.0),
                                "funding": 0.0, "reason": "tp"}) + "\n")
    meta0 = {"approach": "LIVE Champion. 18 lanes", "risk_pct": 1}
    json.dump({"meta": meta0, "portfolio": [{"id": "EMA_CROSS_XUSDT_1h", "symbol": "XUSDT", "risk_pct": 0.02}]},
              open(live_p, "w", encoding="utf-8"))
    before = open(live_p, encoding="utf-8").read()
    common = ["--to", "live", "--state", state_p, "--lanes", lanes_p, "--live-output", live_p, "--show", "all"]

    out = _run_main(common + ["--auto", "1,2", "--dry-run"])
    check("dry-run：候選 2 條、A(n=20 恰好) PASS / B FAIL（n<20）、預設 paper log 由 state 目錄推導",
          "PASS 1 / FAIL 1" in out and "n<20" in out and "live_paper_log.jsonl" in out
          and any("SUPERTREND_XUSDT_1H" in l and "PASS" in l and "   20  " in l for l in out.splitlines()), out[-600:])
    check("dry-run：#2（paper 最賺 +999 但 n=4）被拒、印『拒』與 --allow-fail 提示",
          "RSI2_YUSDT_15m 未過門檻" in out and "--allow-fail" in out)
    check("dry-run：[merged] 註記、集中度 WARN（XUSDT 已在 Champion）、gate=READY、不寫檔",
          "[merged: SUPERTREND_XUSDT_1H+SUPERTREND_XUSDT_1h]" in out and "同標的已在 Champion: EMA_CROSS_XUSDT_1h" in out
          and "gate=READY" in out and "[dry-run]" in out and open(live_p, encoding="utf-8").read() == before, out[-800:])

    out2 = _run_main(common + ["--auto", "2"])
    check("[失敗注入] --auto 選到 FAIL 項且無 --allow-fail → 拒、檔案位元不變",
          "拒" in out2 and open(live_p, encoding="utf-8").read() == before, out2[-400:])

    out3 = _run_main(common + ["--auto", "2", "--allow-fail"])
    obj3 = json.load(open(live_p, encoding="utf-8"))
    ids3 = [s["id"] for s in obj3["portfolio"]]
    check("--allow-fail：印『⚠ 覆寫門檻（使用者裁決）』並寫入 B",
          "⚠ 覆寫門檻" in out3 and ids3 == ["EMA_CROSS_XUSDT_1h", "RSI2_YUSDT_15m"], (ids3, out3[-400:]))
    b = obj3["portfolio"][1]
    check("寫入的 B：risk 0.01（預設）、hypothesis [auto]、meta 刷新 lanes=2、approach 保留、無 .tmp",
          b["risk_pct"] == 0.01 and b["hypothesis"].startswith("[auto] ") and obj3["meta"]["lanes"] == 2
          and obj3["meta"]["approach"] == meta0["approach"] and abs(obj3["meta"]["total_risk_pct_if_all_open"] - 0.03) < 1e-9
          and _no_tmp_left(d), obj3.get("meta"))

    out4 = _run_main(common + ["--auto", "1", "--risk", "0.02"])
    obj4 = json.load(open(live_p, encoding="utf-8"))
    a = [s for s in obj4["portfolio"] if s["id"] == "SUPERTREND_XUSDT_1H"]
    check("PASS 項正常晉升；--risk 0.02（8×）印倍數警告但不擋",
          len(a) == 1 and a[0]["risk_pct"] == 0.02 and "倍" in out4 and obj4["meta"]["lanes"] == 3, out4[-500:])

    out5 = _run_main(["--remove", "--to", "live", "--live-output", live_p, "--auto", "2"])
    obj5 = json.load(open(live_p, encoding="utf-8"))
    baks = [f for f in os.listdir(d) if ".bak-remove-" in f]
    check("--remove --to live：移除 #2、meta.lanes=2、留備份、無 .tmp",
          "[完成] 移除 1 條" in out5 and obj5["meta"]["lanes"] == 2 and len(baks) == 1 and _no_tmp_left(d), (out5[-300:], baks))

    corrupt_p = os.path.join(d, "live_corrupt.json")
    with open(corrupt_p, "w", encoding="utf-8") as f:
        f.write('{"meta": {"approach": "x"}, "portfolio": [{"id": "A"}, {"id": "B"}],}')
    before_c = open(corrupt_p, "rb").read()
    common_c = ["--to", "live", "--state", state_p, "--lanes", lanes_p, "--live-output", corrupt_p, "--show", "all"]
    outc, rc = _run_main_rc(common_c + ["--auto", "1"])
    check("[失敗注入] 壞 JSON + --to live --auto 1 → exit 1、印 [錯誤]、檔案位元不變（不再靜默整檔覆蓋）",
          rc == 1 and "[錯誤]" in outc and "解析失敗" in outc and open(corrupt_p, "rb").read() == before_c, (rc, outc[-300:]))
    outc2, rc2 = _run_main_rc(common_c + ["--auto", "1", "--overwrite"])
    objc = json.load(open(corrupt_p, encoding="utf-8"))
    baks_c = [f for f in os.listdir(d) if "live_corrupt.json.bak-corrupt-" in f]
    check("壞 JSON + --overwrite（顯式裁決）→ 印 [警告]、留 .bak-corrupt（= 原壞檔）、以空集合重寫 1 條",
          rc2 == 0 and "[警告]" in outc2 and len(baks_c) == 1
          and [s["id"] for s in objc["portfolio"]] == ["SUPERTREND_XUSDT_1H"]
          and open(os.path.join(d, baks_c[0]), "rb").read() == before_c, (rc2, baks_c, outc2[-300:]))
    baks_pr = [f for f in os.listdir(d) if "stock_portfolio.json.bak-promote-" in f]
    check("--to live 每次寫入前留 .bak-promote（out3/out4 兩次寫 → 2 份）", len(baks_pr) == 2, baks_pr)

    src_dir = os.path.join(d, "research_out"); os.makedirs(src_dir)
    P = "rsi_n=2 atr_mult=2.0 rr=1.5"
    rows = [_row("PRETTY", status="INVALID", reasons=["FULL_SAMPLE_FIT"], oos_none=True),
            _row("GOOD", t=2.4, n=44, robust=0.61, ev_lcb=0.003),
            _row("WEAK", t=1.3, n=48, robust=0.25, ev_lcb=0.001),
            _row("INS", reasons=["INSUFFICIENT_OOS_TRADES"], n=15, t=2.6, robust=0.7, ev_lcb=0.004)]
    results_p = os.path.join(src_dir, "results.json")
    json.dump(rows, open(results_p, "w", encoding="utf-8"))
    with open(os.path.join(src_dir, "results.csv"), "w", encoding="utf-8-sig", newline="") as f:
        f.write("symbol,interval,strategy,params,oos_n,mt_pass_universe,mt_t_universe\n")
        f.write(f"GOOD,1h,rsi2,{P},44.0,False,4.71\n")
        f.write(f"WEAK,1h,rsi2,{P},99,True,4.71\n")
    out_p = os.path.join(d, "paper", "research_lanes.json")
    out6 = _run_main(["--source", results_p, "--output", out_p, "--auto", "all"])
    obj6 = json.load(open(out_p, encoding="utf-8"))
    ids6 = [s["id"] for s in obj6["portfolio"]]
    check("--to paper：strict 預設只留 GOOD（INVALID/弱者/INS 排除）、mtU=✗ 記進 source、0/1 過 universe 門檻",
          ids6 == ["RSI2_GOOD_1H"] and "mtU=✗" in obj6["portfolio"][0]["source"]
          and obj6["portfolio"][0]["oos"]["mt_pass_universe"] is False and "0/1 過 universe" in out6
          and obj6["_generated"]["preset"] == "strict" and obj6["_generated"]["sort_by"] == "ev_lcb"
          and obj6["_generated"]["include_hard_rejected"] is False
          and obj6["portfolio"][0]["risk_pct"] == 0.0025 and _no_tmp_left(os.path.dirname(out_p)), (ids6, out6[-500:]))
    check("--to paper：表頭分項計數 + 提示可覆寫筆數（INVALID 1 / INSUFFICIENT 1；其中 1 筆可加 --include-hard-rejected）",
          "INVALID 1" in out6 and "INSUFFICIENT_OOS_TRADES 1" in out6 and "其中 1 筆為 VALID +" in out6
          and "--include-hard-rejected" in out6 and "RSI2_INS_1H" not in out6, out6[:700])
    out7 = _run_main(["--source", results_p, "--output", out_p, "--preset", "moderate", "--auto", "q"])
    check("--preset moderate：印『低於 README 門檻』警告、WEAK 進候選、INS 仍不見、--auto q 不寫檔",
          "低於 README 門檻" in out7 and "RSI2_WEAK_1H" in out7 and "RSI2_INS_1H" not in out7 and "[取消]" in out7
          and [s["id"] for s in json.load(open(out_p, encoding="utf-8"))["portfolio"]] == ["RSI2_GOOD_1H"], out7[-400:])
    check("[失敗注入] WEAK 的 csv oos_n 不符 → 印 [WARN] 疑似不同批、WEAK mtU 維持 ?（不灌別批的 ✓）",
          "疑似不同批" in out7 and "1 筆 params/oos_n 不符" in out7
          and "?" in out7.split("RSI2_WEAK_1H")[1].split("\n")[0] and "1 筆無 mtU 資料" in out7, out7[:900])
    out10 = _run_main(["--source", results_p, "--output", out_p, "--preset", "loose", "--min-oos-n", "5", "--auto", "q"])
    check("--min-oos-n 5（<20）→ 印『此門檻無效』提示（n<20 已被 INSUFFICIENT_OOS_TRADES 硬排除）",
          "min_oos_n=5 < 20" in out10 and "此門檻無效" in out10 and "RSI2_INS_1H" not in out10, out10[:700])
    out8 = _run_main(["--source", results_p, "--output", out_p, "--preset", "moderate", "--include-hard-rejected", "--auto", "1"])
    obj8 = json.load(open(out_p, encoding="utf-8"))
    ids8 = [s["id"] for s in obj8["portfolio"]]
    ins8 = [s for s in obj8["portfolio"] if s["id"] == "RSI2_INS_1H"]
    check("--include-hard-rejected + moderate --auto 1：INS 紅列（HARD:）、印『⚠ 覆寫硬排除（使用者裁決）』、寫入並留痕",
          "HARD:INSUFFICIENT_OOS_TRADES" in out8 and "⚠ 覆寫硬排除（使用者裁決）: RSI2_INS_1H[INSUFFICIENT_OOS_TRADES]" in out8
          and ids8 == ["RSI2_GOOD_1H", "RSI2_INS_1H"] and len(ins8) == 1
          and ins8[0]["oos"]["hard_reject_override"] == "INSUFFICIENT_OOS_TRADES"
          and "hard_reject_override=INSUFFICIENT_OOS_TRADES" in ins8[0]["source"]
          and obj8["_generated"]["include_hard_rejected"] is True
          and "hard_reject_override" not in obj8["portfolio"][0]["oos"], (ids8, out8[-600:]))
    check("--include-hard-rejected 表頭：[覆寫] 行印可覆寫筆數與進候選筆數", "[覆寫] --include-hard-rejected" in out8 and "共 1 筆改為紅色列出，其中 1 筆過數值門檻" in out8, out8[:800])
    bad_out = os.path.join(d, "bad_lanes.json")
    with open(bad_out, "w", encoding="utf-8") as f:
        f.write("{oops")
    outp, rcp = _run_main_rc(["--source", results_p, "--output", bad_out, "--auto", "all"])
    check("[失敗注入] --to paper 目標檔壞 JSON + --auto all → exit 1、檔案不變",
          rcp == 1 and "[錯誤]" in outp and open(bad_out, encoding="utf-8").read() == "{oops", (rcp, outp[-300:]))


def test_bot_dir_env(tmp):
    print("\n── L. QR_BOT_DIR 覆寫（三檔一致；未設時預設逐字不變）──")
    default_bot = grl.BOT_DIR
    expected_default = os.path.join(os.path.expanduser("~"), "source", "repos", "CryptoTrade", "CryptoTrade_papertrade")
    had = "QR_BOT_DIR" in os.environ
    old = os.environ.get("QR_BOT_DIR")
    try:
        os.environ.pop("QR_BOT_DIR", None)
        importlib.reload(grl)
        check("未設 QR_BOT_DIR → BOT_DIR = 既有預設（逐字）",
              grl.BOT_DIR == expected_default and grl._BOT_ROOT == grl.BOT_DIR
              and grl.DEFAULT_OUTPUT == os.path.join(expected_default, "paper_trade", "research_lanes.json")
              and grl.DEFAULT_STATE_PATH == os.path.join(expected_default, "logs", "live_paper_state.json"), grl.BOT_DIR)
        os.environ["QR_BOT_DIR"] = tmp
        importlib.reload(grl)
        import lane_cli, pnl_dashboard
        importlib.reload(pnl_dashboard); importlib.reload(lane_cli)
        check("QR_BOT_DIR 覆寫 → gen_research_lanes 三個預設路徑跟著走",
              grl.BOT_DIR == tmp and grl.DEFAULT_OUTPUT.startswith(tmp) and grl.DEFAULT_STATE_PATH.startswith(tmp))
        check("QR_BOT_DIR 覆寫 → lane_cli.BOT_DIR / PAPER_LOG 跟著走",
              lane_cli.BOT_DIR == tmp and lane_cli.PAPER_LOG == os.path.join(tmp, "logs", "live_paper_log.jsonl"))
        check("QR_BOT_DIR 覆寫 → pnl_dashboard.BOT_DIR / LIVE_LOG 跟著走",
              pnl_dashboard.BOT_DIR == tmp and pnl_dashboard.LIVE_LOG == os.path.join(tmp, "logs", "live_real_log.jsonl"))
        check("pnl_dashboard 亦有原子寫 helper（含 os.replace）",
              callable(getattr(pnl_dashboard, "_atomic_write_text", None)))
    finally:
        if had:
            os.environ["QR_BOT_DIR"] = old
        else:
            os.environ.pop("QR_BOT_DIR", None)
        importlib.reload(grl)
        try:
            import lane_cli, pnl_dashboard
            importlib.reload(pnl_dashboard); importlib.reload(lane_cli)
        except Exception:
            pass
    check("還原後 BOT_DIR 回到測試前的值", grl.BOT_DIR == default_bot)


def main():
    print("=" * 78)
    print(" test_gen_research_lanes — R2：候選篩選與 paper→live 晉升工具門檻/衛生回歸")
    print("=" * 78)
    tmp = tempfile.mkdtemp(prefix="r2_grl_")
    try:
        test_defaults()
        test_filter()
        test_sort()
        test_mt_universe(tmp)
        ranked = test_paper_candidates()
        test_select(ranked)
        test_warnings()
        test_promote()
        test_atomic_and_meta(tmp)
        test_load_paper_log(tmp)
        test_end_to_end(tmp)
        test_bot_dir_env(tmp)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    n_pass = sum(1 for _, ok in RESULTS if ok)
    n_tot = len(RESULTS)
    print("\n" + "=" * 78)
    print(f" selftest: {n_pass}/{n_tot} 通過")
    print("=" * 78)
    if n_pass != n_tot:
        print("有測項未過：" + ", ".join(name for name, ok in RESULTS if not ok))
        print("結論: FAILED [X]")
        return 1
    print("結論: OK")
    return 0


if __name__ == "__main__":
    sys.exit(main())
