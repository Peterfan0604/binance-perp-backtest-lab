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


def _strip(s):
    import re
    return re.sub(r"\x1b\[[0-9;]*m", "", s)


def _cell(out, lane_id, name, width, off=0):
    lines = _strip(out).splitlines()
    hdr = next(l for l in lines if "Lane ID" in l)
    row = next(l for l in lines if lane_id in l)
    i = hdr.index(name) + off
    return row[i:i + width].strip()


_PPC_GOOD = {"ok": True, "maxdd_before": 0.12, "maxdd_after": 0.15, "sharpe_before": 1.1, "sharpe_after": 0.9,
             "heat_after": 0.08, "lev_capped_lanes": ["EMA_CROSS_XUSDT_1h"], "corr_max_with_existing": 0.42,
             "warnings": ["heat 0.08 接近 cap 0.10"], "error": None}


@contextlib.contextmanager
def _fake_ppc(result=None, raise_exc=False):
    import types
    mod = types.ModuleType("promotion_portfolio_check")
    mod.calls = []

    def check_(spec, champion_path):
        mod.calls.append((spec, champion_path))
        if raise_exc:
            raise RuntimeError("boom")
        return result
    mod.check = check_
    had = "promotion_portfolio_check" in sys.modules
    old = sys.modules.get("promotion_portfolio_check")
    sys.modules["promotion_portfolio_check"] = mod
    try:
        yield mod
    finally:
        if had:
            sys.modules["promotion_portfolio_check"] = old
        else:
            sys.modules.pop("promotion_portfolio_check", None)


def _imports_of(fname):
    import ast
    tree = ast.parse(open(os.path.join(BASE, fname), encoding="utf-8").read())
    mods = set()
    for n in ast.walk(tree):
        if isinstance(n, ast.Import):
            mods |= {a.name.split(".")[0] for a in n.names}
        elif isinstance(n, ast.ImportFrom) and n.module:
            mods.add(n.module.split(".")[0])
    return mods


def test_evidence_fields():
    print("\n── M. plc/liq/mh/exit/persist 顯示（有鍵/無鍵）與 strict 證據門檻（require_placebo / require_ci）──")
    a = grl.build_parser().parse_args([])
    check("--no-require-placebo / --no-require-ci 預設 False", a.no_require_placebo is False and a.no_require_ci is False)
    check("PRESET_GATES：strict 要求 placebo + CI；moderate / loose 不要求",
          grl.PRESET_GATES["strict"] == dict(require_placebo=True, require_ci=True)
          and grl.PRESET_GATES["moderate"] == dict(require_placebo=False, require_ci=False)
          and grl.PRESET_GATES["loose"] == dict(require_placebo=False, require_ci=False), grl.PRESET_GATES)
    check("PRESETS（數值門檻）鍵集合不變（證據門檻分開放 PRESET_GATES；A 段等式仍成立）",
          set(grl.PRESETS["strict"]) == {"min_oos_n", "min_tstat", "min_robust", "ev_lcb_positive", "min_wr", "max_mdd"})
    f = grl.resolve_filters(a)
    check("resolve_filters(strict 預設) → require_placebo=True、require_ci=True",
          f["require_placebo"] is True and f["require_ci"] is True, f)
    f2 = grl.resolve_filters(grl.build_parser().parse_args(["--no-require-placebo", "--no-require-ci"]))
    check("--no-require-placebo / --no-require-ci → 兩門檻關", f2["require_placebo"] is False and f2["require_ci"] is False)
    f3 = grl.resolve_filters(grl.build_parser().parse_args(["--preset", "moderate"]))
    check("moderate → 兩門檻本就關（低於門檻的觀察 preset）", f3["require_placebo"] is False and f3["require_ci"] is False)

    check("placebo_state：True / False / None / 缺鍵 / 字串 'True' / 非 dict → True / False / None / None / None / None",
          grl.placebo_state(_row("A", placebo_pass=True)) is True and grl.placebo_state(_row("A", placebo_pass=False)) is False
          and grl.placebo_state(_row("A", placebo_pass=None)) is None and grl.placebo_state(_row("A")) is None
          and grl.placebo_state(_row("A", placebo_pass="True")) is None and grl.placebo_state("x") is None)
    check("placebo_mark ✓ / ✗ / -",
          (grl.placebo_mark(_row("A", placebo_pass=True)), grl.placebo_mark(_row("A", placebo_pass=False)),
           grl.placebo_mark(_row("A"))) == ("✓", "✗", "-"))
    check("liquidity_tier：liquid / thin / 其他 / 缺 → liquid / thin / None / None",
          grl.liquidity_tier(_row("A", liquidity_tier="liquid")) == "liquid"
          and grl.liquidity_tier(_row("A", liquidity_tier="thin")) == "thin"
          and grl.liquidity_tier(_row("A", liquidity_tier="medium")) is None and grl.liquidity_tier(_row("A")) is None)
    r_ci_f = _row("A"); r_ci_f["oos"]["ci_excludes_zero"] = False
    r_ci_m = _row("A"); del r_ci_m["oos"]["ci_excludes_zero"]
    r_ci_n = _row("A"); r_ci_n["oos"]["ci_excludes_zero"] = None
    check("ci_excludes_zero：True → True；False / 缺鍵 / None / oos=None → False",
          grl.ci_excludes_zero(_row("A")) and not grl.ci_excludes_zero(r_ci_f) and not grl.ci_excludes_zero(r_ci_m)
          and not grl.ci_excludes_zero(r_ci_n) and not grl.ci_excludes_zero(_row("A", oos_none=True)))
    check("max_hold_of：24 → 24；36.0 → 36；缺 / None / 0 / -5 / True / NaN → 48",
          grl.max_hold_of(_row("A", max_hold_bars=24)) == 24 and grl.max_hold_of(_row("A", max_hold_bars=36.0)) == 36
          and grl.max_hold_of(_row("A")) == 48 and grl.max_hold_of(_row("A", max_hold_bars=None)) == 48
          and grl.max_hold_of(_row("A", max_hold_bars=0)) == 48 and grl.max_hold_of(_row("A", max_hold_bars=-5)) == 48
          and grl.max_hold_of(_row("A", max_hold_bars=True)) == 48
          and grl.max_hold_of(_row("A", max_hold_bars=float("nan"))) == 48)
    check("exit_mode_of：trail_tp；exit 缺 / None → '-'",
          grl.exit_mode_of(_row("A", exit={"exit_mode": "trail_tp"})) == "trail_tp"
          and grl.exit_mode_of({"exit": None}) == "-" and grl.exit_mode_of({}) == "-")

    pretty_fail = _row("PLCFAIL", n=60, t=4.0, robust=0.9, ev_lcb=0.02, placebo_pass=False)
    plc_ok      = _row("PLCOK", placebo_pass=True)
    plc_none    = _row("PLCNONE")
    got = _filt([pretty_fail, plc_ok, plc_none], require_placebo=True)
    check("[失敗注入] strict + require_placebo：placebo_pass=False 且數字漂亮（t=4）→ 必拒；True / None（未跑）進來",
          _ids(got) == ["PLCOK", "PLCNONE"], _ids(got))
    check("[負控] require_placebo=False → PLCFAIL 進來且排第一（證明擋的是 placebo，不是數字）",
          _ids(_filt([pretty_fail, plc_ok, plc_none], require_placebo=False)) == ["PLCFAIL", "PLCOK", "PLCNONE"])
    check("缺省（既有呼叫方式不帶 require_*）= 舊行為位元相同：PLCFAIL 進來",
          _ids(_filt([pretty_fail, plc_ok])) == ["PLCFAIL", "PLCOK"])
    check("require_placebo 對 None 不擋（None ≠ False；由表尾「⚠ 未跑 placebo」提示）",
          _ids(_filt([plc_none], require_placebo=True)) == ["PLCNONE"])
    ci_pretty = _row("CIFAIL", n=60, t=4.0, robust=0.9, ev_lcb=0.02); ci_pretty["oos"]["ci_excludes_zero"] = False
    ci_miss   = _row("CIMISS", ev_lcb=0.01); del ci_miss["oos"]["ci_excludes_zero"]
    got_ci = _filt([ci_pretty, ci_miss, plc_ok], require_ci=True)
    check("[失敗注入] require_ci：ci_excludes_zero=False（t=4 也拒）/ 缺鍵 → 拒；True 進來", _ids(got_ci) == ["PLCOK"], _ids(got_ci))
    check("[負控] require_ci=False → 三筆都進來",
          _ids(_filt([ci_pretty, ci_miss, plc_ok], require_ci=False)) == ["CIFAIL", "CIMISS", "PLCOK"])
    check("兩門檻同時：只有 placebo True 且 CI True 的列留下",
          _ids(_filt([pretty_fail, ci_pretty, plc_ok, plc_none], require_placebo=True, require_ci=True)) == ["PLCOK", "PLCNONE"])

    have = _row("HAVE", placebo_pass=True, liquidity_tier="thin", max_hold_bars=24,
                exit={"exit_mode": "trail_tp", "be_trigger": 1.0, "trail_k": 3.0})
    fail = _row("FAIL", placebo_pass=False, liquidity_tier="liquid")
    none = _row("NONE")
    have["persist_prev"], fail["persist_prev"] = True, False
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        grl.print_table([(1, have), (2, fail), (3, none)], set(), 30, runs_footer="  RUNS-FOOTER-LINE")
    out = buf.getvalue()
    hdr = next(l for l in _strip(out).splitlines() if "Lane ID" in l)
    check("表頭含 plc / liq / pstab / mh / exit / persist 欄（mtU 仍在）",
          all(h in hdr for h in ("mtU", "plc", "liq", "pstab", "mh", "exit", "persist")), hdr)
    check("有鍵列：plc ✓、liq thin、mh 24、exit trail_tp、persist ✓",
          _cell(out, "RSI2_HAVE_1H", "plc", 3) == "✓" and _cell(out, "RSI2_HAVE_1H", "liq", 6) == "thin"
          and _cell(out, "RSI2_HAVE_1H", "mh", 3, off=-1) == "24" and _cell(out, "RSI2_HAVE_1H", "exit", 8) == "trail_tp"
          and _cell(out, "RSI2_HAVE_1H", "persist", 7) == "✓",
          [_cell(out, "RSI2_HAVE_1H", n, w, o) for n, w, o in (("plc", 3, 0), ("liq", 6, 0), ("mh", 3, -1), ("exit", 8, 0), ("persist", 7, 0))])
    check("placebo ✗ 列：plc ✗、liq liquid、mh 48、exit fixed、persist ✗",
          _cell(out, "RSI2_FAIL_1H", "plc", 3) == "✗" and _cell(out, "RSI2_FAIL_1H", "liq", 6) == "liquid"
          and _cell(out, "RSI2_FAIL_1H", "mh", 3, off=-1) == "48" and _cell(out, "RSI2_FAIL_1H", "exit", 8) == "fixed"
          and _cell(out, "RSI2_FAIL_1H", "persist", 7) == "✗")
    check("無鍵列：plc - / liq - / persist -（不擋、不炸）",
          _cell(out, "RSI2_NONE_1H", "plc", 3) == "-" and _cell(out, "RSI2_NONE_1H", "liq", 6) == "-"
          and _cell(out, "RSI2_NONE_1H", "persist", 7) == "-" and _cell(out, "RSI2_NONE_1H", "mh", 3, off=-1) == "48")
    check("表尾：⚠ 未跑 placebo 1/3、thin WARN 點名 RSI2_HAVE_1H + tca_slippage、runs_footer 原樣印出、mtU 統計仍在",
          "⚠ 未跑 placebo：1/3 筆 placebo_pass=None" in out and "placebo_gate.py --runs 20" in out
          and "[WARN] 薄流動性（thin）1 筆：RSI2_HAVE_1H" in out and "tca_slippage" in out
          and "RUNS-FOOTER-LINE" in out and "過 universe 級多重檢定門檻" in out, _strip(out)[-700:])
    check("plc ✗ 列紅色（ANSI 31）、thin 黃色（ANSI 33）",
          "\033[31m ✗ \033[0m" in out and "\033[33mthin  \033[0m" in out)
    buf2 = io.StringIO()
    with contextlib.redirect_stdout(buf2):
        grl.print_table([(1, have), (2, fail)], set(), 30)
    check("全部有跑 placebo → 印「placebo：✓ 1 / ✗ 1」、無 ⚠ 未跑、無 runs_footer",
          "placebo：✓ 1 / ✗ 1" in buf2.getvalue() and "未跑 placebo" not in buf2.getvalue()
          and "RUNS-FOOTER" not in buf2.getvalue())
    buf3 = io.StringIO()
    with contextlib.redirect_stdout(buf3):
        grl.print_table([], set(), 30, runs_footer="  RUNS-FOOTER-LINE")
    check("空候選：不炸、仍印 runs_footer", "RUNS-FOOTER-LINE" in buf3.getvalue())
    same = _row("SAME", placebo_pass=True); same["persist_prev"] = True; same["persist_prev_same_params"] = True
    moved = _row("MOVED", placebo_pass=True); moved["persist_prev"] = True; moved["persist_prev_same_params"] = False
    buf4 = io.StringIO()
    with contextlib.redirect_stdout(buf4):
        grl.print_table([(1, same), (2, moved)], set(), 30)
    check("persist 欄：同邊且 params 相同 → ✓✓（綠）；同邊但格點移動 → ✓（綠）；persist_mark 對應",
          _cell(buf4.getvalue(), "RSI2_SAME_1H", "persist", 7) == "✓✓" and _cell(buf4.getvalue(), "RSI2_MOVED_1H", "persist", 7) == "✓"
          and grl.persist_mark(same) == "✓✓" and grl.persist_mark(moved) == "✓"
          and ("\033[32m" + f"{'✓✓':^7}" + "\033[0m") in buf4.getvalue() and ("\033[32m" + f"{'✓':^7}" + "\033[0m") in buf4.getvalue(),
          _strip(buf4.getvalue())[-400:])


def test_result_to_lane_evidence(tmp):
    print("\n── N. result_to_lane：max_hold_bars 取列值、hypothesis 優先序、[strategy]/[family] 前綴、AST 讀 STRATEGIES ──")
    smeta = {"rsi2": {"hypothesis": "策略庫假設：RSI2 順大勢抓短回檔，回檔後均值回歸",
                      "expected_regime": "range-in-trend", "failure_regime": "crash"}}
    r_row = _row("ROW", max_hold_bars=24, placebo_pass=True, liquidity_tier="thin",
                 hypothesis="列自帶假設：引擎抄自 STRATEGIES 的文字十個字以上",
                 expected_regime="row-regime", failure_regime="row-fail")
    r_row["persist_prev"] = True
    lane = grl.result_to_lane(r_row, 1, 0.0025, strategy_meta=smeta)
    check("max_hold_bars 取列值 24（不再寫死 48）", lane["max_hold_bars"] == 24, lane["max_hold_bars"])
    check("列自帶三鍵優先於 STRATEGIES：hypothesis 前綴 [strategy]、內容 = 列的；regime = 列的",
          lane["hypothesis"] == "[strategy] 列自帶假設：引擎抄自 STRATEGIES 的文字十個字以上"
          and lane["expected_regime"] == "row-regime" and lane["failure_regime"] == "row-fail", lane["hypothesis"])
    check("source 含 plc=✓ liq=thin persist=✓；oos 帶 placebo_pass / liquidity_tier / persist_prev / ci_excludes_zero",
          "plc=✓ liq=thin persist=✓" in lane["source"] and lane["oos"]["placebo_pass"] is True
          and lane["oos"]["liquidity_tier"] == "thin" and lane["oos"]["persist_prev"] is True
          and lane["oos"]["ci_excludes_zero"] is True, lane["source"])
    r_pp = _row("PP"); r_pp["persist_prev"] = True; r_pp["persist_prev_same_params"] = True
    lane_pp = grl.result_to_lane(r_pp, 1, 0.0025, strategy_meta=smeta)
    check("persist_prev_same_params=True → source persist=✓✓、oos.persist_prev_same_params True；鍵未設 → oos 記 None（不炸）",
          "persist=✓✓" in lane_pp["source"] and lane_pp["oos"]["persist_prev_same_params"] is True
          and "persist_prev_same_params" in lane["oos"] and lane["oos"]["persist_prev_same_params"] is None, lane_pp["source"])
    lane2 = grl.result_to_lane(_row("STRAT"), 2, 0.0025, strategy_meta=smeta)
    check("列無三鍵 → 取 STRATEGIES[rsi2]：前綴 [strategy]、regime 來自策略庫",
          lane2["hypothesis"] == "[strategy] 策略庫假設：RSI2 順大勢抓短回檔，回檔後均值回歸"
          and lane2["expected_regime"] == "range-in-trend" and lane2["failure_regime"] == "crash", lane2["hypothesis"])
    check("max_hold 缺 → 48；source 記 plc=- liq=- persist=-；oos 對應 None（無鍵不炸）",
          lane2["max_hold_bars"] == 48 and "plc=- liq=- persist=-" in lane2["source"]
          and lane2["oos"]["placebo_pass"] is None and lane2["oos"]["liquidity_tier"] is None
          and lane2["oos"]["persist_prev"] is None, lane2["source"])
    lane3 = grl.result_to_lane(_row("FAM"), 3, 0.0025, strategy_meta={})
    fam = grl.FAMILY_HYPOTHESIS["mean_reversion"]
    check("列無、策略庫無 → family 模板：前綴 [family]（不是 [auto]），內容 = 模板去 [auto]；regime = 模板",
          lane3["hypothesis"] == "[family] " + fam["hypothesis"][len("[auto] "):]
          and lane3["expected_regime"] == fam["expected_regime"] and lane3["failure_regime"] == fam["failure_regime"],
          lane3["hypothesis"])
    vals, srcs = grl.resolve_hypothesis(r_row, smeta)
    check("[失敗注入] resolve_hypothesis 三鍵來源皆 row、內容不含策略庫文字（優先序反轉必紅）",
          srcs == {"hypothesis": "row", "expected_regime": "row", "failure_regime": "row"}
          and vals["hypothesis"].endswith("列自帶假設：引擎抄自 STRATEGIES 的文字十個字以上")
          and "RSI2 順大勢" not in vals["hypothesis"] and vals["expected_regime"] == "row-regime", (srcs, vals))
    r_mix = _row("MIX", hypothesis="只有假設在列上，其他兩鍵缺")
    vals_m, srcs_m = grl.resolve_hypothesis(r_mix, {"rsi2": {"expected_regime": "strat-regime"}})
    check("逐鍵優先序：hypothesis=row / expected_regime=strategy / failure_regime=family",
          srcs_m == {"hypothesis": "row", "expected_regime": "strategy", "failure_regime": "family"}
          and vals_m["expected_regime"] == "strat-regime" and vals_m["failure_regime"] == fam["failure_regime"]
          and vals_m["hypothesis"] == "[strategy] 只有假設在列上，其他兩鍵缺", (srcs_m, vals_m))
    check("列值空白 / None 視為缺（退到下一層）",
          grl.resolve_hypothesis(_row("E", hypothesis="   "), smeta)[1]["hypothesis"] == "strategy"
          and grl.resolve_hypothesis(_row("E", hypothesis=None), {})[1]["hypothesis"] == "family")
    check("未知策略且無策略庫 → _DEFAULT_HYPOTHESIS，前綴 [family]",
          grl.resolve_hypothesis({"strategy": "zzz"}, {})[0]["hypothesis"].startswith("[family] 未歸類家族"))
    check("hypothesis_source：[strategy] / [family] / [auto] / 人工 / None → strategy / family / auto / None / None",
          (grl.hypothesis_source("[strategy] x"), grl.hypothesis_source("[family] x"), grl.hypothesis_source("[auto] x"),
           grl.hypothesis_source("人工寫的"), grl.hypothesis_source(None)) == ("strategy", "family", "auto", None, None))
    check("_retag 換前綴、不重複前綴",
          grl._retag("[auto] abc", "[family] ") == "[family] abc" and grl._retag("[strategy] abc", "[strategy] ") == "[strategy] abc"
          and grl._retag("abc", "[family] ") == "[family] abc" and grl._retag(None, "[family] ") == "[family] ")
    p = grl.promote_lane(lane3, 0.01)
    check("promote_lane 保留 result_to_lane 填的 [family] hypothesis（不覆蓋成 [auto]）；舊 spec 無三鍵仍 [auto]（H 段）",
          p["hypothesis"] == lane3["hypothesis"] and grl.promote_lane(_spec("X_Y_1H", "YUSDT"), 0.01)["hypothesis"].startswith("[auto] "))
    import champion_promotion_gate as cpg
    check("三種來源的 lane spec 皆過 champion_promotion_gate READY",
          all(cpg.gate_check(l)[0] == "READY" for l in (lane, lane2, lane3)))
    wl = _module_const("qr_core.py", "SPEC_KEYS_WHITELIST")
    check("result_to_lane 新 spec 鍵 ⊆ qr_core.SPEC_KEYS_WHITELIST（bot 載入 research_lanes 不會被 assert_spec_keys 拒）",
          wl is not None and set(lane) <= set(wl), sorted(set(lane) - set(wl or [])))
    fake = os.path.join(tmp, "fake_strategies.py")
    with open(fake, "w", encoding="utf-8") as f:
        f.write('X = "not-a-literal"\nOTHER = {"rsi2": dict(hypothesis="別的 dict，不該被讀到")}\nSTRATEGIES = {\n'
                '    "rsi2": dict(fn=None, family="均值回歸", hypothesis="AST 假設一：字面值十個字以上",\n'
                '                 expected_regime="range", failure_regime="trend", grid=dict(a=[1])),\n'
                '    "donchian": {"fn": None, "hypothesis": "AST 假設二：字典字面值也要能讀", "expected_regime": "trend",\n'
                '                 "failure_regime": "range"},\n'
                '    "squeeze": dict(fn=None, hypothesis=X, expected_regime="lowvol", failure_regime=""),\n'
                '    "wick_rsi": dict(fn=None),\n'
                '}\n')
    m = grl.load_strategy_meta(fake)
    check("load_strategy_meta：dict(...) 關鍵字與 {...} 字面值都讀到；非字面值 / 空字串鍵不收；無三鍵的策略不出現；只讀 STRATEGIES",
          m.get("rsi2") == {"hypothesis": "AST 假設一：字面值十個字以上", "expected_regime": "range", "failure_regime": "trend"}
          and m.get("donchian", {}).get("hypothesis") == "AST 假設二：字典字面值也要能讀"
          and m.get("squeeze") == {"expected_regime": "lowvol"} and "wick_rsi" not in m
          and "別的 dict" not in json.dumps(m, ensure_ascii=False), m)
    bad = os.path.join(tmp, "bad_strat.py")
    with open(bad, "w", encoding="utf-8") as f:
        f.write("STRATEGIES = {\n")
    check("load_strategy_meta：檔缺 / 語法壞 → {}（不拋）",
          grl.load_strategy_meta(os.path.join(tmp, "nope.py")) == {} and grl.load_strategy_meta(bad) == {})
    real = grl.load_strategy_meta()
    check("真實 qr_strategies.py 可靜態解析（引擎 E 補鍵後自動生效；未補時為 {}）",
          isinstance(real, dict) and all(set(v) <= set(grl.HYPO_KEYS) for v in real.values()), real)
    check("gen_research_lanes 不 import qr_strategies / qr_data / qr_engine / qr_core（離線鐵律：qr_data import 期會打幣安）",
          not {m_ for m_ in _imports_of("gen_research_lanes.py") if m_.startswith("qr_")}, _imports_of("gen_research_lanes.py"))
    check("strategy_meta_cached 回 dict 且同物件（process 內快取）",
          isinstance(grl.strategy_meta_cached(), dict) and grl.strategy_meta_cached() is grl.strategy_meta_cached())


def _check_sig(path):
    import ast
    try:
        tree = ast.parse(open(path, encoding="utf-8").read())
    except Exception as e:
        return False, type(e).__name__
    for n in tree.body:
        if isinstance(n, ast.FunctionDef) and n.name == "check":
            a = n.args
            names = [x.arg for x in a.posonlyargs + a.args]
            n_req = len(names) - len(a.defaults)
            kw_req = [k.arg for k, d in zip(a.kwonlyargs, a.kw_defaults) if d is None]
            desc = f"check({', '.join(names)}) 必填 {n_req}、kw-only 必填 {kw_req}"
            return (names[:2] == ["candidate_spec", "champion_path"] and n_req == 2 and not kw_req), desc
    return False, "no top-level def check"


def test_portfolio_check_wiring(tmp):
    print("\n── O. portfolio_check_advice：check(spec, champion_path) 接線、ok=False / 拋例外 / 模組缺 → 不擋；真簽章 AST；universe_mode 護欄 ──")
    spec = _spec("SUPERTREND_XUSDT_1H", "XUSDT")
    with _fake_ppc(_PPC_GOOD) as mod:
        res = grl.portfolio_check_advice(spec, "/x/champ.json")
        check("check(spec, champion_path) 被呼叫、參數原樣、回傳原 dict",
              res is _PPC_GOOD and mod.calls == [(spec, "/x/champ.json")], mod.calls)
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            grl.print_portfolio_check("SUPERTREND_XUSDT_1H", res)
        out = _strip(buf.getvalue())
        check("印 maxdd 前/後、sharpe 前/後、heat_after、corr_max、lev_capped_lanes、warnings（⚠）、advisory 註",
              "maxdd 0.12 → 0.15" in out and "sharpe 1.1 → 0.9" in out and "heat_after=0.08" in out
              and "corr_max=0.42" in out and "lev_capped_lanes: EMA_CROSS_XUSDT_1h" in out
              and "⚠ heat 0.08 接近 cap 0.10" in out and "advisory" in out, out)
        check("warnings 非空 → 黃色（ANSI 33）", "\033[33m        ⚠ heat 0.08 接近 cap 0.10\033[0m" in buf.getvalue())
    with _fake_ppc({"ok": False, "maxdd_before": None, "maxdd_after": None, "sharpe_before": None, "sharpe_after": None,
                    "heat_after": 0.0, "lev_capped_lanes": [], "corr_max_with_existing": None, "warnings": [],
                    "error": "data_cache 缺 XUSDT 1h"}):
        res = grl.portfolio_check_advice(spec, "p")
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            grl.print_portfolio_check("SUPERTREND_XUSDT_1H", res)
        check("ok=False → 一行原因（含 error 字串）、標 advisory 不擋、不印數字列",
              "未執行（data_cache 缺 XUSDT 1h）" in buf.getvalue() and "不擋" in buf.getvalue()
              and "maxdd" not in buf.getvalue(), buf.getvalue())
    with _fake_ppc(None, raise_exc=True):
        res = grl.portfolio_check_advice(spec, "p")
        check("check() 拋例外 → ok=False + error 含 RuntimeError（絕不拋）", res["ok"] is False and "RuntimeError" in res["error"], res)
    with _fake_ppc("not-a-dict"):
        check("check() 回傳非 dict → ok=False", grl.portfolio_check_advice(spec, "p")["ok"] is False)
    had = "promotion_portfolio_check" in sys.modules
    old = sys.modules.get("promotion_portfolio_check")
    sys.modules["promotion_portfolio_check"] = None
    try:
        res = grl.portfolio_check_advice(spec, "p")
    finally:
        if had:
            sys.modules["promotion_portfolio_check"] = old
        else:
            sys.modules.pop("promotion_portfolio_check", None)
    check("模組缺（sys.modules=None 模擬 ImportError）→ ok=False、error 含 ImportError/ModuleNotFound、不拋",
          res["ok"] is False and ("ImportError" in res["error"] or "ModuleNotFound" in res["error"]), res)
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        grl.print_portfolio_check("X", None)
        grl.print_portfolio_check("X", {"ok": True})
    check("print_portfolio_check(None) 不炸；ok=True 但值全缺 → 印 -",
          "不可用" in buf.getvalue() and "maxdd - → -" in buf.getvalue() and "heat_after=-" in buf.getvalue(), buf.getvalue())
    with _fake_ppc({"ok": False, "error": "boom-sig"}):
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            grl.print_portfolio_check("X", grl.portfolio_check_advice(spec, "p"))
        check("ok=False → 「未執行（原因）→ advisory，不擋」整行黃色（ANSI 33），非灰",
              "\033[33m      [組合層檢查] 未執行（boom-sig）→ advisory，不擋\033[0m" in buf.getvalue(), repr(buf.getvalue()))
    real_ppc = os.path.join(BASE, "promotion_portfolio_check.py")
    if os.path.exists(real_ppc):
        check("真 promotion_portfolio_check.check 簽章 = (candidate_spec, champion_path, 其餘皆有預設、無必填 kw-only)（AST，不 import；漂移即紅）",
              _check_sig(real_ppc)[0], _check_sig(real_ppc)[1])
    else:
        print("  SKIP 真 promotion_portfolio_check.py 不存在 → 簽章案略過（不計 PASS）")
    sw = os.path.join(tmp, "ppc_swapped.py")
    with open(sw, "w", encoding="utf-8") as f:
        f.write("def check(champion_path, candidate_spec, lev_cap=5.0):\n    return {}\n")
    kw = os.path.join(tmp, "ppc_kwonly.py")
    with open(kw, "w", encoding="utf-8") as f:
        f.write("def check(candidate_spec, champion_path, *, lev_cap):\n    return {}\n")
    extra = os.path.join(tmp, "ppc_extra_req.py")
    with open(extra, "w", encoding="utf-8") as f:
        f.write("def check(candidate_spec, champion_path, lev_cap):\n    return {}\n")
    ok_f = os.path.join(tmp, "ppc_ok.py")
    with open(ok_f, "w", encoding="utf-8") as f:
        f.write("import os\ndef helper():\n    pass\ndef check(candidate_spec, champion_path, lev_cap=5.0, heat_cap=0.10, cache_dir=None):\n    return {}\n")
    check("[負控] 簽章檢查器：對調位置 / 必填 kw-only / 第三個必填 / 檔缺 → 不符；合規合成檔 → 符",
          not _check_sig(sw)[0] and not _check_sig(kw)[0] and not _check_sig(extra)[0]
          and not _check_sig(os.path.join(tmp, "nope_ppc.py"))[0] and _check_sig(ok_f)[0],
          (_check_sig(sw), _check_sig(kw), _check_sig(extra), _check_sig(ok_f)))
    qd_dyn, qd_sta = os.path.join(tmp, "qd_dynamic.py"), os.path.join(tmp, "qd_static.py")
    qd_miss, qd_lit = os.path.join(tmp, "qd_nokey.py"), os.path.join(tmp, "qd_literal.py")
    with open(qd_dyn, "w", encoding="utf-8") as f:
        f.write('import os\nCONFIG = dict(\n    symbols=["XAUUSDT"],\n    universe_mode="dynamic",  # x\n    lcb_z=1.0,\n)\n')
    with open(qd_sta, "w", encoding="utf-8") as f:
        f.write('CONFIG = dict(symbols=["XAUUSDT"], universe_mode="static")\n')
    with open(qd_miss, "w", encoding="utf-8") as f:
        f.write('CONFIG = dict(symbols=["XAUUSDT"], lcb_z=1.0)\n')
    with open(qd_lit, "w", encoding="utf-8") as f:
        f.write('OTHER = {"universe_mode": "static"}\nCONFIG = {"symbols": [], "universe_mode": "dynamic"}\n')
    check("qr_data_universe_mode：dict(...) static / dynamic、{...} 字面值、鍵缺 → None、檔缺 → None（只讀頂層 CONFIG）",
          grl.qr_data_universe_mode(qd_sta) == "static" and grl.qr_data_universe_mode(qd_dyn) == "dynamic"
          and grl.qr_data_universe_mode(qd_lit) == "dynamic" and grl.qr_data_universe_mode(qd_miss) is None
          and grl.qr_data_universe_mode(os.path.join(tmp, "nope_qd.py")) is None)
    check("真 qr_data.py CONFIG.universe_mode = static（--to live 組合層檢查的離線前提；翻成 dynamic 時此案先紅、O/Q 段連鎖）",
          grl.qr_data_universe_mode() == "static", grl.qr_data_universe_mode())
    with _fake_ppc(_PPC_GOOD) as mod:
        res_d = grl.portfolio_check_advice(spec, "p", qr_data_path=qd_dyn)
        res_m = grl.portfolio_check_advice(spec, "p", qr_data_path=qd_miss)
        res_n = grl.portfolio_check_advice(spec, "p", qr_data_path=os.path.join(tmp, "nope_qd.py"))
        check("[失敗注入] universe_mode=dynamic / 鍵缺 / 檔缺 → 不 import、check 未被呼叫、ok=False + skipped + error 提 universe_mode",
              mod.calls == [] and all(r["ok"] is False and r.get("skipped") is True and "universe_mode" in r["error"]
                                      for r in (res_d, res_m, res_n))
              and "'dynamic'" in res_d["error"] and "鍵缺" in res_m["error"], (res_d, res_m, res_n, mod.calls))
        res_s = grl.portfolio_check_advice(spec, "p", qr_data_path=qd_sta)
        check("[負控] universe_mode=static → 照常呼叫 check、回原 dict；缺省 qr_data_path = 真 qr_data.py（static）亦照常",
              res_s is _PPC_GOOD and grl.portfolio_check_advice(spec, "q") is _PPC_GOOD and mod.calls == [(spec, "p"), (spec, "q")], mod.calls)
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            grl.print_portfolio_check("X", res_d)
        check("skipped → 印「略過（qr_data universe_mode='dynamic'≠static…）→ advisory，不擋」灰字（ANSI 90），不印「未執行」",
              "[組合層檢查] 略過（qr_data universe_mode='dynamic'≠static" in _strip(buf.getvalue())
              and "未執行" not in buf.getvalue() and "\033[90m      [組合層檢查] 略過（" in buf.getvalue(), repr(buf.getvalue()))


def test_persist_and_runs(tmp):
    print("\n── P. persist：results_prev.json VALID 且 oos_total>0 集合；research_runs.jsonl 重跑次數表尾 ──")
    prev = [_row("A"), _row("B", total=-0.1), _row("C", status="INVALID", reasons=["FULL_SAMPLE_FIT"]),
            {"symbol": "D"}, "junk", _row("E", oos_none=True), _row("F", total=0.0)]
    pp = os.path.join(tmp, "results_prev.json")
    with open(pp, "w", encoding="utf-8") as f:
        json.dump(prev, f)
    s = grl.load_prev_valid_set(pp)
    check("只有 VALID 且 oos.total>0 入集合（A；4-tuple 含 params 正規化，前三項投影 = persist_key）；total<0 / =0 / INVALID / 無 oos / 非 dict / junk 不入",
          s == {grl.persist_params_key(_row("A"))} and {k[:3] for k in s} == {grl.persist_key(_row("A"))}, s)
    check("persist_key = (symbol, interval, strategy)：對 params **不敏感**（走查每次重選格點）、對 interval / strategy 敏感",
          grl.persist_key(_row("A", params={"rsi_n": 3, "atr_mult": 2.0, "rr": 1.5})) == grl.persist_key(_row("A"))
          and grl.persist_key(_row("A", params={})) == grl.persist_key(_row("A")) == ("A", "1h", "rsi2")
          and grl.persist_key(_row("A", interval="15m")) != grl.persist_key(_row("A"))
          and grl.persist_key(_row("A", strategy="bbands")) != grl.persist_key(_row("A")))
    check("persist_params_key：對 params 鍵序不敏感、對值敏感；前三項 = persist_key",
          grl.persist_params_key(_row("A", params={"rr": 1.5, "atr_mult": 2.0, "rsi_n": 2})) == grl.persist_params_key(_row("A"))
          and grl.persist_params_key(_row("A", params={"rsi_n": 3, "atr_mult": 2.0, "rr": 1.5})) != grl.persist_params_key(_row("A"))
          and grl.persist_params_key(_row("A"))[:3] == grl.persist_key(_row("A")))
    moved = _row("A", params={"rsi_n": 3, "atr_mult": 2.5, "rr": 1.5})
    rows = [_row("A"), _row("B"), _row("A", interval="15m"), moved]
    n, n_pp = grl.fill_persistence(rows, s)
    check("[失敗注入] fill_persistence：A ✓✓、B ✗、A/15m ✗、A 格點移動 → ✓（綁 params 的舊鍵會判 ✗，必紅）；回 (2, 1)；persist_prev_same_params 對應",
          (n, n_pp) == (2, 1) and [grl.persist_mark(r) for r in rows] == ["✓✓", "✗", "✗", "✓"]
          and [r["persist_prev"] for r in rows] == [True, False, False, True]
          and [r["persist_prev_same_params"] for r in rows] == [True, False, False, False], [grl.persist_mark(r) for r in rows])
    grl.fill_persistence(rows, None)
    check("prev_set=None（無上一批）→ 兩鍵全部 None / -",
          all(r["persist_prev"] is None and r["persist_prev_same_params"] is None for r in rows)
          and [grl.persist_mark(r) for r in rows] == ["-", "-", "-", "-"])
    bad = os.path.join(tmp, "prev_bad.json")
    with open(bad, "w", encoding="utf-8") as f:
        f.write("{oops")
    notlist = os.path.join(tmp, "prev_notlist.json")
    with open(notlist, "w", encoding="utf-8") as f:
        json.dump({"portfolio": []}, f)
    check("results_prev.json 缺 / 壞 JSON / 非陣列 → None（顯示 -，不炸）",
          grl.load_prev_valid_set(os.path.join(tmp, "nope.json")) is None and grl.load_prev_valid_set(bad) is None
          and grl.load_prev_valid_set(notlist) is None and grl.load_prev_valid_set(None) is None)
    rp = os.path.join(tmp, "research_runs.jsonl")
    runs_in = [
        {"run_utc": "2026-09-20T01:00:00+00:00", "universe": {"symbols": ["XAUUSDT", "CLUSDT"], "intervals": ["1h", "15m"]}, "n_rows": 10},
        {"run_utc": "2026-09-25T02:00:00+00:00", "universe": {"symbols": ["CLUSDT", "XAUUSDT"], "intervals": ["15m", "1h"]}},
        {"run_utc": "2026-09-22T00:00:00+00:00", "universe": {"symbols": ["XAUUSDT"], "intervals": ["1h"]}},
        {"run_utc": "2026-09-23T00:00:00+00:00", "universe": ["XAUUSDT", "CLUSDT"]},
        {"run_utc": "2026-09-26T00:00:00+00:00", "universe": {"symbols": ["XAUUSDT", "CLUSDT"], "intervals": ["1h"]}},
        {"universe": {"symbols": ["XAUUSDT", "CLUSDT"], "intervals": ["1h", "15m"]}},
    ]
    with open(rp, "w", encoding="utf-8-sig") as f:
        for ev in runs_in:
            f.write(json.dumps(ev) + "\n")
        f.write("{not json\n[1,2]\n\n")
    runs = grl.load_research_runs(rp)
    check("load_research_runs：6 筆 dict、壞行 / 非 dict / 空行跳過、BOM 可讀", len(runs) == 6, len(runs) if runs else runs)
    n_same, last_same, n_total, last_total = grl.runs_summary(runs, {"XAUUSDT", "CLUSDT"}, {"1h", "15m"})
    check("runs_summary：同 universe 4 次（集合相等、含 list 型、含無時戳）、上次 09-25、總 6、總上次 09-26",
          (n_same, last_same, n_total, last_total)
          == (4, "2026-09-25T02:00:00+00:00", 6, "2026-09-26T00:00:00+00:00"), (n_same, last_same, n_total, last_total))
    check("runs_summary：universe 完全不同 → 0 / None", grl.runs_summary(runs, {"BTCUSDT"}, {"1h"})[:2] == (0, None))
    footer = grl.runs_footer_line(runs, {"XAUUSDT", "CLUSDT"}, {"1h", "15m"}, rp)
    check("footer：重跑次數 4（檔內共 6 次）、上次時間、抽籤紀律提醒",
          "本 universe 重跑次數(research_runs.jsonl) 4（檔內共 6 次）" in footer and "上次 2026-09-25T02:00:00+00:00" in footer
          and "每次重跑重挑 = 新一次抽籤" in footer, footer)
    f_none = grl.runs_footer_line(None, set(), set(), rp)
    check("runs=None → footer 印 -（檔不存在：路徑）+ 抽籤提醒",
          "重跑次數(research_runs.jsonl) -（檔不存在：" in f_none and rp in f_none and "新一次抽籤" in f_none, f_none)
    check("load_research_runs 缺檔 → None；runs_summary([]) → 0", grl.load_research_runs(os.path.join(tmp, "nope.jsonl")) is None
          and grl.runs_summary([], set(), set()) == (0, None, 0, None))
    cfg_u = {"symbols": ["XAUUSDT", "XPTUSDT", "CLUSDT", "BZUSDT"], "intervals": ["15m", "1h"]}
    runs2 = [
        {"run_utc": "2026-09-24T00:00:00Z", "universe": cfg_u, "results_md5": "old-md5"},
        {"run_utc": "2026-09-25T00:00:00Z", "universe": cfg_u, "results_md5": "cur-md5"},
        {"run_utc": "2026-09-25T01:00:00Z", "universe": cfg_u, "results_md5": "cur-md5"},
        {"run_utc": "2026-09-23T00:00:00Z", "universe": {"symbols": ["BTCUSDT"], "intervals": ["1h"]}, "results_md5": "btc"},
        {"run_utc": "2026-09-22T00:00:00Z", "universe": ["XAUUSDT", "CLUSDT"], "results_md5": "list-md5"},
    ]
    row_syms, row_ivs = {"XAUUSDT", "CLUSDT", "BZUSDT"}, {"15m", "1h"}
    check("find_run_by_md5：相符多筆取 run_utc 最大；無相符 / md5 None / runs None → None",
          grl.find_run_by_md5(runs2, "cur-md5")["run_utc"] == "2026-09-25T01:00:00Z"
          and grl.find_run_by_md5(runs2, "zzz") is None and grl.find_run_by_md5(runs2, None) is None
          and grl.find_run_by_md5(None, "x") is None)
    ref = grl.resolve_reference_universe(runs2, "cur-md5", row_syms, row_ivs)
    check("resolve_reference_universe：md5 對上 → 用紀錄的 universe（4 檔 × 2 週期）、how=md5",
          ref == (set(cfg_u["symbols"]), set(cfg_u["intervals"]), "md5"), ref)
    check("resolve_reference_universe：對不上 → 列集合、how=rows；紀錄 universe 為 list 型 → intervals 用列推導",
          grl.resolve_reference_universe(runs2, "zzz", row_syms, row_ivs) == (row_syms, row_ivs, "rows")
          and grl.resolve_reference_universe(runs2, "list-md5", row_syms, row_ivs) == ({"XAUUSDT", "CLUSDT"}, row_ivs, "md5"))
    f_md5 = grl.runs_footer_line(runs2, row_syms, row_ivs, rp, ref_md5="cur-md5")
    check("[失敗注入] rows 缺一檔（模擬硬閘剔除）+ md5 對上 → 本 universe 重跑次數 3（同 cfg 的三筆）、上次 09-25T01、註明 md5 依據（列推導會數成 0，必紅）",
          "本 universe 重跑次數(research_runs.jsonl) 3（檔內共 5 次）、上次 2026-09-25T01:00:00Z" in f_md5
          and "universe 依本批 md5 對上的 run 紀錄" in f_md5 and "近似" not in f_md5, f_md5)
    f_rows = grl.runs_footer_line(runs2, row_syms, row_ivs, rp, ref_md5="zzz")
    check("md5 對不上 → 退回列集合近似：rows 缺一檔時數成 0，但表尾明寫「以 results 列集合近似…會低估」",
          "本 universe 重跑次數(research_runs.jsonl) 0（檔內共 5 次）" in f_rows and "以 results 列集合近似" in f_rows
          and "會低估" in f_rows, f_rows)
    check("ref_md5 缺省（既有呼叫方式）= 列集合比對；列集合 = cfg 時仍數到 3",
          grl.runs_footer_line(runs2, set(cfg_u["symbols"]), row_ivs, rp).startswith("  本 universe 重跑次數(research_runs.jsonl) 3（檔內共 5 次）"))
    import hashlib
    check("results_md5_of：= 檔案位元 md5（對應引擎 run 紀錄 results_md5）；檔缺 / None → None",
          grl.results_md5_of(pp) == hashlib.md5(open(pp, "rb").read()).hexdigest()
          and grl.results_md5_of(os.path.join(tmp, "nope.json")) is None and grl.results_md5_of(None) is None)


def test_end_to_end_evidence(tmp):
    print("\n── Q. 端到端：--to paper 證據欄位+門檻+persist+runs；--to live 組合層檢查接線（假模組；tempdir 複本）──")
    d = os.path.join(tmp, "e2e_ev"); os.makedirs(d)
    src_dir = os.path.join(d, "research_out"); os.makedirs(src_dir)
    rows = [
        _row("XAUUSDT", t=2.4, n=44, robust=0.61, ev_lcb=0.003, placebo_pass=True, liquidity_tier="liquid",
             max_hold_bars=24, exit={"exit_mode": "trail_tp", "be_trigger": 1.0, "trail_k": 3.0}),
        _row("XPTUSDT", t=2.2, n=30, robust=0.5, ev_lcb=0.002, placebo_pass=True, liquidity_tier="thin"),
        _row("CLUSDT", t=4.0, n=60, robust=0.9, ev_lcb=0.02, placebo_pass=False, liquidity_tier="liquid"),
        _row("BZUSDT", t=2.5, n=40, robust=0.6, ev_lcb=0.004, liquidity_tier="liquid"),
    ]
    rows[3]["oos"]["ci_excludes_zero"] = False
    results_p = os.path.join(src_dir, "results.json")
    with open(results_p, "w", encoding="utf-8") as f:
        json.dump(rows, f)
    with open(os.path.join(src_dir, "results_prev.json"), "w", encoding="utf-8") as f:
        json.dump([_row("XAUUSDT", total=0.2), _row("XPTUSDT", total=-0.1),
                   _row("CLUSDT", params={"rsi_n": 4, "atr_mult": 2.0, "rr": 1.5})], f)
    import hashlib
    real_md5 = hashlib.md5(open(results_p, "rb").read()).hexdigest()
    with open(os.path.join(src_dir, "research_runs.jsonl"), "w", encoding="utf-8") as f:
        u = {"symbols": ["XAUUSDT", "XPTUSDT", "CLUSDT", "BZUSDT", "XAGUSDT"], "intervals": ["1h"]}
        for ts, md5 in (("2026-09-24T00:00:00+00:00", "older"), ("2026-09-25T02:00:00+00:00", real_md5)):
            f.write(json.dumps({"run_utc": ts, "universe": u, "cfg_fingerprint": {}, "n_rows": 4, "n_valid": 4, "results_md5": md5}) + "\n")
        f.write(json.dumps({"run_utc": "2026-09-26T00:00:00+00:00", "universe": {"symbols": ["BTCUSDT"], "intervals": ["1h"]}}) + "\n")
    out_p = os.path.join(d, "paper", "research_lanes.json")

    out = _run_main(["--source", results_p, "--output", out_p, "--auto", "all"])
    s_out = _strip(out)
    check("strict 預設：CLUSDT（placebo ✗、t=4）與 BZUSDT（CI ✗）不在候選；XAU / XPT 在",
          "RSI2_CLUSDT_1H" not in s_out.split("[預覽]")[0] and "RSI2_BZUSDT_1H" not in s_out.split("[預覽]")[0]
          and "RSI2_XAUUSDT_1H" in s_out and "RSI2_XPTUSDT_1H" in s_out, s_out[:1500])
    check("表頭 [證據門檻] 行：require_placebo=True（False 共 1 筆，已剔除）、require_ci=True（≠True 共 1 筆，已剔除）",
          "[證據門檻] require_placebo=True（placebo_pass=False 共 1 筆，已剔除）  require_ci=True（ci_excludes_zero≠True 共 1 筆，已剔除）" in s_out, s_out[:1200])
    check("表格儲存格：XAU plc ✓ / liq liquid / mh 24 / exit trail_tp / persist ✓✓（同 params）；XPT plc ✓ / thin / 48 / fixed / persist ✗",
          _cell(out, "RSI2_XAUUSDT_1H", "plc", 3) == "✓" and _cell(out, "RSI2_XAUUSDT_1H", "liq", 6) == "liquid"
          and _cell(out, "RSI2_XAUUSDT_1H", "mh", 3, off=-1) == "24" and _cell(out, "RSI2_XAUUSDT_1H", "exit", 8) == "trail_tp"
          and _cell(out, "RSI2_XAUUSDT_1H", "persist", 7) == "✓✓"
          and _cell(out, "RSI2_XPTUSDT_1H", "plc", 3) == "✓" and _cell(out, "RSI2_XPTUSDT_1H", "liq", 6) == "thin"
          and _cell(out, "RSI2_XPTUSDT_1H", "mh", 3, off=-1) == "48" and _cell(out, "RSI2_XPTUSDT_1H", "persist", 7) == "✗")
    check("表尾：placebo ✓ 2 / ✗ 0（無 ⚠ 未跑）、thin WARN 點名 XPT、runs 表尾 2（檔內共 3 次）上次 09-25 且依 md5、persist 表頭 1/2（1 筆 ✓✓）",
          "placebo：✓ 2 / ✗ 0" in s_out and "未跑 placebo" not in s_out
          and "[WARN] 薄流動性（thin）1 筆：RSI2_XPTUSDT_1H" in s_out
          and "本 universe 重跑次數(research_runs.jsonl) 2（檔內共 3 次）、上次 2026-09-25T02:00:00+00:00" in s_out
          and "universe 依本批 md5 對上的 run 紀錄" in s_out
          and "results_prev.json VALID 且 oos_total>0 共 2 組；本次候選 1/2 筆也在其中（✓；其中 1 筆 params 亦相同 ✓✓" in s_out, s_out[-1500:])
    check("[失敗注入] run 紀錄 universe 比 results 多一檔 XAGUSDT（硬閘剔除）仍數到 2 次（列推導相等比對會印 0，必紅）",
          "重跑次數(research_runs.jsonl) 2（" in s_out and "重跑次數(research_runs.jsonl) 0（" not in s_out, s_out[-800:])
    check("預覽：每條印 plc / liq / mh / persist / hypo 來源；thin 者印 tca_slippage WARN",
          "plc=✓  liq=liquid  mh=24  persist=✓✓  hypo=[" in s_out and "plc=✓  liq=thin  mh=48  persist=✗" in s_out
          and "[WARN] 薄流動性（thin）：上 paper 前先跑 tca_slippage 量滑價（不擋）" in s_out, s_out[-1200:])
    obj = json.load(open(out_p, encoding="utf-8"))
    by_id = {s["id"]: s for s in obj["portfolio"]}
    xau, xpt = by_id["RSI2_XAUUSDT_1H"], by_id["RSI2_XPTUSDT_1H"]
    check("寫入 2 條：XAU max_hold 24 / exit trail_tp / oos.placebo_pass True / liquidity liquid / persist_prev True + same_params True；XPT thin / persist False",
          set(by_id) == {"RSI2_XAUUSDT_1H", "RSI2_XPTUSDT_1H"} and xau["max_hold_bars"] == 24 and xau["exit_mode"] == "trail_tp"
          and xau["oos"]["placebo_pass"] is True and xau["oos"]["liquidity_tier"] == "liquid" and xau["oos"]["persist_prev"] is True
          and xau["oos"]["persist_prev_same_params"] is True
          and xpt["max_hold_bars"] == 48 and xpt["oos"]["liquidity_tier"] == "thin" and xpt["oos"]["persist_prev"] is False
          and xpt["oos"]["persist_prev_same_params"] is False,
          {k: (v["max_hold_bars"], v["oos"].get("placebo_pass"), v["oos"].get("liquidity_tier"), v["oos"].get("persist_prev")) for k, v in by_id.items()})
    check("寫入 spec：source 含 plc=✓ liq=liquid persist=✓✓；hypothesis 帶 [strategy]/[family] 前綴（依真實 qr_strategies 是否已補鍵）；三鍵非空",
          "plc=✓ liq=liquid persist=✓✓" in xau["source"] and grl.hypothesis_source(xau["hypothesis"]) in ("strategy", "family")
          and all(str(xau.get(k, "")).strip() for k in grl.HYPO_KEYS), xau["source"])
    check("_generated 記 require_placebo=True / require_ci=True", obj["_generated"]["require_placebo"] is True and obj["_generated"]["require_ci"] is True)

    out2 = _run_main(["--source", results_p, "--output", out_p, "--no-require-placebo", "--no-require-ci", "--auto", "q"])
    s2 = _strip(out2)
    check("--no-require-placebo --no-require-ci：印兩行 [警告]、CLUSDT 進候選排第 1（plc ✗ 紅）、BZUSDT 進候選（plc -）、⚠ 未跑 placebo 1/4",
          "[警告] --no-require-placebo" in s2 and "[警告] --no-require-ci" in s2
          and any(l.strip().startswith("1  RSI2_CLUSDT_1H") for l in s2.splitlines())
          and _cell(out2, "RSI2_CLUSDT_1H", "plc", 3) == "✗" and _cell(out2, "RSI2_BZUSDT_1H", "plc", 3) == "-"
          and "⚠ 未跑 placebo：1/4" in s2 and "placebo：✓ 2 / ✗ 1" not in s2 and "[取消]" in s2, s2[:2000])
    check("覆寫後 [證據門檻] 行 require_placebo=False（不印「已剔除」）",
          "require_placebo=False（placebo_pass=False 共 1 筆）" in s2 and "require_ci=False（ci_excludes_zero≠True 共 1 筆）" in s2)
    check("[失敗注入] persist 欄：CL 上一批同邊但 params 不同 → ✓（綁 params 的舊鍵會 ✗）；XAU 同 params → ✓✓；BZ 上一批無 → ✗",
          _cell(out2, "RSI2_CLUSDT_1H", "persist", 7) == "✓" and _cell(out2, "RSI2_XAUUSDT_1H", "persist", 7) == "✓✓"
          and _cell(out2, "RSI2_BZUSDT_1H", "persist", 7) == "✗"
          and "本次候選 2/4 筆也在其中（✓；其中 1 筆 params 亦相同 ✓✓" in s2,
          [_cell(out2, i, "persist", 7) for i in ("RSI2_CLUSDT_1H", "RSI2_XAUUSDT_1H", "RSI2_BZUSDT_1H")])
    out3 = _run_main(["--source", results_p, "--output", out_p, "--preset", "moderate", "--auto", "q"])
    s3 = _strip(out3)
    check("--preset moderate：門檻本就關 → CLUSDT / BZUSDT 進候選、不印 --no-require 警告（只印低於 README 門檻警告）",
          "RSI2_CLUSDT_1H" in s3 and "RSI2_BZUSDT_1H" in s3 and "[警告] --no-require" not in s3 and "低於 README 門檻" in s3)
    check("[失敗注入] strict 下 --auto 1 選到的是 XAU（CLUSDT 雖 ev_lcb 最高但 placebo ✗ 已被剔除、不在 rank 1）",
          "RSI2_XAUUSDT_1H" in _strip(_run_main(["--source", results_p, "--output", os.path.join(d, "p2.json"), "--auto", "1"])).split("[預覽]")[1]
          and "RSI2_CLUSDT_1H" not in json.dumps(json.load(open(os.path.join(d, "p2.json"), encoding="utf-8"))))
    src2 = os.path.join(d, "ro2"); os.makedirs(src2)
    with open(os.path.join(src2, "results.json"), "w", encoding="utf-8") as f:
        json.dump(rows[:2], f)
    out4 = _strip(_run_main(["--source", os.path.join(src2, "results.json"), "--output", os.path.join(d, "p4.json"), "--auto", "q"]))
    check("無 results_prev.json / research_runs.jsonl：persist 欄 -、表頭 [persist] 無檔提示、表尾重跑次數 -（檔不存在）",
          "[persist] 無 results_prev.json" in out4 and "重跑次數(research_runs.jsonl) -（檔不存在" in out4
          and _cell(out4, "RSI2_XAUUSDT_1H", "persist", 7) == "-")

    lanes_p = os.path.join(d, "research_lanes.json")
    state_p = os.path.join(d, "live_paper_state.json")
    log_p   = os.path.join(d, "live_paper_log.jsonl")
    live_p  = os.path.join(d, "stock_portfolio.json")
    specA = _spec("SUPERTREND_XUSDT_1H", "XUSDT", family="trend", oos={"n": 30, "liquidity_tier": "thin"})
    with open(lanes_p, "w", encoding="utf-8") as f:
        json.dump({"portfolio": [specA]}, f)
    with open(state_p, "w", encoding="utf-8") as f:
        json.dump({"stats": {"SUPERTREND_XUSDT_1H": {"closed": 25, "wins": 15, "losses": 10, "realized": 100.0, "funding": 0.0}}}, f)
    with open(log_p, "w", encoding="utf-8") as f:
        f.write(json.dumps({"ts": _ts(1), "type": "open", "lane": "SUPERTREND_XUSDT_1H"}) + "\n")
        for i in range(25):
            f.write(json.dumps({"ts": _ts(2 + i % 26, 3), "type": "close", "lane": "SUPERTREND_XUSDT_1H", "pnl_actual": False,
                                "pnl_est": 12.0 if i % 4 else -6.0, "funding": 0.0, "reason": "tp"}) + "\n")
    with open(live_p, "w", encoding="utf-8") as f:
        json.dump({"meta": {"approach": "x"}, "portfolio": [{"id": "EMA_CROSS_XUSDT_1h", "symbol": "XUSDT", "risk_pct": 0.02}]}, f)
    common = ["--to", "live", "--state", state_p, "--lanes", lanes_p, "--live-output", live_p, "--show", "all"]
    with _fake_ppc(_PPC_GOOD) as mod:
        out5 = _run_main(common + ["--auto", "1", "--dry-run"])
        s5 = _strip(out5)
        check("--to live --auto（dry-run）：check(spec, live_output) 被呼叫、spec = 晉升後 lane（risk 0.01、id 相符）、path = --live-output",
              len(mod.calls) == 1 and mod.calls[0][1] == live_p and mod.calls[0][0]["id"] == "SUPERTREND_XUSDT_1H"
              and mod.calls[0][0]["risk_pct"] == 0.01, mod.calls)
        check("印 [組合層檢查] maxdd 0.12 → 0.15 / sharpe / heat_after / corr_max / ⚠ warnings（黃）；thin 者印 tca_slippage WARN",
              "[組合層檢查] SUPERTREND_XUSDT_1H: maxdd 0.12 → 0.15  sharpe 1.1 → 0.9  heat_after=0.08  corr_max=0.42" in s5
              and "⚠ heat 0.08 接近 cap 0.10" in s5 and "\033[33m        ⚠ heat" in out5
              and "[WARN] 薄流動性（thin）：上實盤前先以 tca_slippage" in s5, s5[-1200:])
    with _fake_ppc({"ok": False, "error": "data_cache 缺 XUSDT 1h"}):
        out6 = _run_main(common + ["--auto", "1"])
        obj6 = json.load(open(live_p, encoding="utf-8"))
        check("ok=False → 印一行「未執行（原因）… 不擋」且仍寫入（advisory，不擋晉升）",
              "[組合層檢查] 未執行（data_cache 缺 XUSDT 1h）→ advisory，不擋" in _strip(out6)
              and [s["id"] for s in obj6["portfolio"]] == ["EMA_CROSS_XUSDT_1h", "SUPERTREND_XUSDT_1H"], _strip(out6)[-600:])
    had = "promotion_portfolio_check" in sys.modules
    old = sys.modules.get("promotion_portfolio_check")
    sys.modules["promotion_portfolio_check"] = None
    try:
        live_p2 = os.path.join(d, "stock_portfolio_2.json")
        out7 = _run_main(common[:-4] + ["--live-output", live_p2, "--show", "all", "--auto", "1", "--dry-run"])
    finally:
        if had:
            sys.modules["promotion_portfolio_check"] = old
        else:
            sys.modules.pop("promotion_portfolio_check", None)
    check("模組缺（ImportError）→ 印未執行原因（黃）、流程照常到 [dry-run]（不擋、不炸）",
          "[組合層檢查] 未執行（" in _strip(out7) and "\033[33m      [組合層檢查] 未執行（" in out7 and "[dry-run]" in _strip(out7), _strip(out7)[-500:])
    old_fn = grl.qr_data_universe_mode
    grl.qr_data_universe_mode = lambda path=None: "dynamic"
    try:
        with _fake_ppc(_PPC_GOOD) as mod8:
            out8 = _run_main(common[:-4] + ["--live-output", live_p2, "--show", "all", "--auto", "1", "--dry-run"])
    finally:
        grl.qr_data_universe_mode = old_fn
    check("[失敗注入] universe_mode=dynamic（monkeypatch）→ --to live 印「略過（qr_data universe_mode='dynamic'≠static」、check 未呼叫、仍到 [dry-run]",
          "[組合層檢查] 略過（qr_data universe_mode='dynamic'≠static" in _strip(out8) and mod8.calls == []
          and "[dry-run]" in _strip(out8) and "[組合層檢查] SUPERTREND" not in _strip(out8), _strip(out8)[-600:])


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
        test_evidence_fields()
        test_result_to_lane_evidence(tmp)
        test_portfolio_check_wiring(tmp)
        test_persist_and_runs(tmp)
        with _fake_ppc(_PPC_GOOD):
            test_end_to_end(tmp)
            test_end_to_end_evidence(tmp)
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
