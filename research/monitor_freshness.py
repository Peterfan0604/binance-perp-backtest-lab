#!/usr/bin/env python3
# -*- coding: utf-8 -*-
import os, sys, json, glob, time, hashlib, argparse, datetime

ROOT = os.path.dirname(os.path.abspath(__file__))

def _p(*a):            return os.path.join(ROOT, *a)
def _md5(path):
    h = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()
def _mtime_utc(path):  return datetime.datetime.utcfromtimestamp(os.path.getmtime(path))
def _iso(dt):          return dt.replace(microsecond=0).isoformat() + "Z"

def _parse_ts(s):
    if not s: return None
    s = str(s).replace("Z", "").strip()
    for fmt in ("%Y-%m-%dT%H:%M:%S.%f", "%Y-%m-%dT%H:%M:%S", "%Y-%m-%dT%H:%M", "%Y-%m-%d"):
        try: return datetime.datetime.strptime(s.split("+")[0], fmt)
        except ValueError: continue
    return None


try:
    from monitor_ci2_guard import check_ci2 as _check_ci2
except Exception:
    _check_ci2 = None


def assess_ci2_completeness(last_status, monitor):
    if _check_ci2 is None or last_status != "OK" or not isinstance(monitor, dict):
        return "UNCHECKED", []
    try:
        r = _check_ci2(monitor)
    except Exception as e:
        return "UNCHECKED", ["<exception:%s>" % type(e).__name__]
    return ("OK", []) if r.get("ok") else ("DEGRADED", list(r.get("missing", [])))


def decide_verdict(qc, ch, dc, vn):
    anchor_verifiable = qc in ("MATCH", "DRIFT")
    champ_verifiable  = ch in ("UNCHANGED", "CHANGED", "NO-BASELINE")
    if not anchor_verifiable or not champ_verifiable:
        return ("INDETERMINATE", 1,
                "關鍵輸入無法驗證(qr_core 錨點=%s、Champion=%s)→ fail-safe 不判定沿用;"
                "先修復(缺檔/壞檔/manifest)再重跑,勿沿用上次 CI-2。" % (qc, ch))
    if qc == "DRIFT" or ch == "CHANGED":
        return ("INPUTS-CHANGED", 1,
                "qr_core 錨點漂移或 Champion 相對 baseline 變動 → 勿沿用上次 CI-2;先查證/重跑監控。")
    if dc == "CHANGED-SINCE-MONITOR":
        return ("RERUN-MONITOR", 0,
                "資料快取自上次權威監控後已更新 → 建議重跑 monitor_lanes.py 取最新權威 CI-2。")
    note = "(快取相對現在為 %s;沙盒無網路時屬正常)" % vn
    return ("CARRY-FORWARD-VALID", 0,
            "監控輸入恆等(qr_core 錨定 + Champion 未變 + 快取自上次監控未動)→ 沿用上次權威 CI-2。" + note)


def classify_baseline(state_present, state_readable, base_md5, champ_md5):
    if not state_present:
        return "NO-BASELINE"
    if not state_readable:
        return "BASELINE-UNREADABLE"
    if base_md5 is None:
        return "NO-BASELINE"
    return "UNCHANGED" if champ_md5 == base_md5 else "CHANGED"


def assess_heartbeat(read_status, fp, live_qr_md5, live_champ_md5, age_min, stale_min=10.0):
    if read_status == "ABSENT":
        return "HB-ABSENT"
    if read_status != "OK":
        return "HB-UNREADABLE"
    if age_min is None or age_min > stale_min:
        return "HB-STALE"
    if not isinstance(fp, dict) or not fp.get("qr_core_md5"):
        return "HB-NO-FINGERPRINT"
    if fp.get("qr_core_md5") != live_qr_md5:
        return "BOT-DRIFT"
    if fp.get("portfolio_md5") and live_champ_md5 and fp.get("portfolio_md5") != live_champ_md5:
        return "BOT-DRIFT"
    return "BOT-MATCH"


def _is_champion_cache(basename, champ_pairs, champ_syms):
    if not isinstance(basename, str) or not basename.endswith(".csv"):
        return False
    if basename.startswith("kl_"):
        parts = basename[3:-4].split("_")
        if len(parts) >= 2:
            return (parts[0], parts[1]) in (champ_pairs or set())
    elif basename.startswith("fund_"):
        parts = basename[5:-4].split("_")
        if parts and parts[0]:
            return parts[0] in (champ_syms or set())
    return False


def champion_scope_freshness(champ_pairs, champ_syms, cache_items, last_monitor_epoch, buffer_s=60.0):
    if not champ_pairs or not champ_syms or last_monitor_epoch is None:
        return ("UNKNOWN", None, None, 0)
    matched = [(b, m) for (b, m) in cache_items if _is_champion_cache(b, champ_pairs, champ_syms)]
    if not matched:
        return ("UNKNOWN", None, None, 0)
    b, m = max(matched, key=lambda x: x[1])
    state = "CHAMPION-CHANGED" if (m - last_monitor_epoch) > buffer_s else "CHAMPION-UNCHANGED"
    return (state, b, m, len(matched))


def selftest():
    dcases = [
        (("MATCH", "UNCHANGED", "UNCHANGED-SINCE-MONITOR", "STALE-VS-NOW"), ("CARRY-FORWARD-VALID", 0)),
        (("MATCH", "UNCHANGED", "CHANGED-SINCE-MONITOR",   "FRESH"),        ("RERUN-MONITOR", 0)),
        (("DRIFT", "UNCHANGED", "UNCHANGED-SINCE-MONITOR", "FRESH"),        ("INPUTS-CHANGED", 1)),
        (("MATCH", "CHANGED",   "UNCHANGED-SINCE-MONITOR", "FRESH"),        ("INPUTS-CHANGED", 1)),
        (("MATCH", "NO-BASELINE", "UNCHANGED-SINCE-MONITOR", "FRESH"),      ("CARRY-FORWARD-VALID", 0)),
        (("ERROR",   "UNCHANGED", "UNCHANGED-SINCE-MONITOR", "FRESH"),      ("INDETERMINATE", 1)),
        (("MATCH",   "ERROR",     "UNCHANGED-SINCE-MONITOR", "FRESH"),      ("INDETERMINATE", 1)),
        (("UNKNOWN", "UNCHANGED", "CHANGED-SINCE-MONITOR",   "FRESH"),      ("INDETERMINATE", 1)),
        (("MATCH",   "UNKNOWN",   "CHANGED-SINCE-MONITOR",   "FRESH"),      ("INDETERMINATE", 1)),
        (("MATCH", "BASELINE-UNREADABLE", "UNCHANGED-SINCE-MONITOR", "FRESH"), ("INDETERMINATE", 1)),
    ]
    bcases = [
        ((False, True,  None,  "abc"), "NO-BASELINE"),
        ((True,  False, None,  "abc"), "BASELINE-UNREADABLE"),
        ((True,  True,  None,  "abc"), "NO-BASELINE"),
        ((True,  True,  "abc", "abc"), "UNCHANGED"),
        ((True,  True,  "abc", "xyz"), "CHANGED"),
    ]
    def _mini_complete():
        lane = {"fund_pnl_pct": 0.0, "turnover_per1000": 0.0, "implied_leverage": 0.0,
                "significant": False, "full": {"total": 0.0, "sharpe": 0.0, "maxdd": 0.0},
                "recent90": {"sharpe": 0.0, "maxdd": 0.0}, "stored_oos": {"ev": 0.0, "maxdd": 0.0}}
        return {"aggregate_heat_pct": 1.0, "cost_model": {}, "alerts": [], "lanes": [lane]}
    c2cases = []
    if _check_ci2 is None:
        st, _m = assess_ci2_completeness("OK", _mini_complete())
        c2cases.append(("ci2_guard_absent_failclosed", st == "UNCHECKED"))
    else:
        st, ms = assess_ci2_completeness("OK", _mini_complete())
        c2cases.append(("ci2_complete_ok", st == "OK" and ms == []))
        m2 = _mini_complete(); m2["lanes"][0].pop("fund_pnl_pct", None)
        st, ms = assess_ci2_completeness("OK", m2)
        c2cases.append(("ci2_degraded_detects_missing",
                        st == "DEGRADED" and any("fund_pnl_pct" in x for x in ms)))
        st, _m = assess_ci2_completeness("NONE", None)
        c2cases.append(("ci2_failclosed_badstatus", st == "UNCHECKED"))
        st, _m = assess_ci2_completeness("OK", None)
        c2cases.append(("ci2_failclosed_nondict", st == "UNCHECKED"))
        st, _m = assess_ci2_completeness("OK", _mini_complete())
        c2cases.append(("ci2_negctrl_not_degraded", st != "DEGRADED"))

    FP_OK = {"qr_core_md5": "aaa", "portfolio_md5": "bbb"}
    hcases = [
        (("ABSENT",     None,  "aaa", "bbb", None), "HB-ABSENT"),
        (("UNREADABLE", None,  "aaa", "bbb", 1.0),  "HB-UNREADABLE"),
        (("OK",         FP_OK, "aaa", "bbb", 99.0), "HB-STALE"),
        (("OK",         None,  "aaa", "bbb", 1.0),  "HB-NO-FINGERPRINT"),
        (("OK",         FP_OK, "XXX", "bbb", 1.0),  "BOT-DRIFT"),
        (("OK",         FP_OK, "aaa", "YYY", 1.0),  "BOT-DRIFT"),
        (("OK",         FP_OK, "aaa", "bbb", 1.0),  "BOT-MATCH"),
        (("OK", {"qr_core_md5": "aaa", "portfolio_md5": None}, "aaa", "bbb", 1.0), "BOT-MATCH"),
    ]
    PAIRS = {("MUUSDT", "15m"), ("AVGOUSDT", "1h")}
    SYMS = {"MUUSDT", "AVGOUSDT"}
    LM = 1000.0
    scases = [
        ((PAIRS, SYMS, [("kl_MUUSDT_15m_720d.csv", 2000.0)], LM), "CHAMPION-CHANGED"),
        ((PAIRS, SYMS, [("kl_MUUSDT_15m_720d.csv", 500.0), ("kl_ETHUSDT_1d_1900d.csv", 3000.0)], LM), "CHAMPION-UNCHANGED"),
        ((PAIRS, SYMS, [("fund_MUUSDT_720d.csv", 2000.0)], LM), "CHAMPION-CHANGED"),
        ((PAIRS, SYMS, [("kl_ETHUSDT_1d_1900d.csv", 3000.0)], LM), "UNKNOWN"),
        ((None, None, [("kl_MUUSDT_15m_720d.csv", 2000.0)], LM), "UNKNOWN"),
        ((PAIRS, SYMS, [("kl_MUUSDT_15m_720d.csv", 2000.0)], None), "UNKNOWN"),
        ((PAIRS, SYMS, [("kl_MUUSDT_15m_720d.csv", 1030.0)], LM), "CHAMPION-UNCHANGED"),
    ]
    mcases = [
        (("kl_MUUSDT_15m_720d.csv", PAIRS, SYMS), True),
        (("kl_ETHUSDT_1d_1900d.csv", PAIRS, SYMS), False),
        (("fund_AVGOUSDT_720d.csv", PAIRS, SYMS), True),
        (("fund_XRPUSDT_720d.csv", PAIRS, SYMS), False),
        (("garbage.txt", PAIRS, SYMS), False),
    ]
    npass = 0; ntot = len(dcases) + len(bcases) + len(c2cases) + len(hcases) + len(scases) + len(mcases)
    for args, exp in dcases:
        v, ec, _ = decide_verdict(*args)
        ok = (v == exp[0] and ec == exp[1]); npass += ok
        print("  [%s] decide   %-52s -> %-20s exit%d" % ("PASS" if ok else "FAIL", str(args), v, ec))
    for args, exp in bcases:
        got = classify_baseline(*args); ok = (got == exp); npass += ok
        print("  [%s] baseline %-52s -> %s" % ("PASS" if ok else "FAIL", str(args), got))
    for name, ok in c2cases:
        npass += ok
        print("  [%s] ci2wire  %-52s -> %s" % ("PASS" if ok else "FAIL", name, "OK" if ok else "MISMATCH"))
    for args, exp in hcases:
        got = assess_heartbeat(*args); ok = (got == exp); npass += ok
        print("  [%s] hbwire   %-52s -> %s" % ("PASS" if ok else "FAIL", str(args)[:52], got))
    for args, exp in scases:
        got = champion_scope_freshness(*args)[0]; ok = (got == exp); npass += ok
        print("  [%s] champscope %-48s -> %s" % ("PASS" if ok else "FAIL", str(args)[:48], got))
    for args, exp in mcases:
        got = _is_champion_cache(*args); ok = (got == exp); npass += ok
        print("  [%s] champmatch %-48s -> %s" % ("PASS" if ok else "FAIL", str(args[0]), got))
    print("selftest: %d/%d 通過" % (npass, ntot))
    return 0 if npass == ntot else 1


def collect(stale_hours=24.0, hb_path=None, hb_stale_min=10.0):
    now = datetime.datetime.utcnow()
    rep = {"now_utc": _iso(now), "sections": {}, "warnings": []}
    champ_pairs = None; champ_syms = None

    sec = {"status": "UNKNOWN"}
    try:
        man = json.load(open(_p("integrity_manifest.json"), encoding="utf-8"))
        exp_md5, exp_bytes = man.get("qr_core_md5"), man.get("qr_core_bytes")
        live_md5 = _md5(_p("qr_core.py")); live_bytes = os.path.getsize(_p("qr_core.py"))
        sec.update(expected_md5=exp_md5, live_md5=live_md5,
                   expected_bytes=exp_bytes, live_bytes=live_bytes)
        sec["status"] = "MATCH" if (live_md5 == exp_md5 and live_bytes == exp_bytes) else "DRIFT"
    except Exception as e:
        sec["status"] = "ERROR"; rep["warnings"].append("qr_core anchor: %s" % e)
    rep["sections"]["qr_core_anchor"] = sec

    sec = {"status": "UNKNOWN"}
    try:
        champ = _p("research_out", "stock_portfolio.json")
        md5 = _md5(champ); mt = _mtime_utc(champ)
        d = json.load(open(champ, encoding="utf-8"))
        lanes = len(d.get("portfolio", [])) if isinstance(d, dict) else (len(d) if isinstance(d, list) else None)
        sec.update(md5=md5, mtime_utc=_iso(mt), lanes=lanes)
        if isinstance(d, dict) and isinstance(d.get("portfolio"), list):
            try:
                champ_pairs = {(l.get("symbol"), l.get("timeframe")) for l in d["portfolio"] if isinstance(l, dict)}
                champ_syms  = {l.get("symbol") for l in d["portfolio"] if isinstance(l, dict)}
            except Exception:
                champ_pairs = champ_syms = None
        st_path = _p("iteration_state.json")
        present = os.path.exists(st_path); readable = True; base = None
        if present:
            try:
                st = json.load(open(st_path, encoding="utf-8"))
                base = (st.get("monitor_inputs_baseline") or {}).get("champion_md5")
            except Exception as e:
                readable = False
                rep["warnings"].append("baseline(iteration_state 讀取失敗/壞檔): %s" % e)
        cstatus = classify_baseline(present, readable, base, md5)
        if cstatus in ("UNCHANGED", "CHANGED"):
            sec["baseline_md5"] = base
        sec["status"] = cstatus
    except Exception as e:
        sec["status"] = "ERROR"; rep["warnings"].append("champion: %s" % e)
    rep["sections"]["champion"] = sec

    sec = {"status": "UNKNOWN", "ci2_completeness": "UNCHECKED"}; last_monitor_mtime = None
    try:
        fs = [f for f in glob.glob(_p("research_out", "lane_monitor_*.json")) if "latest" not in os.path.basename(f)]
        if fs:
            last = max(fs, key=os.path.getmtime)
            md = json.load(open(last, encoding="utf-8"))
            last_monitor_mtime = _mtime_utc(last)
            al = md.get("alerts", [])
            sec.update(status="OK", file=os.path.basename(last),
                       generated_utc=md.get("generated_utc"),
                       mtime_utc=_iso(last_monitor_mtime),
                       aggregate_heat_pct=md.get("aggregate_heat_pct"),
                       alert_count=len(al) if hasattr(al, "__len__") else None)
            ci2_state, ci2_missing = assess_ci2_completeness("OK", md)
            sec["ci2_completeness"] = ci2_state
            if ci2_state == "DEGRADED":
                sec["ci2_missing"] = ci2_missing[:20]
                rep["warnings"].append(
                    "CI-2 完整性 DEGRADED:上次權威監控缺 %d 項 CI-2 指標(%s%s)" % (
                        len(ci2_missing), ", ".join(ci2_missing[:5]),
                        " …" if len(ci2_missing) > 5 else ""))
        else:
            sec["status"] = "NONE"; rep["warnings"].append("no lane_monitor_*.json found")
    except Exception as e:
        sec["status"] = "ERROR"; rep["warnings"].append("last monitor: %s" % e)
    rep["sections"]["last_monitor"] = sec

    sec = {"status": "UNKNOWN"}
    try:
        fs = glob.glob(_p("data_cache", "*"))
        if fs:
            newest = max(fs, key=os.path.getmtime); nmt = _mtime_utc(newest)
            age_now_h = (now - nmt).total_seconds() / 3600.0
            sec.update(count=len(fs), newest=os.path.basename(newest),
                       newest_mtime_utc=_iso(nmt), age_vs_now_hours=round(age_now_h, 1))
            sec["vs_now"] = "FRESH" if age_now_h < stale_hours else "STALE-VS-NOW"
            if last_monitor_mtime is not None:
                changed = (nmt - last_monitor_mtime).total_seconds() > 60
                sec["vs_last_monitor"] = "CHANGED-SINCE-MONITOR" if changed else "UNCHANGED-SINCE-MONITOR"
                lm_epoch = (last_monitor_mtime - datetime.datetime(1970, 1, 1)).total_seconds()
                cache_items = [(os.path.basename(f), os.path.getmtime(f)) for f in fs]
                cstate, cnew_b, cnew_m, cn = champion_scope_freshness(
                    champ_pairs, champ_syms, cache_items, lm_epoch)
                sec["champion_vs_last_monitor"] = cstate
                sec["champion_matched_n"] = cn
                if cnew_m is not None:
                    sec["champion_newest_mtime_utc"] = _iso(datetime.datetime.utcfromtimestamp(cnew_m))
                    sec["champion_newest"] = cnew_b
            else:
                sec["vs_last_monitor"] = "UNKNOWN"
            sec["status"] = "OK"
        else:
            sec["status"] = "EMPTY"; rep["warnings"].append("data_cache empty")
    except Exception as e:
        sec["status"] = "ERROR"; rep["warnings"].append("data_cache: %s" % e)
    rep["sections"]["data_cache"] = sec

    if hb_path:
        sec = {"status": "UNKNOWN"}
        fp = None; age_min = None
        try:
            if not os.path.exists(hb_path):
                rstat = "ABSENT"
            else:
                try:
                    hb = json.load(open(hb_path, encoding="utf-8"))
                    ts = _parse_ts(hb.get("ts"))
                    age_min = (now - ts).total_seconds() / 60.0 if ts else None
                    fp = hb.get("fingerprint")
                    rstat = "OK"
                except Exception as e:
                    rstat = "UNREADABLE"
                    rep["warnings"].append("heartbeat 讀取失敗: %s" % e)
            live_qr = rep["sections"]["qr_core_anchor"].get("live_md5")
            live_ch = rep["sections"]["champion"].get("md5")
            verdict_hb = assess_heartbeat(rstat, fp, live_qr, live_ch, age_min, hb_stale_min)
            sec.update(status=verdict_hb, hb_path=os.path.basename(str(hb_path)),
                       age_min=(round(age_min, 1) if age_min is not None else None),
                       bot_qr_core_md5=(fp or {}).get("qr_core_md5"),
                       bot_portfolio_md5=(fp or {}).get("portfolio_md5"),
                       bot_started_utc=(fp or {}).get("started_utc"),
                       bot_guards=(fp or {}).get("guards_enabled"))
            if verdict_hb == "BOT-DRIFT":
                rep["warnings"].append("BOT-DRIFT:執行中 bot 版本≠磁碟(A-4 實錘)→ 重啟 bot 到磁碟版前,勿信任其行為與推播歸屬")
            elif verdict_hb in ("HB-STALE",):
                rep["warnings"].append("bot 心跳 %s 分鐘未更新(疑似停擺)" % sec["age_min"])
            elif verdict_hb == "HB-NO-FINGERPRINT":
                rep["warnings"].append("bot 心跳無版本指紋(iter71 前舊版)→ A-4 仍未解;重啟 bot 到新版後可自動比對")
        except Exception as e:
            sec["status"] = "ERROR"; rep["warnings"].append("heartbeat section: %s" % e)
        rep["sections"]["bot_heartbeat"] = sec

    qc  = rep["sections"]["qr_core_anchor"]["status"]
    ch  = rep["sections"]["champion"]["status"]
    dc  = rep["sections"]["data_cache"].get("vs_last_monitor", "UNKNOWN")
    vn  = rep["sections"]["data_cache"].get("vs_now", "UNKNOWN")
    verdict, exit_code, why = decide_verdict(qc, ch, dc, vn)
    rep["verdict"] = verdict; rep["exit_code"] = exit_code; rep["why"] = why
    _cs = rep["sections"]["data_cache"].get("champion_vs_last_monitor")
    if verdict == "RERUN-MONITOR" and _cs == "CHAMPION-UNCHANGED":
        rep["advisory"] = (
            "RERUN 由非-champion 快取觸發(newest=%s);champion 相關輸入(%s 檔)自上次權威監控未變 "
            "→ champion CI-2 carry-forward 實質有效,可不重跑 monitor_lanes。" % (
                rep["sections"]["data_cache"].get("newest"),
                rep["sections"]["data_cache"].get("champion_matched_n")))
    return rep


def _render(rep):
    S = rep["sections"]
    L = []
    L.append("=" * 66)
    L.append(" monitor_freshness — 監控輸入 carry-forward 閘門(唯讀 · 不下單)")
    L.append("=" * 66)
    L.append(" now(UTC): %s" % rep["now_utc"])
    q = S["qr_core_anchor"]
    L.append("  [qr_core 錨點]   %-12s live=%s bytes=%s" % (q["status"], str(q.get("live_md5"))[:8], q.get("live_bytes")))
    c = S["champion"]
    L.append("  [Champion]       %-12s lanes=%s md5=%s mtime=%s" % (
        c["status"], c.get("lanes"), str(c.get("md5"))[:8], c.get("mtime_utc")))
    m = S["last_monitor"]
    L.append("  [上次權威監控]   %-12s %s heat=%s%% alerts=%s" % (
        m["status"], m.get("file", ""), m.get("aggregate_heat_pct"), m.get("alert_count")))
    _c2 = m.get("ci2_completeness", "UNCHECKED")
    if _c2 == "OK":
        _c2msg = "七族齊全,無消失"
    elif _c2 == "DEGRADED":
        _mm = m.get("ci2_missing", [])
        _c2msg = "缺 %d 項:%s%s" % (len(_mm), ", ".join(_mm[:5]), " …" if len(_mm) > 5 else "")
    else:
        _c2msg = "未檢(無/不可讀監控或 guard 缺席)"
    L.append("  [CI-2 完整性]    %-12s %s" % (_c2, _c2msg))
    d = S["data_cache"]
    L.append("  [data_cache]     %-12s n=%s newest=%s age=%sh" % (
        d.get("vs_last_monitor", d["status"]), d.get("count"), d.get("newest_mtime_utc"), d.get("age_vs_now_hours")))
    L.append("                   vs_now=%s" % d.get("vs_now"))
    if d.get("champion_vs_last_monitor"):
        L.append("                   champion_vs_monitor=%s (newest=%s matched=%s)" % (
            d.get("champion_vs_last_monitor"), d.get("champion_newest"), d.get("champion_matched_n")))
    if "bot_heartbeat" in S:
        h = S["bot_heartbeat"]
        L.append("  [bot 心跳指紋]   %-12s age=%smin bot_qr=%s bot_pf=%s guards=%s" % (
            h["status"], h.get("age_min"), str(h.get("bot_qr_core_md5"))[:8],
            str(h.get("bot_portfolio_md5"))[:8], h.get("bot_guards")))
    if rep["warnings"]:
        L.append("  [warnings] " + "; ".join(rep["warnings"]))
    L.append("-" * 66)
    L.append("  判決: %s" % rep["verdict"])
    L.append("        %s" % rep["why"])
    if rep.get("advisory"):
        L.append("  [advisory] %s" % rep["advisory"])
    L.append("=" * 66)
    return "\n".join(L)


def main():
    ap = argparse.ArgumentParser(description="監控輸入新鮮度 / carry-forward 閘門(唯讀)")
    ap.add_argument("--json", action="store_true", help="輸出機器可讀 JSON")
    ap.add_argument("--stale-hours", type=float, default=24.0, help="快取『相對現在』視為陳舊的時數門檻(預設 24)")
    ap.add_argument("--selftest", action="store_true", help="離線純函式自我驗證(decide_verdict 決策表)")
    ap.add_argument("--hb", default=None, help="(選配)live_trader 心跳檔路徑 → 比對 bot 執行中版本指紋(P1-9,alert-only)")
    ap.add_argument("--hb-stale-min", type=float, default=10.0, help="心跳視為停擺的分鐘閾值(預設 10)")
    args = ap.parse_args()
    if args.selftest:
        try: sys.stdout.reconfigure(encoding="utf-8")
        except Exception: pass
        sys.exit(selftest())
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass
    rep = collect(stale_hours=args.stale_hours, hb_path=args.hb, hb_stale_min=args.hb_stale_min)
    print(json.dumps(rep, ensure_ascii=False, indent=2) if args.json else _render(rep))
    sys.exit(rep["exit_code"])


if __name__ == "__main__":
    main()
