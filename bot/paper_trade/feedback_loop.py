# -*- coding: utf-8 -*-
import argparse
import configparser
import json
import os
import subprocess
import sys
import time
import traceback
import urllib.request
from datetime import datetime, timezone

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
SUG_CLOSE_ONLY = "建議 close_only"
SUG_DELIST = "建議下架"
SUG_CUSUM = "CUSUM劣化警示"
SUG_OK = "正常"
SUG_NA = "n/a"

PUSH_MIN_INTERVAL_H = 24.0
TOOL_TIMEOUT_S = 20 * 60
MONITOR_TIMEOUT_S = 40 * 60
DISCORD_MAX_CHARS = 1900
STALE_H = {"degradation": 12.0, "tca": 12.0, "monitor": 48.0, "champion": None, "heartbeat": 0.5,
           "tca_cost_table": None}
TAG = "[feedback]"
EXPORT_TABLE_WARN = ("--export-table 已開:每輪將覆寫研究倉 research_out/tca_cost_table.json"
                     "(研究端/晉升/CI-2/paper 結算的成本模型 = G1 變更被自動化;tca_slippage 檔頭要求人工檢視)")


def _now():
    return datetime.now(timezone.utc)


def _iso(dt):
    return dt.isoformat(timespec="seconds")


def _parse_iso(s):
    if not s:
        return None
    try:
        dt = datetime.fromisoformat(str(s).replace("Z", "+00:00"))
    except Exception:
        return None
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt


def _age_h(ts_iso, now):
    dt = _parse_iso(ts_iso)
    if dt is None:
        return None
    return (now - dt).total_seconds() / 3600.0


def _mtime_iso(path):
    try:
        return _iso(datetime.fromtimestamp(os.path.getmtime(path), tz=timezone.utc))
    except Exception:
        return None


def _load_json(path):
    if not path or not os.path.exists(path):
        return None, "missing"
    try:
        with open(path, encoding="utf-8") as f:
            return json.load(f), None
    except Exception as e:
        return None, f"{type(e).__name__}: {e}"


def atomic_write_json(path, obj):
    tmp = path + ".tmp"
    try:
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(obj, f, ensure_ascii=False, indent=1)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
    except BaseException:
        try:
            if os.path.exists(tmp):
                os.remove(tmp)
        finally:
            raise


def atomic_write_text(path, text):
    tmp = path + ".tmp"
    try:
        with open(tmp, "w", encoding="utf-8") as f:
            f.write(text)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
    except BaseException:
        try:
            if os.path.exists(tmp):
                os.remove(tmp)
        finally:
            raise


def _fmt(v, spec="{:+.2f}", na="n/a"):
    if v is None:
        return na
    try:
        return spec.format(v)
    except Exception:
        return str(v)


def default_paths(mode):
    logs = os.path.join(ROOT, "logs")
    rd = research_path.resolve(check=False)
    ro = os.path.join(rd, "research_out")
    return {
        "mode": mode,
        "logs_dir": logs,
        "research_dir": rd,
        "degradation": os.path.join(logs, "live_degradation_report.json"),
        "tca": os.path.join(logs, "tca_report.json"),
        "monitor": os.path.join(ro, "lane_monitor_latest.json"),
        "champion": os.path.join(ro, "stock_portfolio.json"),
        "heartbeat": os.path.join(logs, f"live_{mode}_heartbeat.json"),
        "ledger_dir": os.path.join(ro, "ledger"),
        "tca_cost_table": os.path.join(ro, "tca_cost_table.json"),
        "out_json": os.path.join(logs, "feedback_latest.json"),
        "out_md": os.path.join(logs, "feedback_latest.md"),
        "state": os.path.join(logs, "feedback_state.json"),
        "hb_out": os.path.join(logs, "feedback_heartbeat.json"),
    }


def suggest_from_row(row, thr=None):
    thr = thr or {}
    zc = float(thr.get("z_close_only", Z_CLOSE_ONLY))
    zd = float(thr.get("z_delist", Z_DELIST))
    mn = int(thr.get("min_n", MIN_N))
    z_oos = row.get("z_vs_oos")
    if z_oos is not None:
        z, n = z_oos, row.get("n_ratio", row.get("n_live"))
    else:
        z, n = row.get("z_vs_zero"), row.get("n_live")
    sug = None
    if z is not None and n is not None and n >= mn:
        if z <= zd:
            sug = SUG_DELIST
        elif z <= zc:
            sug = SUG_CLOSE_ONLY
    if row.get("cusum_alert") and sug is None:
        sug = SUG_CUSUM
    return sug


def _champion_lanes(obj):
    if obj is None:
        return []
    lanes = obj.get("portfolio", []) if isinstance(obj, dict) else obj
    out = []
    for s in lanes or []:
        if isinstance(s, dict) and s.get("id"):
            out.append({"id": s["id"], "symbol": s.get("symbol"), "timeframe": s.get("timeframe")})
    return out


def _ci2_status(lane_id, mon):
    if mon is None:
        return "n/a"
    entry = None
    for l in mon.get("lanes", []) or []:
        if isinstance(l, dict) and l.get("id") == lane_id:
            entry = l
            break
    if entry is None:
        return "未監控"
    if entry.get("status") == "data_unavailable":
        return "no_data"
    tags = []
    for a in mon.get("alerts", []) or []:
        head, sep, rest = str(a).partition(":")
        if not sep:
            continue
        toks = rest.strip().split()
        if toks and toks[0] == lane_id and head.strip() not in tags:
            tags.append(head.strip())
    return ",".join(tags) if tags else "無告警"


def _tca_leg(rep, symbol):
    if not rep or not symbol:
        return None, None
    r = rep.get(symbol)
    if not isinstance(r, dict):
        return None, None
    return r.get("p50_bps"), r.get("n")


def _tca_for_symbol(tca, symbol):
    if tca is None:
        return {"entry_bps": None, "entry_n": None, "exit_bps": None, "exit_n": None, "exit_src": None}
    e_bps, e_n = _tca_leg(tca.get("entry_slippage"), symbol)
    x_bps, x_n = _tca_leg(tca.get("exit_slippage_fills"), symbol)
    src = "fills" if x_bps is not None else None
    if x_bps is None:
        x_bps, x_n = _tca_leg(tca.get("exit_slippage_estimate"), symbol)
        src = "est" if x_bps is not None else None
    return {"entry_bps": e_bps, "entry_n": e_n, "exit_bps": x_bps, "exit_n": x_n, "exit_src": src}


def aggregate(paths, now=None):
    now = now or _now()
    errors = []
    sources = {}

    def _src(name, path, obj, err, ts_inside=None):
        ts = ts_inside or _mtime_iso(path)
        age = _age_h(ts, now) if ts else None
        stale_h = STALE_H.get(name)
        sources[name] = {"path": path, "ok": err is None, "err": err, "updated_utc": ts,
                         "age_h": round(age, 2) if age is not None else None,
                         "stale": bool(stale_h is not None and age is not None and age > stale_h)}
        if err is not None:
            errors.append(f"來源 {name} 不可用:{err}({path})")
        return obj

    deg = _src("degradation", paths["degradation"], *_load_json(paths["degradation"]))
    tca = _src("tca", paths["tca"], *_load_json(paths["tca"]))
    mon_obj, mon_err = _load_json(paths["monitor"])
    mon = _src("monitor", paths["monitor"], mon_obj, mon_err,
               ts_inside=(mon_obj or {}).get("generated_utc") if isinstance(mon_obj, dict) else None)
    ch_obj, ch_err = _load_json(paths["champion"])
    ch_ts = None
    if isinstance(ch_obj, dict):
        ch_ts = (ch_obj.get("_generated") or {}).get("timestamp") if isinstance(ch_obj.get("_generated"), dict) else None
    champ = _src("champion", paths["champion"], ch_obj, ch_err, ts_inside=ch_ts)
    hb_obj, hb_err = _load_json(paths["heartbeat"])
    hb = _src("heartbeat", paths["heartbeat"], hb_obj, hb_err,
              ts_inside=(hb_obj or {}).get("ts") if isinstance(hb_obj, dict) else None)
    ledger_dir = paths.get("ledger_dir")
    ledger_ok = bool(ledger_dir and os.path.isdir(ledger_dir))
    sources["ledger_dir"] = {"path": ledger_dir, "ok": ledger_ok, "err": None if ledger_ok else "missing",
                             "updated_utc": _mtime_iso(ledger_dir) if ledger_ok else None, "age_h": None, "stale": False}
    if not ledger_ok:
        errors.append(f"來源 ledger_dir 不可用:missing({ledger_dir})")
    ct_path = paths.get("tca_cost_table")
    ct_obj, ct_err = _load_json(ct_path)
    ct_ts = None
    if isinstance(ct_obj, dict) and isinstance(ct_obj.get("_meta"), dict):
        ct_ts = ct_obj["_meta"].get("generated_utc")
    ct_ts = ct_ts or (_mtime_iso(ct_path) if ct_path else None)
    ct_age = _age_h(ct_ts, now) if ct_ts else None
    sources["tca_cost_table"] = {"path": ct_path, "ok": ct_err is None,
                                 "err": None if ct_err is None else f"{ct_err}(研究端退回全域預設;非錯誤)",
                                 "updated_utc": ct_ts, "age_h": round(ct_age, 2) if ct_age is not None else None,
                                 "stale": False,
                                 "n_symbols": len(ct_obj.get("symbols") or {}) if isinstance(ct_obj, dict) else None}

    thr = (deg or {}).get("thresholds") if isinstance(deg, dict) else None
    deg_rows = {}
    if isinstance(deg, dict):
        for r in deg.get("lanes", []) or []:
            if isinstance(r, dict) and r.get("lane"):
                deg_rows[r["lane"]] = r
    sb = (hb or {}).get("scoreboard") if isinstance(hb, dict) else None
    sb = sb if isinstance(sb, dict) else None
    bot_lanes = set((hb or {}).get("lanes", {}).keys()) if isinstance(hb, dict) and isinstance(hb.get("lanes"), dict) else None

    lanes = _champion_lanes(champ)
    rows, suggestions, missing_ledger = [], {}, []
    for sp in lanes:
        lid = sp["id"]
        r = deg_rows.get(lid)
        s = (sb or {}).get(lid) if sb else None
        s = s if isinstance(s, dict) else None
        z_oos = r.get("z_vs_oos") if r else None
        z0 = r.get("z_vs_zero") if r else None
        z_used, z_src = (z_oos, "oos") if z_oos is not None else ((z0, "zero") if z0 is not None else (None, None))
        sug_tool = r.get("suggestion") if r else None
        sug_derived = suggest_from_row(r, thr) if r else None
        if r is not None and "suggestion" in r:
            sug, sug_src = sug_tool, "tool"
            if sug_tool != sug_derived:
                errors.append(f"建議不一致 {lid}:工具={sug_tool!r} 推導={sug_derived!r}(檢查 live_degradation 規則是否變更)")
        else:
            sug, sug_src = sug_derived, ("derived" if r else None)
        ledger_has = (os.path.isfile(os.path.join(ledger_dir, f"{lid}.csv")) if ledger_ok else None)
        if ledger_ok and not ledger_has:
            missing_ledger.append(lid)
        tca_row = _tca_for_symbol(tca, sp.get("symbol"))
        n_live = r.get("n_live") if r else None
        rows.append({
            "lane": lid, "symbol": sp.get("symbol"), "timeframe": sp.get("timeframe"),
            "in_bot": (lid in bot_lanes) if bot_lanes is not None else None,
            "n_live": n_live, "n_ratio": r.get("n_ratio") if r else None, "n_est": r.get("n_est") if r else None,
            "sum_pnl": r.get("sum_pnl") if r else None,
            "closed_sb": s.get("closed") if s else None, "realized_sb": s.get("realized") if s else None,
            "wr_sb": s.get("win_rate") if s else None, "ev_sb": s.get("ev_per_trade") if s else None,
            "z_vs_oos": z_oos, "z_vs_zero": z0, "z_used": z_used, "z_src": z_src,
            "cusum_sigma": r.get("cusum_sigma") if r else None, "cusum_alert": bool(r.get("cusum_alert")) if r else None,
            "suggestion": sug, "suggestion_src": sug_src,
            "tca": tca_row, "ci2": _ci2_status(lid, mon), "ledger": ledger_has,
        })
        suggestions[lid] = sug or (SUG_OK if r is not None else SUG_NA)

    others = []
    current_ids = {sp["id"] for sp in lanes}
    bot_only = sorted(bot_lanes - current_ids) if bot_lanes is not None else None
    bot_only_set = set(bot_only or [])
    for lid, r in sorted(deg_rows.items()):
        if lid in current_ids:
            continue
        sug = r.get("suggestion") if "suggestion" in r else suggest_from_row(r, thr)
        if sug:
            z_oos, z0 = r.get("z_vs_oos"), r.get("z_vs_zero")
            others.append({"lane": lid, "n_live": r.get("n_live"),
                           "z_used": z_oos if z_oos is not None else z0,
                           "z_src": "oos" if z_oos is not None else "zero", "suggestion": sug,
                           "in_bot": lid in bot_only_set})
        if lid in bot_only_set:
            suggestions[lid] = sug or SUG_OK

    return {
        "generated_utc": _iso(now), "mode": paths.get("mode"),
        "thresholds": thr or {"z_close_only": Z_CLOSE_ONLY, "z_delist": Z_DELIST, "min_n": MIN_N},
        "sources": sources, "lanes": rows, "suggestions": suggestions,
        "missing_ledger": missing_ledger, "others_flagged": others, "bot_only_lanes": bot_only,
        "errors": errors,
    }


def _z_cell(row):
    if row.get("z_used") is None:
        return "n/a"
    z = _fmt(row["z_used"])
    return z if row.get("z_src") == "oos" else f"{z} (z0)"


def _cusum_cell(row):
    if row.get("cusum_sigma") is None:
        return "n/a"
    return _fmt(row["cusum_sigma"], "{:+.1f}") + ("!" if row.get("cusum_alert") else "")


def _sug_cell(row, thr):
    sug = row.get("suggestion")
    if sug:
        return sug
    if row.get("n_live") is None:
        return "n/a"
    mn = int((thr or {}).get("min_n", MIN_N))
    zc = float((thr or {}).get("z_close_only", Z_CLOSE_ONLY))
    n_used = row.get("n_ratio") if row.get("z_src") == "oos" else row.get("n_live")
    if n_used is not None and n_used >= mn:
        return SUG_OK
    z = row.get("z_used")
    if z is not None and z <= zc:
        return f"樣本不足(n<{mn};z 已越線)"
    return f"{SUG_OK}(n<{mn})"


def _tca_cell(row):
    t = row.get("tca") or {}
    if t.get("entry_bps") is None and t.get("exit_bps") is None:
        return "n/a"
    e = f"{_fmt(t.get('entry_bps'), '{:+.1f}')}(n{t.get('entry_n') if t.get('entry_n') is not None else '?'})" if t.get("entry_bps") is not None else "—"
    x = f"{_fmt(t.get('exit_bps'), '{:+.1f}')}(n{t.get('exit_n') if t.get('exit_n') is not None else '?'})" if t.get("exit_bps") is not None else "—"
    return f"{e} / {x}"


def _ledger_cell(row):
    v = row.get("ledger")
    return "n/a" if v is None else ("有" if v else "缺")


def render_md(report, state=None):
    thr = report.get("thresholds") or {}
    L = []
    L.append(f"# feedback_latest — 回饋迴路報告(mode={report.get('mode')})")
    L.append("")
    L.append(f"generated: {report.get('generated_utc')}  ·  alert-only:本表不改 champion / guards,建議由使用者裁決")
    L.append("")
    L.append("## 來源")
    L.append("")
    L.append("| 來源 | 狀態 | 更新時間(UTC) | 距今(h) |")
    L.append("|---|---|---|---|")
    for name, s in (report.get("sources") or {}).items():
        st = "OK" if s.get("ok") else f"n/a({s.get('err')})"
        if s.get("stale"):
            st += " ⚠stale"
        if s.get("n_symbols") is not None:
            st += f"({s['n_symbols']} symbols;G1,本服務預設不改寫)"
        L.append(f"| {name} | {st} | {s.get('updated_utc') or 'n/a'} | {_fmt(s.get('age_h'), '{:.1f}')} |")
    L.append("")
    L.append("## 現役 lane(champion stock_portfolio.json)")
    L.append("")
    L.append("| lane | live n | realized | wr | z_vs_oos | cusum(σ) | 建議 | tca 進場/出場 bps | CI-2 狀態 | ledger 有無 |")
    L.append("|---|---|---|---|---|---|---|---|---|---|")
    for r in report.get("lanes") or []:
        n_cell = _fmt(r.get("n_live"), "{:d}") if r.get("n_live") is not None else (
            f"{_fmt(r.get('closed_sb'), '{:d}')} (sb)" if r.get("closed_sb") is not None else "n/a")
        realized = _fmt(r.get("realized_sb")) if r.get("realized_sb") is not None else (
            f"{_fmt(r.get('sum_pnl'))} (deg)" if r.get("sum_pnl") is not None else "n/a")
        wr = _fmt(r.get("wr_sb"), "{:.2f}")
        lane_lbl = r["lane"] + ("" if r.get("in_bot") in (True, None) else " (bot未載入)")
        L.append(f"| {lane_lbl} | {n_cell} | {realized} | {wr} | {_z_cell(r)} | {_cusum_cell(r)} | "
                 f"{_sug_cell(r, thr)} | {_tca_cell(r)} | {r.get('ci2')} | {_ledger_cell(r)} |")
    if not report.get("lanes"):
        L.append("| (champion 不可用 → 無現役 lane) | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a |")
    L.append("")
    L.append(f"口徑:z_vs_oos = live pnl/notional 均值 vs OOS 分佈(DD-26);標 (z0) 者為備援 z_vs_zero(OOS 無 sd 或 close 無 notional,"
             f"lane 自身 t 統計量,不可直接與 OOS 門檻比較)。建議門檻 z≤{thr.get('z_close_only', Z_CLOSE_ONLY)} 且 n≥{thr.get('min_n', MIN_N)} → close_only,"
             f"z≤{thr.get('z_delist', Z_DELIST)} → 下架;cusum>5σ 打 !。realized/wr 取 heartbeat scoreboard(bot 本次啟動起算),"
             f"live n 取劣化報告樣本數(全 log);(sb)/(deg) 標示退化來源。tca 為 p50 bps(正=不利),出場腿為離線估計(--fetch 精算另標)。")
    L.append("")
    L.append("## 缺 ledger(research_out/ledger/<lane>.csv)")
    L.append("")
    ml = report.get("missing_ledger") or []
    if ml:
        for x in ml:
            L.append(f"- {x}")
        L.append("")
        L.append("→ 缺 ledger = monitor_lanes 自該 lane 上架後從未跑過;CI-2 / MFE / 出場歸因全是 n/a。跑一次 monitor_lanes.py 即補齊。")
    else:
        L.append("- 無" if report.get("sources", {}).get("ledger_dir", {}).get("ok") else "- n/a(ledger 目錄不可用)")
    L.append("")
    others = report.get("others_flagged") or []
    L.append("## 非現役但劣化報告仍有建議的 lane(歷史樣本;資訊保留;標 ★bot已載入 者仍在下單、已納入推播去重)")
    L.append("")
    if others:
        for o in others:
            L.append(f"- {o['lane']}: n={o.get('n_live')} z_{o.get('z_src')}={_fmt(o.get('z_used'))} → {o.get('suggestion')}"
                     + (" ★bot已載入" if o.get("in_bot") else ""))
    else:
        L.append("- 無")
    L.append("")
    if report.get("bot_only_lanes"):
        L.append("## bot 已載入但不在 champion 的 lane(extra / weekend / research lanes)")
        L.append("")
        for x in report["bot_only_lanes"]:
            L.append(f"- {x}")
        L.append("")
    L.append("## 各工具最後成功 / 失敗(本服務執行紀錄)")
    L.append("")
    st = state or {}
    lo, le = st.get("last_ok") or {}, st.get("last_err") or {}
    for tool in ("degradation", "tca", "monitor"):
        okts = lo.get(tool) or "從未成功"
        er = le.get(tool)
        er_s = f";最後失敗 {er.get('ts')}:{er.get('msg')}" if isinstance(er, dict) else ""
        L.append(f"- {tool}: 最後成功 {okts}{er_s}")
    L.append("")
    L.append("## errors")
    L.append("")
    errs = report.get("errors") or []
    if errs:
        for e in errs:
            L.append(f"- {e}")
    else:
        L.append("- 無")
    L.append("")
    return "\n".join(L)


def _short_ts(ts_iso):
    dt = _parse_iso(ts_iso)
    return dt.strftime("%m-%d %H:%MZ") if dt else "n/a"


def build_push_message(report, state=None, reason=""):
    thr = report.get("thresholds") or {}
    st = state or {}
    lo = st.get("last_ok") or {}
    lines = [f"📊 feedback_loop[{report.get('mode')}] {_short_ts(report.get('generated_utc'))}" + (f"(原因:{reason})" if reason else "")]
    flagged = 0
    for r in report.get("lanes") or []:
        sug = _sug_cell(r, thr)
        mark = ("🔴" if sug == SUG_DELIST else "🟠" if sug in (SUG_CLOSE_ONLY, SUG_CUSUM)
                else "🟡" if sug.startswith("樣本不足") else "⚪" if sug == SUG_NA else "🟢")
        if r.get("suggestion"):
            flagged += 1
        n_s = _fmt(r.get("n_live"), "{:d}") if r.get("n_live") is not None else "n/a"
        lines.append(f"{mark} {r['lane']} n={n_s} z={_z_cell(r)} cusum={_cusum_cell(r)} → {sug} | tca {_tca_cell(r)} | CI-2 {r.get('ci2')} | ledger {_ledger_cell(r)}"
                     + ("" if r.get("in_bot") in (True, None) else " | ⚠bot未載入"))
    if not report.get("lanes"):
        lines.append("⚠ champion 不可用 → 無現役 lane")
    ml = report.get("missing_ledger") or []
    lines.append("缺 ledger:" + (", ".join(ml) if ml else "無"))
    others = report.get("others_flagged") or []
    bot_flagged = [o for o in others if o.get("in_bot")]
    hist_flagged = [o for o in others if not o.get("in_bot")]
    if bot_flagged:
        lines.append("⚠ bot 已載入(非 champion)有建議:" + "; ".join(f"{o['lane']}→{o['suggestion']}" for o in bot_flagged))
    if hist_flagged:
        lines.append("非現役仍有建議:" + "; ".join(f"{o['lane']}→{o['suggestion']}" for o in hist_flagged))
    lines.append("工具最後成功:" + " | ".join(f"{t} {_short_ts(lo.get(t)) if lo.get(t) else '從未'}" for t in ("degradation", "tca", "monitor")))
    stale = [n for n, s in (report.get("sources") or {}).items() if s.get("stale") or not s.get("ok")]
    if stale:
        lines.append("來源 stale/缺:" + ", ".join(stale))
    errs = report.get("errors") or []
    if errs:
        lines.append(f"errors {len(errs)} 條(見 logs/feedback_latest.md)")
    msg = "\n".join(lines)
    if len(msg) > DISCORD_MAX_CHARS:
        msg = msg[:DISCORD_MAX_CHARS - 20] + "\n…(截斷)"
    return msg


def should_push(state, suggestions, now, min_interval_h=PUSH_MIN_INTERVAL_H):
    st = state or {}
    last_ts = _parse_iso(st.get("last_push_utc"))
    last_s = st.get("last_push_suggestions")
    if last_ts is None or not isinstance(last_s, dict):
        return True, "首次推播"
    if dict(suggestions) != dict(last_s):
        return True, "建議集合有變"
    age_h = (now - last_ts).total_seconds() / 3600.0
    if age_h >= min_interval_h:
        return True, f"距上次推播 {age_h:.1f}h ≥ {min_interval_h:g}h"
    return False, f"建議未變且距上次 {age_h:.1f}h < {min_interval_h:g}h"


def webhook_url():
    w = os.environ.get("DISCORD_WEBHOOK", "")
    if w:
        return w
    ini = os.path.join(ROOT, "config.ini")
    if os.path.exists(ini):
        try:
            cp = configparser.ConfigParser()
            cp.read(ini, encoding="utf-8")
            return cp.get("discord", "webhook", fallback="")
        except Exception:
            pass
    return ""


def push(webhook, content):
    if not webhook:
        print(f"{TAG} (no webhook):\n{content}")
        return True
    try:
        req = urllib.request.Request(webhook, data=json.dumps({"content": content}).encode("utf-8"),
                                     headers={"Content-Type": "application/json",
                                              "User-Agent": "Mozilla/5.0 (feedback_loop)"})
        urllib.request.urlopen(req, timeout=10).read()
        return True
    except Exception as e:
        print(f"{TAG} push failed: {type(e).__name__}: {e}")
        return False


def run_tool(cmd, cwd, timeout_s):
    env = dict(os.environ)
    env["PYTHONIOENCODING"] = "utf-8"
    t0 = time.time()
    try:
        p = subprocess.run(cmd, cwd=cwd, capture_output=True, timeout=timeout_s, env=env)
    except subprocess.TimeoutExpired:
        return False, f"timeout {timeout_s}s", time.time() - t0
    except Exception as e:
        return False, f"{type(e).__name__}: {e}", time.time() - t0
    secs = time.time() - t0
    out = (p.stdout or b"").decode("utf-8", errors="replace")
    err = (p.stderr or b"").decode("utf-8", errors="replace")
    tail = [ln for ln in out.splitlines() if ln.strip()][-12:]
    for ln in tail:
        print(f"{TAG}   | {ln}")
    if p.returncode != 0:
        etail = " / ".join([ln for ln in err.splitlines() if ln.strip()][-3:])[:400]
        return False, f"exit {p.returncode}: {etail or '(no stderr)'}", secs
    return True, "ok", secs


def _load_state(path):
    st, _err = _load_json(path)
    return st if isinstance(st, dict) else {}


def _record(state, tool, ok, msg, now):
    state.setdefault("last_ok", {})
    state.setdefault("last_err", {})
    if ok:
        state["last_ok"][tool] = _iso(now)
    else:
        state["last_err"][tool] = {"ts": _iso(now), "msg": msg}


def run_round(paths, state, *, skip_run=False, fetch=False, no_push=False,
              monitor_every_h=24.0, now=None, export_table=False):
    now = now or _now()
    state.setdefault("rounds", 0)
    state.setdefault("last_ok", {})
    state.setdefault("last_err", {})
    state["rounds"] += 1
    round_errors = []

    if not skip_run:
        ok, msg, secs = run_tool([sys.executable, "-u", os.path.join(HERE, "live_degradation.py"), "--mode", paths["mode"]],
                                 HERE, TOOL_TIMEOUT_S)
        print(f"{TAG} degradation: {msg} ({secs:.1f}s)")
        _record(state, "degradation", ok, msg, _now())
        if not ok:
            round_errors.append(f"live_degradation 失敗:{msg}")
        cmd = [sys.executable, "-u", os.path.join(HERE, "tca_slippage.py"), "--mode", paths["mode"]]
        if export_table:
            cmd.append("--export-table")
            print(f"{TAG} ⚠ {EXPORT_TABLE_WARN}")
        if fetch:
            cmd.append("--fetch")
            print(f"{TAG} tca --fetch:本機連網(簽章唯讀 GET userTrades)")
        ok, msg, secs = run_tool(cmd, HERE, TOOL_TIMEOUT_S)
        print(f"{TAG} tca: {msg} ({secs:.1f}s)")
        _record(state, "tca", ok, msg, _now())
        if not ok:
            round_errors.append(f"tca_slippage 失敗:{msg}")
        last_try = _parse_iso(state.get("last_monitor_attempt_utc"))
        due = last_try is None or (now - last_try).total_seconds() / 3600.0 >= monitor_every_h
        if due:
            rd = paths.get("research_dir")
            script = os.path.join(rd or "", "monitor_lanes.py")
            state["last_monitor_attempt_utc"] = _iso(now)
            if rd and os.path.isfile(script):
                ok, msg, secs = run_tool([sys.executable, "-u", script], rd, MONITOR_TIMEOUT_S)
                print(f"{TAG} monitor_lanes: {msg} ({secs:.0f}s)")
            else:
                ok, msg = False, f"找不到 {script}(研究倉未解析;設 {research_path.ENV_VAR})"
                print(f"{TAG} monitor_lanes: {msg}")
            _record(state, "monitor", ok, msg, _now())
            if not ok:
                round_errors.append(f"monitor_lanes 失敗:{msg}")
        else:
            print(f"{TAG} monitor_lanes: 未到期(上次嘗試 {state.get('last_monitor_attempt_utc')},每 {monitor_every_h:g}h)")
    else:
        print(f"{TAG} --skip-run:略過子程序,只做離線聚合")

    report = aggregate(paths, now=now)
    report["errors"] = round_errors + report["errors"]
    report["round"] = state["rounds"]
    report["skip_run"] = bool(skip_run)
    atomic_write_json(paths["out_json"], report)
    atomic_write_text(paths["out_md"], render_md(report, state))
    print(f"{TAG} 報告 → {paths['out_md']}({len(report['lanes'])} 現役 lane,{len(report['errors'])} errors)")

    pushed = False
    if no_push:
        print(f"{TAG} --no-push:靜音(不讀 webhook、不更新推播狀態)")
    else:
        do, why = should_push(state, report["suggestions"], now)
        if do:
            msg = build_push_message(report, state, why)
            pushed = push(webhook_url(), msg)
            if pushed:
                state["last_push_utc"] = _iso(now)
                state["last_push_suggestions"] = dict(report["suggestions"])
            print(f"{TAG} 推播:{why} → {'已送' if pushed else '失敗(下輪再試)'}")
        else:
            print(f"{TAG} 不推播:{why}")

    state["last_round_utc"] = _iso(now)
    atomic_write_json(paths["state"], state)
    atomic_write_json(paths["hb_out"], {
        "ts": _iso(_now()), "mode": paths["mode"], "round": state["rounds"], "skip_run": bool(skip_run),
        "last_ok": state.get("last_ok", {}), "last_err": state.get("last_err", {}),
        "n_errors": len(report["errors"]), "pushed": pushed,
        "suggestions": report["suggestions"], "missing_ledger": report["missing_ledger"],
    })
    return report, pushed


def main(argv=None):
    ap = argparse.ArgumentParser(description="回饋迴路常駐服務(alert-only;不下單、不動 champion)")
    ap.add_argument("--mode", default="real")
    ap.add_argument("--interval-h", type=float, default=6.0, help="主迴圈週期(小時)")
    ap.add_argument("--monitor-every-h", type=float, default=24.0, help="研究倉 monitor_lanes 週期(小時)")
    ap.add_argument("--once", action="store_true", help="跑一輪就退出")
    ap.add_argument("--skip-run", action="store_true", help="不跑子程序,只做離線聚合 d–f(測試/首跑)")
    ap.add_argument("--fetch", action="store_true", help="tca 加 --fetch(本機連網、簽章唯讀)")
    ap.add_argument("--export-table", action="store_true",
                    help="tca 加 --export-table:每輪自動覆寫研究倉 research_out/tca_cost_table.json(G1 成本模型;預設不給,開啟時印警告)")
    ap.add_argument("--no-push", action="store_true", help="不推 Discord(也不讀 webhook)")
    a = ap.parse_args(argv)

    paths = default_paths(a.mode)
    os.makedirs(paths["logs_dir"], exist_ok=True)
    print(f"{TAG} mode={a.mode} interval={a.interval_h:g}h monitor_every={a.monitor_every_h:g}h "
          f"once={a.once} skip_run={a.skip_run} fetch={a.fetch} export_table={a.export_table} no_push={a.no_push}")
    print(f"{TAG} research_dir={paths['research_dir']}({'OK' if os.path.isfile(os.path.join(paths['research_dir'], research_path.MARKER)) else '未找到錨點檔,研究倉來源將標 n/a'})")
    if a.export_table:
        print(f"{TAG} ⚠ {EXPORT_TABLE_WARN}")
    print(f"{TAG} 存活訊號 = 每 {PUSH_MIN_INTERVAL_H:g}h 的 Discord 存活推播(無程式盯 feedback_heartbeat.json);缺席即服務已死")

    while True:
        t0 = time.time()
        state = _load_state(paths["state"])
        try:
            run_round(paths, state, skip_run=a.skip_run, fetch=a.fetch, no_push=a.no_push,
                      monitor_every_h=a.monitor_every_h, export_table=a.export_table)
        except KeyboardInterrupt:
            raise
        except Exception as e:
            tb = traceback.format_exc()
            print(f"{TAG} round 例外:{type(e).__name__}: {e}\n{tb}")
            try:
                state.setdefault("last_err", {})["round"] = {"ts": _iso(_now()), "msg": f"{type(e).__name__}: {e}"}
                atomic_write_json(paths["hb_out"], {"ts": _iso(_now()), "mode": a.mode, "round": state.get("rounds"),
                                                    "last_ok": state.get("last_ok", {}), "last_err": state.get("last_err", {}),
                                                    "n_errors": 1, "pushed": False, "round_exception": f"{type(e).__name__}: {e}"})
                atomic_write_json(paths["state"], state)
            except Exception as e2:
                print(f"{TAG} heartbeat 也寫不出去:{type(e2).__name__}: {e2}")
        if a.once:
            return 0
        wait = max(60.0, a.interval_h * 3600.0 - (time.time() - t0))
        print(f"{TAG} 下一輪 {wait / 3600.0:.2f}h 後(Ctrl+C 結束)")
        try:
            time.sleep(wait)
        except KeyboardInterrupt:
            print(f"{TAG} 使用者中止")
            return 0


if __name__ == "__main__":
    sys.exit(main())
