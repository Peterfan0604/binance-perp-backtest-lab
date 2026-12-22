# -*- coding: utf-8 -*-
import os, shutil, subprocess, sys, time
try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass
src, out = os.path.abspath(sys.argv[1]), os.path.abspath(sys.argv[2])
AVG, LT, B1 = "soxl_avg.py", "live_trader.py", "soxl_b1.py"
M = [
    ("R01 空單的停損價用多單的公式算(少了方向)", AVG, "    w = SIGN[s] * qty * ref / equity\n    px = stop_price(ref, w, limit)", "    w = qty * ref / equity\n    px = stop_price(ref, w, limit)", "停損|調整"),
    ("R02 停損單送成開倉方向(BUY/SELL 寫反)", AVG, "                r = bx.place_stop(SYM, EXIT[s], trigger, s, q, client_id=cid)", "                r = bx.place_stop(SYM, ENTER[s], trigger, s, q, client_id=cid)", "停損|調整"),
    ("R03 數量不對的舊停損也算數(加碼後停損數量不夠)", AVG, "    good = [o for o in stops if abs(o[\"qty\"] - qty) < tol and o.get(\"trig\") == spec[\"px_s\"]][:1]", "    good = [o for o in stops if o.get(\"trig\") == spec[\"px_s\"] or abs(o[\"qty\"] - qty) >= tol][:1]", "停損|調整"),
    ("R04 停損只掛一半數量", AVG, "        o = _send(ctx, api, av, \"sl\", s, qty, spec[\"px_s\"], gen=spec[\"gen\"])", "        o = _send(ctx, api, av, \"sl\", s, qty / 2, spec[\"px_s\"], gen=spec[\"gen\"])", "停損|調整"),
    ("R05 接手沒有紀錄的部位時,虧損上限放大 5 倍", AVG, "LIMIT * (cfg[\"risk\"] if cfg[\"risk_ok\"] else DEFAULT_RISK),", "5 * LIMIT * (cfg[\"risk\"] if cfg[\"risk_ok\"] else DEFAULT_RISK),", "對帳"),
    ("R06 帳戶的 risk_scale 沒乘進風險倍數", AVG, "        risk = float(g.get(\"soxl_avg_risk\", DEFAULT_RISK)) * float(getattr(ctx, \"risk_scale\", 1.0) or 1.0)", "        risk = float(g.get(\"soxl_avg_risk\", DEFAULT_RISK))", "開關|停損"),
    ("R07 停機期間又出現的部位不平", AVG, "        why = (\"flag_off\" if not on else \"residual\" if av[\"halt\"]\n", "        why = (\"flag_off\" if not on else None if av[\"halt\"]\n", "停損|對帳"),
    ("R08 設定檔裡現成的代號也拿來當新的停機代號(下次重啟自己恢復)", AVG, "        while code is None or code in av[\"resumed\"] or code == cfg[\"resume\"]:", "        while code is None or code in av[\"resumed\"]:", "停損"),
    ("R09 正在全部平倉時照樣做新的決策", AVG, "    if av[\"halt\"] or av[\"closing\"] or av[\"plan\"] or not flag_on(ctx.guards, ctx.mode):", "    if av[\"halt\"] or av[\"plan\"] or not flag_on(ctx.guards, ctx.mode):", "停損|開關|隨機"),
    ("R10 holding() 不看還沒到終態的單(停損還掛著就讓 B1 進來)", AVG, "                                         or any(not o[\"final\"] for o in av[\"orders\"].values()))", "                                         )", "接線|開關"),
    ("R11 holding() 不看正在平倉", AVG, "bool(av.get(\"plan\") or av.get(\"closing\") or any(g[\"qty\"] > 0", "bool(av.get(\"plan\") or any(g[\"qty\"] > 0", "接線|開關"),
    ("R12 調整到一半關旗標,照樣把開倉做完", AVG, "    if not flag_on(ctx.guards, ctx.mode):\n        return \"flag_off\"\n", "", "開關"),
    ("R13 重複單號的錯誤當成被拒(之後會換單號重送)", AVG, "            if pt_guards.is_duplicate_order_err(e):\n                o[\"acc\"] = True\n            elif B1._rejected(e):", "            if B1._rejected(e) or pt_guards.is_duplicate_order_err(e):", "調整|當機"),
    ("R14 查不到結果的單不等 60 秒,馬上用部位讀數認定", AVG, "        if o[\"acc\"] and since >= (FIRED_MS if soon else LOST_MS) or failed and not o[\"acc\"] and now - o[\"sent_ms\"] >= FIRED_MS:", "        if o[\"acc\"] and since >= 0 or failed and not o[\"acc\"] and now - o[\"sent_ms\"] >= 0:", "調整|對帳|隨機"),
    ("R15 沒送成(ABSENT)的開倉單不補送", AVG, "                   else \"unknown\" if last and last[\"st\"] in (\"UNKNOWN\", \"STUCK\")\n                   else \"rejected\" if last and last[\"st\"] == \"SEND_FAIL\"", "                   else \"unknown\" if last and last[\"st\"] in (\"UNKNOWN\", \"STUCK\", \"ABSENT\")\n                   else \"rejected\" if last and last[\"st\"] == \"SEND_FAIL\"", "調整|當機"),
    ("R16 部位變多時把舊停損計畫丟掉重算(用交易所均價)", AVG, "        if gap < 0 and not (av[\"stop\"][s] or av[\"closing\"] or av[\"halt\"]):", "        if gap < 0 and not (av[\"closing\"] or av[\"halt\"]):", "對帳"),
    ("R17 部位不同的確認時間 50 秒 → 0", AVG, "        if now - av[\"short_ms\"].setdefault(key, now) < CONFIRM_MS:", "        if now - av[\"short_ms\"].setdefault(key, now) < 0:", "對帳|隨機"),
    ("R18 今天那一列也算進「已完成」(前收變成今天的價)", AVG, "        rows = [r for r in q.get(k) or [] if r[0] < today]", "        rows = [r for r in q.get(k) or [] if r[0] <= today]", "資料"),
    ("R19 前收用最高價而不是收盤", AVG, "    prev_x, prev_l = done[\"SOXX\"][-1][3], done[\"SOXL\"][-1][3]", "    prev_x, prev_l = done[\"SOXX\"][-1][1], done[\"SOXL\"][-1][3]", "資料"),
    ("R20 同一天兩列時取第一筆(09:30 那筆)而不是最後一筆", AVG, "        out[day] = (day, h, l, c)", "        out.setdefault(day, (day, h, l, c))", "資料"),
    ("R21 VIX 缺的日子不沿用前值", AVG, "    f = indicators(x.high, x.low, x.close, vix.reindex(x.index).ffill())", "    f = indicators(x.high, x.low, x.close, vix.reindex(x.index))", "訊號|資料"),
    ("R22 VIX 非正數不檢查", AVG, " and np.isfinite(v[-MIN_ROWS:]).all() and (v[-MIN_ROWS:] > 0).all()):", "):", "資料"),
    ("R23 跳動檢查只看最近 5 天", AVG, "    if not (np.abs(c[1:] / c[:-1] - 1.0) < JUMP_MAX).all():", "    if not (np.abs(c[-5:] / c[-6:-1] - 1.0) < JUMP_MAX).all():", "資料"),
    ("R24 前一個交易日只往回找 1 天(週一 / 假日後找不到)", AVG, "    for k in range(1, 12):\n        ses = B1.session(day - timedelta(days=k))", "    for k in range(1, 2):\n        ses = B1.session(day - timedelta(days=k))", "時點|資料"),
    ("R25 紐約日期一律用冬令時間", AVG, "    return (t + timedelta(hours=B1.ny_offset_h(t.date()))).date()", "    return (t + timedelta(hours=-5)).date()", "時點|資料"),
    ("R26 收盤後 2 分鐘內就當成官方收盤", AVG, "OFFICIAL_AFTER_MS = 2 * MIN ", "OFFICIAL_AFTER_MS = -1 * MIN ", "時點|資料"),
    ("R27 減倉數量無條件進位(少減一格)", AVG, "        want[tgt] = min(cur[tgt], _floor_step(need / px, step))", "        want[tgt] = min(cur[tgt], _ceil_step(need / px, step) + step)", "數量"),
    ("R28 空單的目前部位少了負號(每天都判成要調整)", AVG, "    h = SIGN[tgt] * cur[tgt] * px / equity", "    h = cur[tgt] * px / equity", "數量|調整"),
    ("R29 主程式:本模組的部位不算進風控的同標的名目(pre_trade_check)", AVG, "{**held, **LS.position_view(ctx.st), **position_view(ctx.st)}, SYM, more * p[\"P\"],", "{**held, **LS.position_view(ctx.st)}, SYM, more * p[\"P\"],", "調整|開關"),
    ("R30 平倉單送成開倉方向", AVG, "                bx.close_market(SYM, EXIT[s], q, s, client_id=cid)", "                bx.close_market(SYM, ENTER[s], q, s, client_id=cid)", "調整|停損"),
]
lo = int(sys.argv[3]) if len(sys.argv) > 3 else 0
hi = min(len(M), lo + int(sys.argv[4])) if len(sys.argv) > 4 else len(M)
env0 = {**os.environ, "AVG_FUZZ": "25", "OMP_NUM_THREADS": "1", "PYTHONDONTWRITEBYTECODE": "1"}
LOW = getattr(subprocess, "IDLE_PRIORITY_CLASS", 0)


def run(d, only):
    env = dict(env0)
    env.pop("AVG_ONLY", None)
    if only:
        env["AVG_ONLY"] = only
    try:
        r = subprocess.run([sys.executable, "-X", "utf8", "test_soxl_avg.py"], cwd=d, capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=300, env=env, creationflags=LOW)
    except subprocess.TimeoutExpired:
        return "逾時"
    if r.returncode == 0:
        return None
    bad = [l.strip()[3:60] for l in r.stdout.splitlines() if l.startswith("  XX")]
    return bad[0] if bad else "例外 " + (r.stderr.strip().splitlines() or ["?"])[-1][:70]


if "check" in sys.argv:
    for k, (name, fn, a, b, hint) in enumerate(M):
        n = open(os.path.join(src, fn), "rb").read().decode("utf-8").count(a)
        print(k, "OK" if n == 1 else f"★ PATTERN x{n}", name)
    sys.exit()
os.makedirs(out, exist_ok=True)
alive, t0 = 0, time.time()
for k in range(lo, hi):
    name, fn, a, b, hint = M[k]
    text = open(os.path.join(src, fn), "rb").read().decode("utf-8")
    if text.count(a) != 1:
        res = f"★ PATTERN x{text.count(a)}"
    else:
        d = os.path.join(out, f"r{k}")
        shutil.rmtree(d, ignore_errors=True)
        shutil.copytree(src, d, ignore=shutil.ignore_patterns("__pycache__", "logs", "*.log"))
        open(os.path.join(d, fn), "wb").write(text.replace(a, b).encode("utf-8"))
        got = run(d, hint)
        full = False
        if not got:
            got, full = run(d, None), True
        res = ("抓到" + ("(完整測試才抓到)" if full else "") + ":" + got) if got else "★存活"
        shutil.rmtree(d, ignore_errors=True)
    alive += "★" in res
    print(f"{k:3d} {res[:70]:<72} {name}", flush=True)
print(f"第 {lo} ~ {hi - 1} 個(共 {len(M)} 個):存活 {alive} / {hi - lo};{time.time() - t0:.0f} 秒")
