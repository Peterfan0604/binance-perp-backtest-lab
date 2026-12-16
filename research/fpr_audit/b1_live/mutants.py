import os, shutil, subprocess, sys, concurrent.futures as cf
src, out = sys.argv[1], sys.argv[2]
base = open(os.path.join(src, "soxl_b1.py"), encoding="utf-8").read()
M = [
("邊界用前收而非跳空", "max(open_px, prev_close) * (1.0 + sigma)", "prev_close * (1.0 + sigma)"),
("σ 偷看今天", "    moves, prev_close, d = [], None, day\n", "    moves, prev_close, d = [], None, day + timedelta(days=1)\n"),
("停損放錯邊", 'd["L_s"] if s == "LONG" else d["U_s"])\n', 'd["U_s"] if s == "LONG" else d["L_s"])\n'),
("停損沒掛就撤對面", "        if _ensure_stop(ctx, api, d, pos, live[0], now):\n            _cancel", "        _ensure_stop(ctx, api, d, pos, live[0], now)\n        if True:\n            _cancel"),
("成交後不撤對面", '            _cancel(ctx, api, d, pos, _orders(d, "en"))           # 停損確認在了', "            pass  # 停損確認在了"),
("收盤不平倉", 'else "close" if now >= d["close_ms"] else None)\n    live', "else None)\n    live"),
("-2021 不立刻平", 'd["closing"] = "stop"', "pass"),
("停損失敗不平倉", 'd["closing"] = "no_stop"', "pass"),
("讀到一次不同就相信部位讀數", "CONFIRM_MS = 50 * 1000", "CONFIRM_MS = 0"),
("讀取失敗不重新計時", 'd["short_ms"], d["urgent"] = {}, True', 'd["urgent"] = True'),
("觸發後的子單 NEW 當成還掛著(停損)", 'if any(o.get("fired") or not o["acc"] for o in stops):', 'if any(not o["acc"] for o in stops):'),
("觸發後的子單 NEW 仍送平倉", ' or any(o.get("fired") for o in _orders(d, "sl", s))', ""),
("停損送出不明就當掛上", 'if any(o.get("fired") or not o["acc"] for o in stops):', 'if any(o.get("fired") for o in stops):'),
("平倉結果不明就重送", 'if _orders(d, "cl", s) or', "if"),
("收工前不掃殘留掛單", " and _sweep(ctx, api):\n        return True", ":\n        return True"),
("收工前不看部位", 'if not left and all(q <= d["step"] / 2 for q, _ in pos.values()) and', "if not left and"),
("撤不掉也收工", "if not left and all(", "if all("),
("掛單前不掃殘留", "    if not _sweep(ctx, api):\n        return  ", "    if False:\n        return  "),
("多出的部位不接手", "            else:                                                 # 有成交沒記到帳 → 當成進場接手\n", "            elif False:\n"),
("查不到的單重複計入", 'round(q - d["own"][o["side"]]["qty"], 8)', "round(q, 8)"),
("平倉送帳上數量而非實際", 'min(d["own"][s]["qty"], pos[s][0]) or d["own"][s]["qty"]', 'd["own"][s]["qty"]'),
("連線中斷當成確定被拒", 'return "rate-gate cooldown" in str(err) or pt_guards.classify_order_error(err) == "TRANSIENT"', "return True"),
("結果未知代碼當成被拒", "return code not in UNSURE_CODES", "return True"),
("確定被拒當成不明", "return code not in UNSURE_CODES", "return False"),
("查無單立刻認定沒送成", "ABSENT_MS = 30 * 1000", "ABSENT_MS = 0"),
("查詢失敗當成查無", "            return None\n        raise\n", "            return None\n        return None\n"),
("部分成交的停損算全部", "                q_out += o[\"exec\"]", "                q_out += o[\"qty\"] if o[\"exec\"] else 0"),
("進場量用送出量", "q_in, cost = q_in + o[\"exec\"], cost + o[\"exec\"] * o[\"avg\"]", "q_in, cost = q_in + (o[\"qty\"] if o[\"exec\"] else 0), cost + (o[\"qty\"] if o[\"exec\"] else 0) * o[\"avg\"]"),
("存檔失敗仍送進場單", '            return o\n        _err(ctx, api, "save_state", e)', '            pass\n        _err(ctx, api, "save_state", e)'),
("存檔失敗擋住停損 / 平倉", '        if kind == "en":\n            o.update(final=True, st="SEND_FAIL", err', '        if True:\n            o.update(final=True, st="SEND_FAIL", err'),
("一張掛不上仍做另一張", '        if o_["final"]:  ', '        if False:  '),
("碰過還照掛", 'if lv["hi"] >= lv["U"] or lv["lo"] <= lv["L"]:', "if False:"),
("同一天可再進場", 'if not ses or b1.get("last_day") == ses["date"] or', "if not ses or"),
("暫停不撤單", 'else "paused" if getattr(ctx, "entries_paused", False)', 'else "paused" if False'),
("bot 斷路器仍掛單", '("entries_paused", "ks_tripped", "bot_ks_tripped")', '("entries_paused", "ks_tripped")'),
("斷路器不平倉", '"kill_switch" if flatten', '"kill_switch" if False'),
("旗標在模擬模式也生效", 'return mode == "real" and bool', "return bool"),
("定案不補日虧損差額", 'api.bot_day_add(ctx, pnl - float(rec["bot_day_est"]), day_key=rec.get("bot_day_key"))', "pass"),
("半日市當全日", "(780 if iso in US_HALF_DAYS else 960)", "960"),
("夏令不調整", "return -4 if _sunday", "return -5 if _sunday"),
("手續費沒算進損益", "got[0] - got[1] + got[2]", "got[0] + got[2]"),
("資金費正負號相反", "fund -= float", "fund += float"),
("BNB 手續費不換算", 'if asset == "USDT" or not c', "if True"),
("成交沒到齊就定案", "        return None\n    fund = 0.0", "        pass\n    fund = 0.0"),
("子單卡住一直等", "            if since >= FIRED_MS:\n", "            if False:\n"),
("單張查詢失敗就整輪中斷", "            failed = o[\"q_err\"] = str(e)[:160]", "            raise"),
("閒置時不清殘留掛單", "            _sweep(ctx, api)                                      #", "            pass  #"),
("部位空清單當成零", "    if not rows:\n        raise RuntimeError(\"部位讀數是空的\")", "    if False:\n        raise RuntimeError(\"部位讀數是空的\")"),
("遲到的進場重複計", "            cut = min(x[\"exec\"], new)", "            cut = 0.0"),
("遲到的出場重複計", "            d[\"ext\"][s] = max(0.0, round(d[\"ext\"][s] - new, 8))", "            pass"),
("新送的平倉也扣回", "if o[\"sent_ms\"] <= d[\"ext_ms\"].get(s, -1):", "if True:"),
("停損查不到等 5 分鐘", ' or o["kind"] == "sl" and not o.get("seen")', ""),
("看過的停損查詢失敗 60 秒就放棄", '(FIRED_MS if soon else LOST_MS)', "FIRED_MS"),
("查詢失敗的不明單永遠等", 'or failed and not o["acc"] and now - o["sent_ms"] >=', 'or False and now - o["sent_ms"] >='),
("查不到時把已知成交量蓋掉", "o.update(exec=round(o[\"exec\"] + more, 8), avg=px)", "o.update(exec=more, avg=px)"),
("主程式:有部位也只重試 12 次", "_n >= 12 and not _held", "_n >= 12"),
("主程式:重試只看旗標", "if not _b1_active(guards, mode, st) or _n", "if not soxl_b1.flag_on(guards, mode) or _n"),
("主程式:重試前不校時", "            if _n == 1:\n", "            if False:\n"),
("主程式:存檔被占用不重試", "            if k == 9:\n                raise", "            raise"),
("主程式:出錯就退出", "if not multi and not _b1_active(ctx.guards, ctx.mode, ctx.st):", "if not multi:"),
("子單卡住沒告警", '        if o["st"] in ("STUCK", "UNKNOWN"):', "        if False:"),
("買賣數量不等也定案", "any(abs(v) > 1e-6 for v in net.values()) or ", ""),
("自己的單沒出現也定案", ' or any(got.get(int(i), 0.0) < q - 1e-6 for i, q in rec["fills"])', ""),
("沒紀錄的部位不接手", "    for fn in (_finalize, _watch if on else None,", "    for fn in (_finalize, None,"),
("讀到一次就接手", "    if seen < CONFIRM_MS:\n", "    if False:\n"),
("接手不看保留清單", "    if b1.get(\"day\") or _blocked(ctx):", "    if b1.get(\"day\"):"),
("接手後不撤舊單", 'if d["takeover"] and _sweep(ctx, api, set(d["orders"])):', "if False:"),
("接手後連自己的停損也撤", '_sweep(ctx, api, set(d["orders"]))', "_sweep(ctx, api)"),
("行情讀不到永遠等", "            if seen < 10 * MIN:", "            if True:"),
("接手後重複計入已結帳成交", 'max(d["from_ms"], int(last["exit_ms"]) + 1)', 'd["from_ms"]'),
("提早收工的那筆不併回", "    if last and not last.get(\"final\"):  ", "    if False:  "),
("併回時不退日虧損估計", "            api.bot_day_add(ctx, -float(last", "            (lambda *a, **k: 0)(ctx, -float(last"),
("併回時 pending 計兩次", 'if not d.get("merged"):', "if True:"),
("接手當天還可再進場", "        b1.update(last_day=ses[\"date\"])\n", "        pass\n"),
("bot 斷路器不撤單", 'else "bot_kill_switch" if getattr(ctx, "bot_ks_tripped", False)', 'else "bot_kill_switch" if False'),
("其他策略有工作時仍加快", "else default_s if slow else ACTIVE_POLL_S", "else ACTIVE_POLL_S"),
("開機已有部位照掛", "    if any(q > 0 for q, _ in _positions(ctx.bx).values()):", "    if False:"),
("有 SOXL lane 仍掛", 'if any(sp.get("symbol") == SYM for sp in', "if any(False for sp in"),
("9:30 K 線一直沒有也不說", 'if now >= ses["open_ms"] + 10 * MIN else None', "if False else None"),
]
if os.environ.get("MUT_ONLY"):
    M = [m for m in M if any(k in m[0] for k in os.environ["MUT_ONLY"].split("|"))]
def one(k):
    name, a, b = M[k]
    fn = "live_trader.py" if name.startswith("主程式") else "soxl_b1.py"
    text = open(os.path.join(src, fn), encoding="utf-8").read()
    if text.count(a) != 1:
        return name, f"PATTERN x{text.count(a)}"
    d = os.path.join(out, f"m{k}"); shutil.copytree(src, d, ignore=shutil.ignore_patterns("__pycache__", "logs"))
    open(os.path.join(d, fn), "w", encoding="utf-8").write(text.replace(a, b))
    try:
        r = subprocess.run([sys.executable, "-X", "utf8", "test_soxl_b1.py"], cwd=d, capture_output=True, text=True, encoding="utf-8", timeout=560, env={**os.environ, "B1_FUZZ": "120"})
        bad = [l.strip()[3:50] for l in r.stdout.splitlines() if l.startswith("  XX")]
        res = "抓到:" + (bad[0] if bad else "例外 " + (r.stderr.strip().splitlines() or ["?"])[-1][:60]) if r.returncode else "★存活"
    except subprocess.TimeoutExpired:
        res = "抓到:逾時"
    shutil.rmtree(d, ignore_errors=True)
    return name, res
with cf.ThreadPoolExecutor(4) as ex:
    R = list(ex.map(one, range(len(M))))
for n, r in R: print(f"{r[:70]:<72} {n}")
print("存活", sum("★" in r or "PATTERN" in r for _, r in R), "/", len(R))
