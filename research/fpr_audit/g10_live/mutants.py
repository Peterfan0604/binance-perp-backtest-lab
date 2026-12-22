# -*- coding: utf-8 -*-
import os, shutil, subprocess, sys, time
try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass
src, out = os.path.abspath(sys.argv[1]), os.path.abspath(sys.argv[2])
AVG, LT, B1 = "soxl_avg.py", "live_trader.py", "soxl_b1.py"
M = [
    ("最後一天強制平倉(舊的 fast() 寫法)", AVG, "    return a / m, b / len(PANIC)\n", "    a[-1] = b[-1] = 0.0\n    return a / m, b / len(PANIC)\n", "訊號"),
    ("先進場再看出場", AVG, "        pos &= ~(Q[t] | (age >= mh))\n        new = E[t] & ~pos\n", "        new = E[t] & ~pos\n        pos &= ~(Q[t] | (age >= mh))\n", "訊號"),
    ("持滿的那天不可再進場", AVG, "        new = E[t] & ~pos\n        pos |= new\n", "        new = E[t] & ~pos & ~(age >= mh)\n        pos |= new\n", "訊號"),
    ("B 的權重 1.23 → 1", AVG, "TGT, CAP, RATIO, BAND, VIX_TH = .02, 1., 1.23, .25, (20, 25, 30)", "TGT, CAP, RATIO, BAND, VIX_TH = .02, 1., 1.0, .25, (20, 25, 30)", "訊號"),
    ("波動目標 2% → 3%", AVG, "TGT, CAP, RATIO, BAND, VIX_TH = .02, 1., 1.23, .25, (20, 25, 30)", "TGT, CAP, RATIO, BAND, VIX_TH = .03, 1., 1.23, .25, (20, 25, 30)", "訊號"),
    ("調整門檻 25% → 50%", AVG, "TGT, CAP, RATIO, BAND, VIX_TH = .02, 1., 1.23, .25, (20, 25, 30)", "TGT, CAP, RATIO, BAND, VIX_TH = .02, 1., 1.23, .5, (20, 25, 30)", "訊號|數量"),
    ("VIX 門檻少一檔", AVG, "TGT, CAP, RATIO, BAND, VIX_TH = .02, 1., 1.23, .25, (20, 25, 30)", "TGT, CAP, RATIO, BAND, VIX_TH = .02, 1., 1.23, .25, (20, 25)", "訊號"),
    ("停用條款方向相反", AVG, "    return (a * ~(np.asarray(ac, float) >= AC_MAX) + ratio * b) * scale(sd)", "    return (a * (np.asarray(ac, float) >= AC_MAX) + ratio * b) * scale(sd)", "訊號"),
    ("advice 沒套用停用條款", AVG, "    s = stopped(a, b, f.sd, c)\n", "    s = (a + RATIO * b) * scale(f.sd)\n", "訊號"),
    ("自相關用 1 年而不是 3 年", AVG, "AC_YEARS, AC_MAX, MIN_ORDER, LIMIT = 3, .10, 5., .10", "AC_YEARS, AC_MAX, MIN_ORDER, LIMIT = 1, .10, 5., .10", "訊號"),
    ("空方條件用多方的", AVG, "    lg = [(O[o][i] & T[t][i], X[x][i], EXITS[x][2]) for i in (0, 1) for o, t, x in FAMILY] \\", "    lg = [(O[o][0] & T[t][0], X[x][0], EXITS[x][2]) for i in (0, 1) for o, t, x in FAMILY] \\", "訊號"),
    ("RSI 門檻 5 → 15", AVG, 'OSC = {"rsi5": (lambda f: f.rsi2 < 5,', 'OSC = {"rsi5": (lambda f: f.rsi2 < 15,', "訊號"),
    ("SMA200 少算今天", AVG, '        f[f"sma{n}"] = (c.rolling(n - 1).sum().shift(1) + s) / n', '        f[f"sma{n}"] = c.rolling(n).mean().shift(1)', "訊號"),
    ("SOXL 波動沒有乘 3", AVG, '    f["sd"] = 3 * sd ', '    f["sd"] = sd ', "訊號"),
    ("推估沒有除以 3", AVG, "    return prev_x * (1 + (p / prev_l - 1) / 3)", "    return prev_x * (1 + (p / prev_l - 1))", "訊號|資料"),
    ("調整門檻用目標而不是兩者較大的", AVG, "abs(w - h) > band * max(abs(w), abs(h), 1e-12)", "abs(w - h) > band * max(abs(w), 1e-12)", "訊號|數量"),
    ("停損價方向寫反", AVG, "else px * (1 - limit / w)", "else px * (1 + limit / w)", "訊號|調整"),
    ("小部位才掛停損(判斷寫反)", AVG, "(w > 0 and limit / w >= 1)", "(w > 0 and limit / w <= 1)", "訊號|調整"),
    ("不檢查日線是不是最新", AVG, "        if not rows or rows[-1][0] != prev_day:", "        if not rows:", "資料"),
    ("VIX 休市日的列當成落後", AVG, '            rows = [r for r in rows if r[0] <= prev_day] ', "            pass ", "資料"),
    ("今天的高低價不檢查", AVG, "    if not (hi >= lo > 0 and last > 0):", "    if False:", "資料"),
    ("交叉檢查關掉", AVG, "    if not abs(last / est - 1.0) <= CROSS_MAX:", "    if False:", "資料"),
    ("交叉檢查放寬到 10%", AVG, "CROSS_MAX = 0.03 ", "CROSS_MAX = 0.10 ", "資料"),
    ("歷史長度不檢查", AVG, '    if len(done["SOXX"]) < MIN_ROWS:', "    if False:", "資料"),
    ("缺值 / 非正數不檢查", AVG, '        raise NotReady("bad_rows")', "        pass", "資料"),
    ("30% 跳動不檢查", AVG, '        raise NotReady("jump")', "        pass", "資料"),
    ("收盤前用 Yahoo 最新價當收盤", AVG, "    close = last if official else est\n", "    close = last\n", "資料"),
    ("收盤後仍用永續推估", AVG, "    close = last if official else est\n", "    close = est\n", "資料|時點"),
    ("今天的高低沒有把收盤夾進去", AVG, '    rows = done["SOXX"] + [(today, max(hi, close), min(lo, close), close)]', '    rows = done["SOXX"] + [(today, hi, lo, close)]', "資料"),
    ("今天的 VIX 不用(一律用昨天的)", AVG, 'vix = pd.Series([r[3] for r in q["^VIX"] if r[0] <= today], index=pd.to_datetime([r[0] for r in q["^VIX"] if r[0] <= today]), dtype=float)',
     'vix = pd.Series([r[3] for r in q["^VIX"] if r[0] < today], index=pd.to_datetime([r[0] for r in q["^VIX"] if r[0] < today]), dtype=float)', "資料"),
    ("Yahoo 缺值的列不丟", AVG, "            continue                                              # null = 那一天沒有資料", "            o = h = l = c = 0.0", "資料"),
    ("Yahoo 日期用 UTC 不是紐約", AVG, "        day = ny_date(int(ts) * 1000).isoformat()", "        day = datetime.fromtimestamp(int(ts), tz=timezone.utc).date().isoformat()", "資料"),
    ("永續現價太舊照做", AVG, '    if not -PRICE_MAX_AGE_MS <= age <= PRICE_MAX_AGE_MS:\n        raise NotReady("stale_price"', '    if False:\n        raise NotReady("stale_price"', "就緒"),
    ("目標超出合理範圍照做", AVG, 'abs(v["target"]) <= TARGET_MAX', 'abs(v["target"]) <= 99', "就緒"),
    ("風險倍數超出範圍照做", AVG, '"risk_ok": bool(0 < risk <= 2)', '"risk_ok": True', "開關"),
    ("風險倍數沒乘進部位", AVG, '    w = cfg["risk"] * v["target"]', '    w = v["target"]', "停損"),
    ("風險倍數沒乘進虧損上限", AVG, '"limit": LIMIT * cfg["risk"], "floor": floor', '"limit": LIMIT, "floor": floor', "停損"),
    ("權益讀不到照做(當成 0 以外的舊值)", AVG, "    if not eq or not eq > 0:\n        raise NotReady(\"equity\")", "    if False:\n        raise NotReady(\"equity\")", "就緒"),
    ("決策前部位只讀一次、不和帳上核對", AVG, "    if any(abs(p1[s][0] - p2[s][0]) > tol or abs(p2[s][0] - cur[s]) > tol for s in SIDES):", "    if False:", "對帳|隨機"),
    ("沒預期的錯誤直接往外丟(不推播)", AVG, '            raise NotReady("error", f"{type(e).__name__}: {str(e)[:100]}")', "            raise", "就緒"),
    ("T 提早到收盤前 5 分鐘", AVG, "T_BEFORE_MS = 60 * 1000 ", "T_BEFORE_MS = 300 * 1000 ", "時點"),
    ("T 之前就決策", AVG, "        if now < t:\n            return False\n", "        if False:\n            return False\n", "時點"),
    ("一天可以決策很多次", AVG, '    if not ses or av["last_ok"] == ses["date"]:\n        return False\n    t = ', "    if not ses:\n        return False\n    t = ", "時點"),
    ("視窗結束後還決策", AVG, '    if now < t - PREP_BEFORE_MS or now > ses["close_ms"] + WINDOW_AFTER_MS:\n        return False\n    try:', "    if now < t - PREP_BEFORE_MS:\n        return False\n    try:", "時點"),
    ("收盤後抓不到官方收盤就拿收盤前的充數", AVG, "    if got is None or (now >= official_ms and got < official_ms):", "    if got is None:", "就緒"),
    ("Yahoo 抓不到時每輪都重抓(不節流)", AVG, '    if want and now - c.get("try_ms", 0) >= (YF_RETRY_MS if c.get("fails", 0) < 5 else YF_RETRY_SLOW_MS):', "    if want:", "就緒"),
    ("不為 T 準時醒來", AVG, "            for ev in (t - PREP_BEFORE_MS, t - REFRESH_BEFORE_MS, t):", "            for ev in ():", "時點"),
    ("視窗內失敗不加快重試", AVG, "                wait = min(wait, RETRY_S)", "                pass", "時點"),
    ("錯過兩天不平倉", AVG, "    return len(days) >= MISS_FLATTEN and not open_now", "    return False", "時點"),
    ("錯過一天就平倉", AVG, "MISS_FLATTEN = 2 ", "MISS_FLATTEN = 1 ", "時點"),
    ("今天的視窗還開著就先平倉", AVG, "    return len(days) >= MISS_FLATTEN and not open_now", "    return len(days) >= MISS_FLATTEN", "時點"),
    ("錯過不推播", AVG, '    if days and av.get("miss_told") != days[-1]:', "    if False:", "時點"),
    ("休市日也算錯過", AVG, '        if ses and ses["close_ms"] + WINDOW_AFTER_MS <= now_ms:\n            out.append(ses["date"])', "        if True:\n            out.append(d.isoformat())", "時點"),
    ("啟用當天以前的日子也算錯過", AVG, "        if d.isoformat() <= anchor:\n            break", "        if False:\n            break", "時點"),
    ("加碼買目標全額而不是差額", AVG, "        add, least = need - have, max(", "        add, least = need, max(", "數量|調整"),
    ("不到 2.5 也湊 5", AVG, "        elif add >= floor / 2:", "        elif add >= 0:", "數量|調整"),
    ("不到 5 一律不加(沒有湊)", AVG, "        elif add >= floor / 2:", "        elif False:", "數量|調整"),
    ("湊 5 沒有留 2% 餘裕", AVG, "max(_ceil_step(floor * 1.02 / px, step), min_qty or 0.0)", "max(_floor_step(floor / px, step), min_qty or 0.0)", "數量"),
    ("減倉也受最低金額限制", AVG, "        want[tgt] = min(cur[tgt], _floor_step(need / px, step))", "        want[tgt] = cur[tgt] if have - need < floor else min(cur[tgt], _floor_step(need / px, step))", "數量|調整"),
    ("反向時原來那一側不平", AVG, "    want = {s: (cur[s] if s == tgt else 0.0) for s in SIDES}", "    want = {s: cur[s] for s in SIDES}", "數量|調整"),
    ("反向那一側沒平完也開新方向", AVG, '            why = ("opposite_open" if any(book[s]["qty"] > tol for s in SIDES if s != tgt)\n                   else "unknown"', '            why = ("unknown"', "調整"),
    ("先開新方向再平舊的", AVG, "            if extra <= tol or p[\"no_cut\"].get(s):\n                continue", "            if extra <= tol or p[\"no_cut\"].get(s) or any(p[\"want\"][k] - book[k][\"qty\"] > tol for k in SIDES):\n                continue", "調整"),
    ("-4164 之後還重試", AVG, '                   else ("min_notional" if B1._err_code(last["err"]) == -4164 else "rejected") if last and last["st"] == "SEND_FAIL"', '                   else None if last and last["st"] == "SEND_FAIL"', "調整"),
    ("被封鎖照樣開倉", AVG, '                   else "below_min" if sent and more * p["P"] < p["floor"] else _blocked(ctx))', '                   else "below_min" if sent and more * p["P"] < p["floor"] else None)', "調整|開關"),
    ("pre_trade_check 不看", AVG, '                why = None if allow else "風控:" + str(r)', "                why = None", "調整"),
    ("部分成交不補送", AVG, '                   else "max_tries" if len(sent) > RESEND_MAX else "window_over" if not in_window', '                   else "max_tries" if len(sent) > 0 else "window_over" if not in_window', "調整"),
    ("平倉只成交一部分不補送", AVG, '                   else "max_tries" if len(sent) > RESEND_MAX else None if in_window else "window_over")', '                   else "max_tries" if len(sent) > 0 else None if in_window else "window_over")', "調整"),
    ("補送沒有上限", AVG, "RESEND_MAX = 5 ", "RESEND_MAX = 999 ", "調整"),
    ("開倉結果不明就重送", AVG, '                   else "unknown" if last and last["st"] in ("UNKNOWN", "STUCK")\n                   else "rejected" if last', '                   else "rejected" if last', "調整"),
    ("平倉結果不明就重送", AVG, '            why = ("unknown" if last and last["st"] in ("UNKNOWN", "STUCK")\n                   else (', "            why = ((", "調整"),
    ("交易所暫時說沒有這張單就當沒送成", AVG, "CONFIRM_MS, ABSENT_MS, FIRED_MS, LOST_MS = B1.CONFIRM_MS, B1.ABSENT_MS, B1.FIRED_MS, B1.LOST_MS", "CONFIRM_MS, ABSENT_MS, FIRED_MS, LOST_MS = B1.CONFIRM_MS, 0, B1.FIRED_MS, B1.LOST_MS", "調整"),
    ("上一張市價單還沒查清楚就送下一張", AVG, '    if any(not o["final"] and o["kind"] != "sl" for o in av["orders"].values()):\n        av["urgent"] = True\n        return False\n    mine', "    mine", "調整|隨機"),
    ("連線中斷當成確定被拒", AVG, "            elif B1._rejected(e):\n                o.update(final=True, st=\"SEND_FAIL\")", "            else:\n                o.update(final=True, st=\"SEND_FAIL\")", "調整"),
    ("存檔失敗仍送開倉單", AVG, '            return o\n        _err(ctx, api, "save_state", e)', '            pass\n        _err(ctx, api, "save_state", e)', "調整"),
    ("存檔失敗擋住平倉 / 停損", AVG, '        if kind == "op":\n            o.update(final=True, st="SEND_FAIL", err=f"存檔失敗', '        if True:\n            o.update(final=True, st="SEND_FAIL", err=f"存檔失敗', "調整"),
    ("開倉用平倉的函式送", AVG, "                bx.place_market(SYM, ENTER[s], q, s, client_id=cid)", "                bx.close_market(SYM, ENTER[s], q, s, client_id=cid)", "調整"),
    ("成交量用送出量而不是實際成交量", AVG, '            _book_fill(av, o, float(child.get("executedQty") or 0), float(child.get("avgPrice") or 0))', '            _book_fill(av, o, o["qty"] if float(child.get("executedQty") or 0) else 0.0, float(child.get("avgPrice") or 0))', "調整"),
    ("槓桿 / 全倉沒有先設定", AVG, '                ok, r = LS._prepare_symbol(ctx, api, SYM, cfg["leverage"])', '                ok, r = True, "ok"', "開關"),
    ("停損價用目標部位算", AVG, 'av["stop"][s] = _stop_spec(ctx, api, av, s, book[s]["qty"], ref, p["E"], p["limit"], p["date"], now) if', 'av["stop"][s] = _stop_spec(ctx, api, av, s, abs(p["w"]) * p["E"] / ref, ref, p["E"], p["limit"], p["date"], now) if', "調整"),
    ("停損的參考價用舊的均價而不是這次的成交價 / 現價", AVG, '            ref = sum(o["exec"] * o["avg"] for o in got) / sum(o["exec"] for o in got) if got else p["P"]', '            ref = book[s]["cost"] or p["P"]', "調整"),
    ("先撤舊停損再掛新的", AVG, '        o = _send(ctx, api, av, "sl", s, qty, spec["px_s"], gen=spec["gen"])', '        _cancel(ctx, api, av, pos, stops)\n        o = _send(ctx, api, av, "sl", s, qty, spec["px_s"], gen=spec["gen"])', "調整|停損"),
    ("新停損還沒查到就撤舊的", AVG, '    if not good[0].get("seen"):\n        av["urgent"] = True\n        return False', "    if False:\n        return False", "停損"),
    ("不動的日子不重掛停損", AVG, "        for s in SIDES:                                           # 調整完成(或放棄剩下的)→ 照「實際」部位訂新的停損", '        for s in (SIDES if p["go"] else ()):', "調整"),
    ("停損結果不明就再掛一張", AVG, '    if any(o.get("fired") or not o["acc"] for o in stops):\n        av["urgent"] = True\n        return False\n    if qty <= tol', "    if qty <= tol", "停損|隨機"),
    ("平時不檢查停損還在不在", AVG, "    ok = _ensure_stops(ctx, api, av, pos, tol, now)\n    if av[\"closing\"] or av.pop(\"again\", False):\n        return True                                               # 剛掛上", "    ok = True\n    if av[\"closing\"] or av.pop(\"again\", False):\n        return True                                               # 剛掛上", "停損"),
    ("-2021 不立刻平倉", AVG, '            _start_close(av, "stop_crossed", now, True)', "            pass", "停損"),
    ("停損掛不上 3 次不平倉", AVG, '            _start_close(av, "no_stop", now, True)\n            return False', "            return False", "停損"),
    ("停損成交不停機", AVG, '        _start_close(av, "stop", now, True)  ', '        _start_close(av, "stop", now, False)  ', "停損"),
    ("停損只成交一部分不補平", AVG, '        _start_close(av, "stop", now, True)  ', "        pass  ", "停損"),
    ("軟體備援關掉", AVG, '        if sp.get("none") or now - av["breach"].setdefault(s, now) >= SOFT_STOP_MS:', "        if False:", "停損"),
    ("軟體備援不等 60 秒", AVG, "SOFT_STOP_MS = 60 * 1000 ", "SOFT_STOP_MS = 0 ", "停損"),
    ("軟體備援方向寫反", AVG, '        if not (px <= sp["px"] if s == "LONG" else px >= sp["px"]):', '        if not (px >= sp["px"] if s == "LONG" else px <= sp["px"]):', "停損"),
    ("軟體備援用太舊的價格", AVG, "    if not -PRICE_MAX_AGE_MS <= age <= PRICE_MAX_AGE_MS:\n        return  ", "    if False:\n        return  ", "停損"),
    ("恢復代號不核對", AVG, '    if h and on and cfg["resume"] == h["code"]:', '    if h and on and cfg["resume"]:', "停損"),
    ("停機期間照樣決策", AVG, '    if av["halt"] or av["closing"] or av["plan"] or not flag_on(ctx.guards, ctx.mode):', '    if av["closing"] or av["plan"] or not flag_on(ctx.guards, ctx.mode):', "停損"),
    ("停機代號重複使用", AVG, '        while code is None or code in av["resumed"] or code == cfg["resume"]:', "        while code is None:", "停損"),
    ("停機不提醒", AVG, '    if h and on and h.get("told") != today: ', "    if False: ", "停損"),
    ("一般空單停損掛不上也當成超出價格上限", AVG, '(code in PRICE_CAP_CODES or spec["px"] >= FAR_STOP * spec["ref"])', "True", "停損"),
    ("超出價格上限的空單停損當成失敗", AVG, '        elif o["final"] and s == "SHORT" and (code in PRICE_CAP_CODES', '        elif False and s == "SHORT" and (code in PRICE_CAP_CODES', "停損"),
    ("沒掛出去的空單停損沒人盯", AVG, '    live = [s for s in SIDES if av["book"][s]["qty"] > tol and (av["stop"][s] or {}).get("px")]', '    live = [s for s in SIDES if av["book"][s]["qty"] > tol and (av["stop"][s] or {}).get("px") and not av["stop"][s].get("none")]', "停損"),
    ("停損失敗每輪馬上重試(不隔開)", AVG, '        elif o["acc"]:\n            av["again"] = True ', '        if True:\n            av["again"] = True ', "停損"),
    ("讀到一次不同就相信部位讀數", AVG, "CONFIRM_MS, ABSENT_MS, FIRED_MS, LOST_MS = B1.CONFIRM_MS, B1.ABSENT_MS, B1.FIRED_MS, B1.LOST_MS", "CONFIRM_MS, ABSENT_MS, FIRED_MS, LOST_MS = 0, B1.ABSENT_MS, B1.FIRED_MS, B1.LOST_MS", "對帳"),
    ("部位變少不停機", AVG, '            _start_close(av, "external", now, True)', "            pass", "對帳"),
    ("部位變少只記帳、不平剩下的", AVG, '            _start_close(av, "external", now, True)', '            av["halt"] = {"code": "x", "reason": "external", "ms": now, "told": ""}', "對帳"),
    ("部位變多不接手", AVG, '        else:\n            b.update(qty=round(pos[s][0], 8), cost=pos[s][1] if pos[s][1] > 0 else b["cost"])', "        else:\n            pass", "對帳"),
    ("接手沒有紀錄的部位不補停損", AVG, '        if gap < 0 and not (av["stop"][s] or av["closing"] or av["halt"]):', "        if False:", "對帳"),
    ("讀取失敗不重新計時", AVG, '                av["short_ms"], av["urgent"] = {}, True ', '                av["urgent"] = True ', "對帳"),
    ("補記之後晚到的成交再扣一次", AVG, '    if o["sent_ms"] < av["ext_ms"].get(s, -1) and av["ext"][s] > 0:', "    if False:", "對帳"),
    ("補記之後才送的平倉單也拿去抵", AVG, '    if o["sent_ms"] < av["ext_ms"].get(s, -1) and av["ext"][s] > 0:', '    if av["ext"][s] > 0:', "對帳"),
    ("查不到的單不用部位讀數補認", AVG, "            o.update(final=True, st=\"UNKNOWN\")\n            _infer(av, o, pos)", "            o.update(final=True, st=\"UNKNOWN\")", "調整"),
    ("查不到的單重複認列", AVG, "    got = min(round(q - have, 8), left) if o[\"kind\"] == \"op\" else", "    got = min(round(q, 8), left) if o[\"kind\"] == \"op\" else", "調整|隨機"),
    ("卡住的子單一直等", AVG, "            if since >= FIRED_MS:\n                o.update(final=True, st=\"STUCK\")", "            if False:\n                o.update(final=True, st=\"STUCK\")", "調整"),
    ("單張查詢失敗就整輪中斷", AVG, '            failed = o["q_err"] = str(e)[:160]', "            raise", "調整|隨機"),
    ("外來的條件單不清", AVG, "        _sweep(ctx, api, own_client_ids(ctx.st))  ", "        pass  ", "對帳"),
    ("清外來單時連自己的停損也撤", AVG, "        _sweep(ctx, api, own_client_ids(ctx.st))  ", "        _sweep(ctx, api)  ", "對帳|調整"),
    ("部位還沒對上就清條件單(狀態檔遺失時撤掉舊停損)", AVG, '    if ok and all(abs(book[s]["qty"] - pos[s][0]) <= tol for s in SIDES):', "    if ok:", "對帳"),
    ("收工前不掃殘留掛單", AVG, '    if left or any(pos[s][0] > tol for s in SIDES) or not _sweep(ctx, api):', "    if left or any(pos[s][0] > tol for s in SIDES):", "隨機|對帳"),
    ("收工前不看交易所的部位", AVG, '    if left or any(pos[s][0] > tol for s in SIDES) or not _sweep(ctx, api):', "    if left or not _sweep(ctx, api):", "隨機|對帳"),
    ("平倉送帳上數量而不是實際數量", AVG, '    o = _send(ctx, api, av, "cl", s, min(qty, pos[s][0]) or qty, flat=True)', '    o = _send(ctx, api, av, "cl", s, qty, flat=True)', "隨機|對帳"),
    ("平倉還沒成交就撤停損", AVG, "    live = [s for s in SIDES if book[s][\"qty\"] > tol]\n    if live:\n        return any([_close(ctx, api, av, pos, s, now) for s in live])", "    _cancel(ctx, api, av, pos, [o for o in av[\"orders\"].values() if o[\"kind\"] == \"sl\" and not o[\"final\"]])\n    live = [s for s in SIDES if book[s][\"qty\"] > tol]\n    if live:\n        return any([_close(ctx, api, av, pos, s, now) for s in live])", "隨機|開關"),
    ("部位空清單當成零", B1, '    if not rows:\n        raise RuntimeError("部位讀數是空的")', '    if False:\n        raise RuntimeError("部位讀數是空的")', "對帳"),
    ("旗標在模擬模式也生效", AVG, '    return mode == "real" and bool((guards or {}).get("soxl_avg"))', '    return bool((guards or {}).get("soxl_avg"))', "開關"),
    ("B1 還沒收工也照樣動作", AVG, "    if B1.needs_tick(st):  ", "    if False:  ", "開關"),
    ("dry 照樣下單", AVG, '    for fn in ((_decide,) if cfg["dry"] else (_finalize, _decide, _manage)):', "    for fn in (_finalize, _decide, _manage):", "開關"),
    ("dry 的決策交給下單流程", AVG, '    if cfg["dry"]:\n        av.update(last_ok=ses["date"], last=_plan_view(plan, None))', '    if False:\n        av.update(last_ok=ses["date"], last=_plan_view(plan, None))', "開關"),
    ("關旗標不平倉", AVG, '        why = ("flag_off" if not on else "residual" if av["halt"]', '        why = (None if not on else "residual" if av["halt"]', "開關"),
    ("帳戶斷路器不清倉", AVG, '               else "kill_switch" if getattr(ctx, "ks_tripped", False) and (ctx.guards or {}).get("kill_switch_flatten")', '               else "kill_switch" if False', "開關"),
    ("soxl_b1 同時為 true 照樣開倉", AVG, '    if (ctx.guards or {}).get("soxl_b1"):\n        return "b1_conflict"', '    if False:\n        return "b1_conflict"', "開關|調整"),
    ("暫停進場照樣開倉", AVG, '(("ks_tripped", "kill_switch"), ("entries_paused", "paused"), ("bot_ks_tripped", "bot_kill_switch"))', '(("ks_tripped", "kill_switch"), ("bot_ks_tripped", "bot_kill_switch"))', "調整"),
    ("機器人當日虧損斷路器照樣開倉", AVG, '(("ks_tripped", "kill_switch"), ("entries_paused", "paused"), ("bot_ks_tripped", "bot_kill_switch"))', '(("ks_tripped", "kill_switch"), ("entries_paused", "paused"))', "調整"),
    ("soxl_avg 開著時 B1 的旗標照樣生效", B1, ' and not (guards or {}).get("soxl_avg")', "", "開關"),
    ("主程式:本模組收尾時 B1 照樣動作(判斷函式)", LT, "    return ctx.mode == \"real\" and soxl_avg.holding(ctx.st) and not soxl_b1.needs_tick(ctx.st)", "    return False", "開關"),
    ("主程式:_tick 沒有讓 B1 等", LT, "    if _b1_active(ctx.guards, ctx.mode, ctx.st) and not _b1_yields(ctx):", "    if _b1_active(ctx.guards, ctx.mode, ctx.st):", "接線"),
    ("主程式:_tick 沒有呼叫本模組", LT, "            soxl_avg.tick(ctx, _avg_api())", "            pass", "接線"),
    ("主程式:旗標關掉就不再管(還有部位也不管)", LT, "    return soxl_avg.flag_on(guards, mode) or (mode == \"real\" and soxl_avg.needs_tick(st))", "    return soxl_avg.flag_on(guards, mode)", "開關"),
    ("主程式:每輪出錯就退出", LT, "                if not multi and not _b1_active(ctx.guards, ctx.mode, ctx.st) and not _avg_active(ctx.guards, ctx.mode, ctx.st):", "                if not multi and not _b1_active(ctx.guards, ctx.mode, ctx.st):", "接線"),
    ("主程式:開機讀不到帳戶就退出", LT, "            if not (_b1_active(guards, mode, st) or _avg_active(guards, mode, st)) or _n >= 12 and not _held:", "            if not _b1_active(guards, mode, st) or _n >= 12 and not _held:", "接線"),
    ("主程式:有部位也只重試 12 次", LT, ' or (mode == "real" and soxl_avg.holding(st))   # 還有掛單', "   # 還有掛單", "接線"),
    ("主程式:開機對帳不認自己的部位", LT, "            if _avg_view:\n                _ls_view = {**_ls_view, **_avg_view}", "            if False:\n                _ls_view = {**_ls_view, **_avg_view}", "對帳"),
    ("主程式:開機對帳把自己的停損當孤兒", LT, "                algo_map[soxl_avg.SYM] = [a for a in algo_map[soxl_avg.SYM] if a.get(\"clientAlgoId\") not in _mine]", "                pass", "對帳"),
    ("主程式:風控視野沒有本模組的部位", LT, "                **soxl_avg.position_view(st)}", "                }", "對帳"),
    ("主程式:不為 T 醒來", LT, "                s = min(s, soxl_avg.next_wake_s(ctx.st, ctx.guards, ctx.mode, _srv_now_ms(ctx.bx), interval_s, slow))", "                pass", "接線"),
    ("主程式:設定衝突不推播", LT, '    if mode == "real" and guards.get("soxl_avg") and guards.get("soxl_b1"):', "    if False:", "接線"),
    ("主程式:heartbeat 沒有本模組摘要", LT, '              **({"soxl_avg": ctx.avg_diag} if getattr(ctx, "avg_diag", None) is not None else {}),', "", "接線"),
    ("手續費沒算進損益", AVG, "pnl_usdt=got[0] - got[1] + got[2]", "pnl_usdt=got[0] + got[2]", "對帳"),
    ("資金費正負號相反", AVG, '            fund -= (tl["LONG"][0] - tl["SHORT"][0])', '            fund += (tl["LONG"][0] - tl["SHORT"][0])', "對帳"),
    ("BNB 手續費不換算", AVG, '        fee += c if asset == "USDT" or not c else', "        fee += c if True else", "對帳"),
    ("成交沒到齊就定案", AVG, "    if any(got.get(i, 0.0) < q - 1e-6 for i, q in mine.items()):\n        return None", "    if False:\n        return None", "對帳"),
    ("對帳用最後一次的成交價當成本(不是平均成本)", AVG, "            tl[s] = [tl[s][0] + q, (tl[s][0] * tl[s][1] + q * px) / (tl[s][0] + q)]", "            tl[s] = [tl[s][0] + q, px]", "對帳"),
    ("帳上成本用最後一次的成交價", AVG, '        b["cost"] = (b["qty"] * b["cost"] + new * px) / (b["qty"] + new)', '        b["cost"] = px', "對帳"),
    ("已實現損益沒記到計分板", AVG, '    api.stats_event(ctx, "unknown" if rec["src"] == "estimate" else "final_from_pending", pnl, float(rec.get("fund_usdt") or 0))', "    pass", "對帳"),
    ("定案不補日虧損差額", AVG, '        api.bot_day_add(ctx, pnl - float(rec["bot_day_est"]), day_key=rec.get("bot_day_key"))', "        pass", "對帳"),
    ("同一筆成交對帳兩次", AVG, "        if tid in seen or not (oid in mine or oid not in later and int(r[\"time\"]) <= rec[\"exit_ms\"]):", "        if not (oid in mine or oid not in later and int(r[\"time\"]) <= rec[\"exit_ms\"]):", "對帳|隨機"),
    ("記帳出錯卡住決策", AVG, '    try:\n        _settle(ctx, api, av, cfg, "adjust", now)                 # 記帳失敗不影響部位管理\n    except Exception as e:\n        _err(ctx, api, "settle", f"{type(e).__name__}: {e}")\n    av.update(plan=None', '    _settle(ctx, api, av, cfg, "adjust", now)\n    av.update(plan=None', "對帳"),
    ("24 小時對不到也不放棄", AVG, "        elif age >= FINALIZE_GIVEUP_MS:", "        elif False:", "對帳"),
    ("自己那張結果不明的減倉單造成的減少也當成交易所端平倉", AVG, "        if mine:                                                  # 自己那張", "        if False:                                                 # 自己那張", "調整"),
    ("對不上數量的減少也算在自己那張結果不明的單上", AVG, '                     and round(o["qty"] - o["exec"], 8) >= gap - tol and now - o["sent_ms"] <= OWN_GAP_MS), None)', '                     and now - o["sent_ms"] <= OWN_GAP_MS), None)', "隨機|對帳"),
]
if os.environ.get("MUT_ONLY"):
    M = [m for m in M if any(k in m[0] for k in os.environ["MUT_ONLY"].split("|"))]
lo = int(sys.argv[3]) if len(sys.argv) > 3 else 0
hi = min(len(M), lo + int(sys.argv[4])) if len(sys.argv) > 4 else len(M)
env0 = {**os.environ, "AVG_FUZZ": os.environ.get("MUT_FUZZ", "25"), "OMP_NUM_THREADS": "1", "PYTHONDONTWRITEBYTECODE": "1",
        "QR_RESEARCH_DIR": os.environ.get("QR_RESEARCH_DIR") or os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))}
LOW = getattr(subprocess, "IDLE_PRIORITY_CLASS", 0)


def run(d, only):
    env = {**env0, **({"AVG_ONLY": only} if only else {})}
    env.pop("AVG_ONLY", None) if not only else None
    try:
        r = subprocess.run([sys.executable, "-X", "utf8", "test_soxl_avg.py"], cwd=d, capture_output=True, text=True, encoding="utf-8", errors="replace",
                           timeout=420, env=env, creationflags=LOW)
    except subprocess.TimeoutExpired:
        return "逾時"
    if r.returncode == 0:
        return None
    bad = [l.strip()[3:60] for l in r.stdout.splitlines() if l.startswith("  XX")]
    return bad[0] if bad else "例外 " + (r.stderr.strip().splitlines() or ["?"])[-1][:70]


os.makedirs(out, exist_ok=True)
alive, t0 = 0, time.time()
for k in range(lo, hi):
    name, fn, a, b, hint = M[k]
    text = open(os.path.join(src, fn), "rb").read().decode("utf-8")
    if text.count(a) != 1:
        res = f"★ PATTERN x{text.count(a)}"
    else:
        d = os.path.join(out, f"m{k}")
        shutil.rmtree(d, ignore_errors=True)
        shutil.copytree(src, d, ignore=shutil.ignore_patterns("__pycache__", "logs", "*.log"))
        open(os.path.join(d, fn), "wb").write(text.replace(a, b).encode("utf-8"))
        got = None if os.environ.get("MUT_FULL") else run(d, hint)
        got = got or run(d, None)
        res = "抓到:" + got if got else "★存活"
        shutil.rmtree(d, ignore_errors=True)
    alive += "★" in res
    print(f"{k:3d} {res[:66]:<68} {name}", flush=True)
print(f"第 {lo} ~ {hi - 1} 個(共 {len(M)} 個):存活 {alive} / {hi - lo};{time.time() - t0:.0f} 秒")
