# -*- coding: utf-8 -*-
import os, shutil, subprocess, sys, time
try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass
src, out = os.path.abspath(sys.argv[1]), os.path.abspath(sys.argv[2])
AVG = "soxl_avg.py"
M = [
    ("Y01 全部平倉:非暫時性的拒絕一律等 10 分鐘(第二輪的寫法,H1)", AVG, 'gap = FLAT_GAP_MS if not rej else REJECT_GAP_MS if rej["code"] == -4164 else RETRY_GAP_MS',
     'gap = FLAT_GAP_MS if not rej else RETRY_GAP_MS if rej["transient"] else REJECT_GAP_MS', "修正|停損|開關"),
    ("Y02 斷路器跳了也照樣等完 -4164 的 10 分鐘", AVG, '            c["ks"] = True\n            c.pop("rej", None)', '            c["ks"] = True', "修正|開關"),
    ("Y03 「變少」也可以光靠讀數(M1 改回去)", AVG, "        if how is None and gap < 0 and not grace and late:", "        if how is None and not grace and late:", "修正|對帳"),
    ("Y04 對過成交紀錄、確定沒有的減倉單仍然拿來解釋讀數變少", AVG, 'o["st"] == "ABSENT" and o["kind"] == "cl" and not o.get("checked"))', 'o["st"] == "ABSENT" and o["kind"] == "cl")', "修正|對帳"),
    ("Y05 用部位認定過的單不標記(之後還會拿去對成交紀錄 / 補送)", AVG, '            mine["checked"] = True                                # 已經用部位認定過', '            pass                                # 已經用部位認定過', "修正|對帳|調整"),
    ("Y06 減倉腿超過 5 次後不放慢(一直 20 秒一張)", AVG, '            slow = kind == "cl" and len(sent) > RESEND_MAX', "            slow = False", "修正|調整"),
    ("Y07 減倉腿慢速補送期間不換今天的停損", AVG, '(not av["stop"][s] or calm and av["stop"][s].get("day") != p["date"])', '(not av["stop"][s])', "修正|調整|停損"),
    ("Y08 減倉腿補送超過 5 次就放棄(M2 改回去)", AVG, 'else "rejected" if code in FINAL_CUT_CODES else None if in_window else "window_over")',
     'else "rejected" if code in FINAL_CUT_CODES else "max_tries" if len(sent) > RESEND_MAX else None if in_window else "window_over")', "修正|調整"),
    ("Y09 舊停損數量不夠也算「仍受保護」", AVG, 'cover = sum(o["qty"] for o in stops if o.get("seen")) >= qty - tol', 'cover = any(o.get("seen") for o in stops)', "修正|停損"),
    ("Y10 停損被拒後 3 秒就再掛(M3 改回去)", AVG, '< (STOP_SLOW_MS if over else RETRY_GAP_MS) or _gated(ctx):', '< (STOP_SLOW_MS if over else FLAT_GAP_MS) or _gated(ctx):', "修正|停損"),
    ("Y11 斷路器確認:讀得到權益就當成確認(不重算日虧損)", AVG, "    if pt_guards.kill_switch_state(base, eq, g)[0]:\n        k[\"ok\"] = True", "    if True:\n        k[\"ok\"] = True", "修正|開關"),
    ("Y12 斷路器解除後不清掉確認紀錄(下次跳就不再確認)", AVG, '    if not ks and av.get("ks"):', '    if False and av.get("ks"):', "修正|開關"),
    ("Y13 開倉單「交易所說沒有」之後照樣補送(M5 改回去)", AVG, ' or any(o["st"] == "FOUND" or o["st"] == "ABSENT" and o.get("checked") for o in sent)', "", "修正|調整"),
    ("Y14 FILLED 而成交量不足也接受(L-a 改回去)", AVG, ' or (st == "FILLED" and q < o["qty"] - tol):', ":", "修正"),
    ("Y15 銷帳不看部位讀數(-2022 就銷)", AVG, "        if code == -2022 and pos is not None and pos[s][0] <= tol and qty > tol:", "        if code == -2022 and qty > tol:", "修正|對帳|開關"),
    ("Y16 銷帳之後不停機", AVG, '            _start_close(av, "external", now, True)               # 部位在交易所端少掉 = 停機', '            pass               # 部位在交易所端少掉 = 停機', "修正|對帳|開關"),
    ("Y17 推播一律寫「停損單還掛著」", AVG, '    return "停損單還掛著" if have else "注意:這個部位現在沒有停損單"', '    return "停損單還掛著"', "修正|停損|開關"),
    ("Y18 -2014 / -2015 仍然當成確定性的拒絕(減倉腿)", AVG, "FINAL_CUT_CODES = (-4164, -2022, -4061, -1100,", "FINAL_CUT_CODES = (-4164, -2022, -4061, -2014, -2015, -1100,", "修正|調整"),
]
lo = int(sys.argv[3]) if len(sys.argv) > 3 and sys.argv[3].isdigit() else 0
hi = min(len(M), lo + int(sys.argv[4])) if len(sys.argv) > 4 else len(M)
env0 = {**os.environ, "AVG_FUZZ": "25", "OMP_NUM_THREADS": "1", "PYTHONDONTWRITEBYTECODE": "1"}
LOW = getattr(subprocess, "IDLE_PRIORITY_CLASS", 0)


def run(d, only):
    env = dict(env0)
    env.pop("AVG_ONLY", None)
    if only:
        env["AVG_ONLY"] = only
    try:
        r = subprocess.run([sys.executable, "-X", "utf8", "test_soxl_avg.py"], cwd=d, capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=400, env=env, creationflags=LOW)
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
        d = os.path.join(out, f"x{k}")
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
