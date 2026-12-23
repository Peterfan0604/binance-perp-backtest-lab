# -*- coding: utf-8 -*-
import os, shutil, subprocess, sys, time
try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass
src, out = os.path.abspath(sys.argv[1]), os.path.abspath(sys.argv[2])
AVG = "soxl_avg.py"
M = [
    ("X01 寬限期看錯方向(讀數比帳上少時去看「最近有沒有減倉」)", AVG, 'grace = now - int(av["filled_ms"].get(s + ("開" if gap > 0 else "減")) or 0) < FILL_GRACE_MS',
     'grace = now - int(av["filled_ms"].get(s + ("減" if gap > 0 else "開")) or 0) < FILL_GRACE_MS', "修正|對帳"),
    ("X02 寬限期 15 分鐘 → 1 分鐘", AVG, "FILL_GRACE_MS = 15 * MIN ", "FILL_GRACE_MS = 1 * MIN ", "修正|對帳"),
    ("X03 自己的單成交時不記時間(寬限期永遠不成立)", AVG, "    if now is not None:\n        av[\"filled_ms\"]", "    if False:\n        av[\"filled_ms\"]", "修正|對帳"),
    ("X04 部位讀不到很久之後,先前的計時照算(不重新計時)", AVG, '        if now - int(av.pop("pos_bad_ms", None) or now) > READ_GAP_MS:', '        if av.pop("pos_bad_ms", None) and False:', "修正|對帳"),
    ("X05 _manage 出錯一次就把部位差異的計時歸零(第一輪的寫法)", AVG, "            if fn is _manage:\n                av[\"urgent\"] = True\n", "            if fn is _manage:\n                av[\"short_ms\"], av[\"urgent\"] = {}, True\n", "修正|對帳|隨機"),
    ("X06 成交紀錄的佐證在寬限期內不算(剛開倉就被強平 → 要等 15 分鐘)", AVG, "            if got is not None and (-got[0] if gap > 0 else got[0]) >= abs(gap) - tol:",
     "            if got is not None and not grace and (-got[0] if gap > 0 else got[0]) >= abs(gap) - tol:", "修正|對帳"),
    ("X07 佐證用的成交紀錄一律從最早查起(不從上次對得上的時刻)", AVG, 'min([int(av["sync_ms"].get(s) or 0) - 2 * MIN] + loose)', "min([0] + loose)", "修正|對帳|隨機"),
    ("X08 成交紀錄的查詢視窗不限制在 6 天內", AVG, '"startTime": max(int(since_ms), now - TRADES_CHUNK_MS)', '"startTime": int(since_ms)', "修正|對帳"),
    ("X09 核對部位時每一輪都查成交紀錄(不隔 20 秒)", AVG, '        if how is None and now - su["try_ms"] >= GAP_TRADES_EVERY_MS:', "        if how is None:", "修正|對帳"),
    ("X10 成交紀錄查詢失敗後不等就再查", AVG, '    if now < bad["until"]:\n        return None', '    if False:\n        return None', "修正|對帳"),
    ("X11 BOTH 那一列有部位也接受(單向持倉卻有部位)", AVG, "    if both:\n        raise RuntimeError", "    if False:\n        raise RuntimeError", "修正|對帳"),
    ("X12 雙向持倉的帳戶只回 BOTH 一列也當成空手", AVG, '    if not out and both is not None and not getattr(ctx, "hedge", False):', "    if not out and both is not None:", "修正|對帳"),
    ("X13 同一邊重複的列也接受(後面的蓋掉前面的)", AVG, "        elif s in SIDES and s not in out and amt * SIGN[s] >= 0 and ep >= 0:", "        elif s in SIDES and amt * SIGN[s] >= 0 and ep >= 0:", "修正|對帳"),
    ("X14 查單回應的單號不檢查", AVG, "    if oid <= 0 or oid != int(oid) or q < 0", "    if q < 0", "修正"),
    ("X15 部位讀不到也把卡住的單定案(用部位認定會出錯)", AVG, "            if since >= FIRED_MS and pos is not None:", "            if since >= FIRED_MS:", "修正"),
    ("X16 部位讀不到也把查不到的單定案", AVG, '        if pos is not None and (o["acc"] and since >= (FIRED_MS if soon else LOST_MS)', '        if (o["acc"] and since >= (FIRED_MS if soon else LOST_MS)', "修正"),
    ("X17 部位讀不到時照樣清外來的條件單", AVG, '    if ok and pos is not None and all(abs(book[s]["qty"] - pos[s][0]) <= tol for s in SIDES):',
     '    if ok and (pos is None or all(abs(book[s]["qty"] - pos[s][0]) <= tol for s in SIDES)):', "修正|對帳"),
    ("X18 沒有部位(或不用掛)的那一邊,舊停損不撤", AVG, '    if qty <= tol or not spec or spec.get("none"):\n        _drop_old(ctx, api, av, pos, stops, now)\n        return True',
     '    if qty <= tol or not spec or spec.get("none"):\n        return True', "停損|調整|修正"),
    ("X19 減倉單被說「沒有這張單」之後,成交紀錄的方向看反", AVG, '                net = got[0] if kind == "op" else -got[0]', "                net = got[0]", "修正|調整"),
    ("X20 調整卡住時每一輪都回報「有進展」(同一輪連跑 8 次)", AVG, '    return bool(av["closing"] or av.pop("again", False))\n\n\n# ---------------- 全部平倉', '    return True\n\n\n# ---------------- 全部平倉', "修正|調整"),
    ("X21 空手時斷路器跳了也進平倉 / 停機流程", AVG, "    if held:\n        # 帳戶斷路器", "    if True:\n        # 帳戶斷路器", "開關|修正"),
    ("X22 今天離前收的 30% 檢查改用 Yahoo 最新價(不是實際採用的收盤)", AVG, "    if not abs(c[-1] / c[-2] - 1.0) < JUMP_MAX:", "    if not abs(last / c[-2] - 1.0) < JUMP_MAX:", "資料"),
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
