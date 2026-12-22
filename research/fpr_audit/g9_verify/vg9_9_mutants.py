# -*- coding: utf-8 -*-
import os, shutil, subprocess, sys
from concurrent.futures import ThreadPoolExecutor

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")); TMP = r"C:\Users\peter\.claude\jobs\4cc411d4\tmp\verify\mut"
L3, L4 = "soxl_lab3.py", "soxl_lab4.py"
M = [
 ("00 對照(不改)", L4, None, None),
 ("01 走查挑選偷看當年(-15 → +200)", L4, '-01-01")) - 15; sc', '-01-01")) + 200; sc'),
 ("02 走查挑選用到年初還沒出場的交易(-15 → 0)", L4, '-01-01")) - 15; sc', '-01-01")) - 0; sc'),
 ("03 走查挑最差的規則(排序反了)", L4, "sc.sort(reverse=True)", "sc.sort()"),
 ("04 book 損益沒扣成本", L4, "net=g - u - COST)))", "net=g - u)))"),
 ("05 book 空單報酬沒反號", L4, "g = s * (px[J] / px[I] - 1); u = G.FUND_DAY", "g = (px[J] / px[I] - 1); u = G.FUND_DAY"),
 ("06 book 進場價偷看(用前一日收盤成交)", L4, "g = s * (px[J] / px[I] - 1); u = G.FUND_DAY", "g = s * (px[J] / px[np.maximum(I - 1, 0)] - 1); u = G.FUND_DAY"),
 ("07 book 出場價偷看(出場當日與次日取較好)", L4, "g = s * (px[J] / px[I] - 1); u = G.FUND_DAY", "g = np.maximum(s * (px[J] / px[I] - 1), s * (px[np.minimum(J + 1, len(px) - 1)] / px[I] - 1)); u = G.FUND_DAY"),
 ("08 fast 進場當天就能出場", L4, 'np.searchsorted(x, i, "right")', 'np.searchsorted(x, i, "left")'),
 ("09 C 空方門檻 95 → 90", L4, '"rsi5": (lambda f: f.rsi2 < 5, lambda f: f.rsi2 > 95)', '"rsi5": (lambda f: f.rsi2 < 5, lambda f: f.rsi2 > 90)'),
 ("10 SMA200 算成 100 日", L3, "f.c.rolling(200).mean()", "f.c.rolling(100).mean()"),
 ("11 SMA5 偷看明天", L3, "f.c.rolling(5).mean(), f.c.rolling(200)", "f.c.rolling(5).mean().shift(-1), f.c.rolling(200)"),
 ("12 RSI 長度 2 → 3", L3, 'f["rsi2"] = qr_data.rsi(f.c, 2)', 'f["rsi2"] = qr_data.rsi(f.c, 3)'),
 ("13 z3 偷看明天", L3, 'f["z3"] = np.log(f.c / f.c.shift(3))', 'f["z3"] = np.log(f.c.shift(-1) / f.c.shift(3))'),
 ("14 合成三倍漏融資", L3, "((lev - 1) * rate + .0095) / 252", "(.0095) / 252"),
 ("15 永續訊號用到成交那根", L3, "g[g.m <= end - 2]", "g[g.m <= end - 1]"),
 ("16 空單資金費也收(方向錯)", L4, "u = G.FUND_DAY * d * (s > 0)", "u = G.FUND_DAY * d * (s < 0)"),
 ("17 真資料接合:SOXL 價格錯位一天(進場用昨天的 SOXL 收盤)", L4, 'f = G.with_px(f, f.yc, f.yl, f.yo, hi=f.yh)', 'f = G.with_px(f, f.yc.shift(1).bfill(), f.yl, f.yo, hi=f.yh)'),
 ("18 走查樣本外把以後的年份也算進來", L4, "[yr[B[n][1]] == y]", "[yr[B[n][1]] >= y]"),
 ("19 假世界其實沒有平移", L4, "a = (I + shift[k]) % len(f)", "a = (I + 0) % len(f)"),
 ("20 最長持有 10 → 40 日", L4, "MH = 10\n", "MH = 40\n"),
]


def go(m):
    nm, fn, a, b = m; d = os.path.join(TMP, "m" + nm[:2]); os.makedirs(d, exist_ok=True)
    for f in os.listdir(ROOT):
        if f.endswith(".py") and f != "config.py": shutil.copy(os.path.join(ROOT, f), d)
    if a is not None:
        p = os.path.join(d, fn); s = open(p, encoding="utf-8", newline="").read(); a2 = a if a in s else a.replace("\n", "\r\n")
        if s.count(a2) < 1: return nm, "找不到要改的字串", ""
        open(p, "w", encoding="utf-8", newline="").write(s.replace(a2, b if a2 == a else b.replace("\n", "\r\n")))
    env = dict(os.environ, PYTHONIOENCODING="utf-8", PYTHONDONTWRITEBYTECODE="1", PYTHONUTF8="1"); r = {}
    for f in (L3, L4):
        q = subprocess.run([sys.executable, f, "--selftest"], cwd=d, env=env, capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=300)
        bad = [x[5:70] for x in q.stdout.splitlines() if x.startswith("FAIL")]; r[f] = (q.returncode, bad if q.returncode in (0, 1) and q.stdout else [(q.stderr or "")[-160:]])
    return nm, r[L3], r[L4]


if __name__ == "__main__":
    s = [m for m in M if len(sys.argv) < 2 or m[0][:2] in sys.argv[1:]]
    with ThreadPoolExecutor(5) as ex:
        for nm, a, b in ex.map(go, s):
            if isinstance(a, str): print(nm, "→", a); continue
            caught = a[0] != 0 or b[0] != 0; print("%-44s %s  lab3:%s lab4:%s" % (nm, "抓到" if caught else ("(對照)全過" if nm[:2] == "00" else "**沒抓到**"), a[1] or "過", b[1] or "過"), flush=True)
