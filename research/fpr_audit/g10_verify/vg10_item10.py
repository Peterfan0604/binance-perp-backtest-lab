# -*- coding: utf-8 -*-
import ctypes, os, shutil, subprocess, sys, tempfile, time
from ctypes import wintypes

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..")); BASE = r"C:\Users\peter\.claude\jobs\4cc411d4\tmp\verify3"
F = "soxl_lab5.py"
M = [
 ("00 對照(不改)", None, None),
 ("01 讀檔時 VIX 用到明天的(偷看未來)", 'v = G.rd("^VIX").close.reindex(x.index).ffill(); f = indicators(x.high, x.low, x.close, v, see)', 'v = G.rd("^VIX").close.reindex(x.index).ffill().shift(-1); f = indicators(x.high, x.low, x.close, v, see)'),
 ("02 波動縮放用到明天的波動(偷看未來)", 'a, b = averages(f); return risk * (a + ratio * b) * scale(f.sd), a * scale(f.sd), ratio * b * scale(f.sd)', 'a, b = averages(f); q = scale(f.sd.shift(-1).ffill()); return risk * (a + ratio * b) * q, a * q, ratio * b * q'),
 ("03 日曆日一律當 1 天(週末少收資金費)", 'return r, np.r_[0, np.diff(f.index.to_numpy()).astype("timedelta64[D]").astype(int)]', 'return r, np.r_[0, np.ones(len(f) - 1, int)]'),
 ("04 成本常數少十倍", 'C1, FUND = G.OUT, L.COST["base"] / 2, G.FUND_DAY', 'C1, FUND = G.OUT, L.COST["base"] / 20, G.FUND_DAY'),
 ("05 Sharpe 年化用 365", 'r = dict(sharpe=float(x.mean() / x.std() * 252 ** .5)', 'r = dict(sharpe=float(x.mean() / x.std() * 365 ** .5)'),
 ("06 登記判定 1~3 只要過一項就給『通用性有限』", 'sum(ok[:3]) >= 2 else "不成立"', 'sum(ok[:3]) >= 1 else "不成立"'),
 ("07 逐筆 PF 不扣成本", '* (s > 0) - 2 * C1))', '* (s > 0)))'),
 ("08 旋轉對照的 p 值不等號寫反", 'p=float((1 + (z >= a).sum()) / (1 + reps))', 'p=float((1 + (z >= a + 1).sum()) / (1 + reps))'),
 ("09 永續訊號改用官方收盤(偷看 15:59 之後)", 'see[d.index] = M.est_soxx(x.close.shift(1).reindex(d.index), y.shift(1).reindex(d.index), d.p)', 'see[d.index] = x.close.reindex(d.index)'),
 ("10 永續資金費正負號寫反", 'd["fund"] = np.r_[0, cs[j[1:]] - cs[j[:-1]]]', 'd["fund"] = -np.r_[0, cs[j[1:]] - cs[j[:-1]]]'),
 ("11 停用條款方向寫反(--signal)", "停用(只剩 B)' if c >= AC_MAX else '照常'", "停用(只剩 B)' if c <= AC_MAX else '照常'"),
 ("12 海外組改用當地同一天的 VIX(還沒發生)", 'v = G.rd("^VIX").close.reindex(x.index - pd.Timedelta(days=1), method="ffill", limit=7).set_axis(x.index)', 'v = G.rd("^VIX").close.reindex(x.index, method="ffill", limit=7).set_axis(x.index)'),
 ("13 第二段價格沒用 SOXL(改合成三倍)", 'build("SOXX", "SOXL", *G.SEEN)]', 'build("SOXX", None, *G.SEEN)]'),
 ("14 t 值沒乘根號天數", 't=float(x.mean() / x.std() * len(x) ** .5))\n    if H', 't=float(x.mean() / x.std() * len(x) ** .6))\n    if H'),
 ("15 今天的目標部位就吃今天的報酬", 'x[t] = h * ret[t] - (max(h, 0) * FUND * days[t] if fund is None else h * fund[t]); h *= 1 + ret[t]\n        if moves', 'x[t] = w[t] * ret[t] - (max(h, 0) * FUND * days[t] if fund is None else h * fund[t]); h *= 1 + ret[t]\n        if moves'),
 ("16 空單也付資金費", 'x[t] = h * ret[t] - (max(h, 0) * FUND * days[t] if fund is None', 'x[t] = h * ret[t] - (abs(h) * FUND * days[t] if fund is None'),
 ("17 z 分數的標準差不含今天", 'sd = np.sqrt((q + x * x - (a + x) ** 2 / 20) / 19)', 'sd = np.sqrt((q - a ** 2 / 19) / 18)'),
 ("18 對帳單口徑漏掉期末未平倉", 'return np.array(out + ([u - fee] if h else []))', 'return np.array(out)'),
 ("19 登記判定 9 檔門檻改 5 檔", 'u["both_positive"] >= 9', 'u["both_positive"] >= 5'),
 ("20 --signal 把盤中當成已收盤", 'live = k.date() == now.date() and now.hour < M.close_hour(now.date())', 'live = k.date() == now.date() and now.hour > M.close_hour(now.date())'),
 ("21 重抽樣打折方向寫反(報酬變高)", 'z = x - x.mean() * (1 - cut); n = int(years * 252)', 'z = x + x.mean() * (1 - cut); n = int(years * 252)'),
 ("22 B 的進場用『VIX ≥ 門檻或超賣』", 'M.OSC[o][0](f) & (f.vix > v), M.EXIT[x][0](f) if M.EXIT[x][0] else None, M.EXIT[x][2], 1); np.add.at(db', 'M.OSC[o][0](f) | (f.vix > v), M.EXIT[x][0](f) if M.EXIT[x][0] else None, M.EXIT[x][2], 1); np.add.at(db'),
]


class PMC(ctypes.Structure):
    _fields_ = [("cb", wintypes.DWORD), ("PageFaultCount", wintypes.DWORD)] + [(n, ctypes.c_size_t) for n in ("Peak", "WS", "a", "b", "c", "d", "Pagefile", "PeakPagefile")]


def ws(h):
    p = PMC(); p.cb = ctypes.sizeof(p); ctypes.windll.psapi.GetProcessMemoryInfo(wintypes.HANDLE(int(h)), ctypes.byref(p), p.cb); return p.WS / 1e6


def go(a, b):
    with tempfile.TemporaryDirectory(dir=BASE) as d:
        for f in os.listdir(ROOT):
            if f.endswith(".py"): shutil.copy(os.path.join(ROOT, f), d)
        if a is not None:
            q = os.path.join(d, F); s = open(q, encoding="utf-8", newline="").read(); a = a.replace("\n", "\r\n") if "\r\n" in s else a; b = b.replace("\n", "\r\n") if "\r\n" in s else b
            if s.count(a) != 1: return None, "要改的字串出現 %d 次" % s.count(a)
            open(q, "w", encoding="utf-8", newline="").write(s.replace(a, b))
        env = dict(os.environ, PYTHONIOENCODING="utf-8", PYTHONUTF8="1", PYTHONDONTWRITEBYTECODE="1", OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1"); o = os.path.join(d, "o.txt")
        with open(o, "wb") as h:
            p = subprocess.Popen([sys.executable, F, "--selftest"], cwd=d, env=env, stdout=h, stderr=subprocess.STDOUT, creationflags=subprocess.IDLE_PRIORITY_CLASS); t = time.time(); why = ""
            while p.poll() is None:
                time.sleep(.2)
                if time.time() - t > 60 or ws(p._handle) > 500: why = "逾時或記憶體超限"; p.kill(); p.wait()
        s = open(o, encoding="utf-8", errors="replace").read(); return p.returncode != 0, "; ".join(x[5:40] for x in s.splitlines() if x.startswith("FAIL")) or why or (s.strip().splitlines()[-1][:80] if p.returncode else "")


lo, hi = int(sys.argv[1]), int(sys.argv[2])
for nm, a, b in M[lo:hi + 1]:
    r, w = go(a, b); print({None: "放不進去", True: "抓到", False: "全過(對照)" if a is None else "**沒抓到**"}[r], nm, "|", w, flush=True)
