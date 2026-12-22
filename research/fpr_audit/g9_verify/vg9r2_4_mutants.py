# -*- coding: utf-8 -*-
import ctypes, os, shutil, subprocess, sys, time
from concurrent.futures import ThreadPoolExecutor
from ctypes import wintypes

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")); TMP = r"C:\Users\peter\.claude\jobs\4cc411d4\tmp\verify2"; L3, L4 = "soxl_lab3.py", "soxl_lab4.py"
NEW = [
 ("00 對照(不改)", L4, None, None),
 ("A1 永續推估 SOXX 忘了把漲跌除以 3", L4, "- 1) / 3)          # SOXX 15:59", "- 1))          # SOXX 15:59"),
 ("A2 時機對照改從反側趨勢的日子抽", L4, 'np.flatnonzero(TREND["200"][q](f)', 'np.flatnonzero(TREND["200"][1 - q](f)'),
 ("A3 SMA50 條件空方寫反(走查 24 年有 10 年挑到這種)", L4, "lambda f: (f.c < f.sma200) & (f.c > f.sma50))}", "lambda f: (f.c < f.sma200) & (f.c < f.sma50))}"),
 ("A4 RSI50 出場門檻寫錯(3.10 靠這個出場)", L4, '"rsi50": (lambda f: f.rsi2 > 50, lambda f: f.rsi2 < 50, MH)', '"rsi50": (lambda f: f.rsi2 > 30, lambda f: f.rsi2 < 70, MH)'),
 ("A5 走查最少筆數 30 → 3", L4, "if len(w) >= 30:", "if len(w) >= 3:"),
 ("B1 95% 區間算成 50% 區間", L4, "lo=float(np.quantile(g, .025)), hi=float(np.quantile(g, .975))", "lo=float(np.quantile(g, .25)), hi=float(np.quantile(g, .75))"),
 ("B2 鄰近 27 格忽略趨勢均線參數", L4, "t, x = sm(ma), sm(ex)", "t, x = sm(200), sm(ex)"),
 ("B3 執行誤差沒有真的放進 RSI", L4, "up, dn = .5 * np.clip(c - p1, 0, None) + .5 * u, .5 * np.clip(p1 - c, 0, None) + .5 * v", "up, dn = .5 * np.clip(c0 - p1, 0, None) + .5 * u, .5 * np.clip(p1 - c0, 0, None) + .5 * v"),
 ("B4 『去掉最好 2 筆』其實去掉最差 2 筆", L4, "[L.pf(s[:-2]), L.pf(s[:-5])]", "[L.pf(s[2:]), L.pf(s[5:])]"),
 ("B5 永續資金費方向反了", L4, "fund(d.t.iloc[i] / 1000, d.t.iloc[i + h] / 1000, s) for", "fund(d.t.iloc[i] / 1000, d.t.iloc[i + h] / 1000, -s) for"),
 ("B6 兩段資料重疊(封存段多吃三年)", L3, 'SEALED = ("1994-05-04", "2010-03-10")', 'SEALED = ("1994-05-04", "2012-12-31")'),
 ("B7 --signal 虛擬部位:出場當天仍報持有", L4, "and not bool(x.iloc[-1]) and J[-1] - I[-1] < mh", "and J[-1] - I[-1] < mh"),
]


class PMC(ctypes.Structure):
    _fields_ = [("cb", wintypes.DWORD), ("f", wintypes.DWORD)] + [(k, ctypes.c_size_t) for k in ("peak", "ws", "a", "b", "c", "d", "pf", "ppf")]


class MS(ctypes.Structure):
    _fields_ = [("n", wintypes.DWORD), ("load", wintypes.DWORD)] + [(k, ctypes.c_ulonglong) for k in ("total", "avail", "tp", "ap", "tv", "av", "ax")]


def ws(h):
    m = PMC(); m.cb = ctypes.sizeof(m); f = ctypes.WinDLL("psapi").GetProcessMemoryInfo; f.argtypes = [wintypes.HANDLE, ctypes.POINTER(PMC), wintypes.DWORD]; return m.ws / 2 ** 20 if f(int(h), ctypes.byref(m), m.cb) else 0.0


def avail():
    m = MS(); m.n = ctypes.sizeof(m); ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(m)); return m.avail / 2 ** 30


def run(d, f, limit=60, cap=700):
    while avail() < 1.2: time.sleep(2)
    env = dict(os.environ, PYTHONIOENCODING="utf-8", PYTHONDONTWRITEBYTECODE="1", PYTHONUTF8="1"); o = open(os.path.join(d, f + ".out"), "wb"); p = subprocess.Popen([sys.executable, f, "--selftest"], cwd=d, env=env, stdout=o, stderr=subprocess.STDOUT, creationflags=subprocess.BELOW_NORMAL_PRIORITY_CLASS); t = time.time(); top = 0; why = ""
    while p.poll() is None:
        time.sleep(.2); m = ws(p._handle); top = max(top, m)
        if time.time() - t > limit or m > cap: why = "逾時" if time.time() - t > limit else "記憶體超限"; p.kill(); p.wait(); break
    o.close(); s = open(os.path.join(d, f + ".out"), encoding="utf-8", errors="replace").read(); bad = [x[5:60] for x in s.splitlines() if x.startswith("FAIL")]
    return p.returncode != 0 or bool(why), bad or ([why] if why else ([s.strip().splitlines()[-1][:90]] if p.returncode else [])), top, time.time() - t


def go(m):
    nm, fn, a, b = m; d = os.path.join(TMP, "m" + nm[:2]); shutil.rmtree(d, ignore_errors=True); os.makedirs(d)
    for f in os.listdir(ROOT):
        if f.endswith(".py"): shutil.copy(os.path.join(ROOT, f), d)
    if a is not None:
        p = os.path.join(d, fn); s = open(p, encoding="utf-8", newline="").read()
        if "\r\n" in s: a, b = a.replace("\n", "\r\n"), b.replace("\n", "\r\n")
        if s.count(a) != 1: return nm, "要改的字串出現 %d 次,沒有放成" % s.count(a), None
        open(p, "w", encoding="utf-8", newline="").write(s.replace(a, b))
    return nm, run(d, L3), run(d, L4)


if __name__ == "__main__":
    if sys.argv[1] == "new": L = NEW
    else:
        from vg9_9_mutants import M as L
    L = [m for m in L if len(sys.argv) < 3 or m[0][:2] in sys.argv[2:]]; n = 0
    with ThreadPoolExecutor(2) as ex:
        for nm, a, b in ex.map(go, L):
            if isinstance(a, str): print(nm, "→", a, flush=True); continue
            hit = a[0] or b[0]; n += hit; print("%-46s %s | lab3 %s | lab4 %s | 峰值 %d MB、%.0f 秒" % (nm, "抓到" if hit else ("全過(對照)" if nm[:2] == "00" else "**沒抓到**"), a[1] or "過", b[1] or "過", max(a[2], b[2]), a[3] + b[3]), flush=True)
    print("抓到 %d / %d;目前可用記憶體 %.1f GB" % (n, len([m for m in L if m[0][:2] != "00"]), avail()))
