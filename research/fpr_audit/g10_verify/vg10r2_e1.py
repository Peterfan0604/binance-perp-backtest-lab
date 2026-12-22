# -*- coding: utf-8 -*-
import contextlib, ctypes, io, os, sys, time
from ctypes import wintypes
os.environ.setdefault("OMP_NUM_THREADS", "1")
ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..")); sys.path.insert(0, ROOT); os.chdir(ROOT)
M = [
 ("R01 --signal:停損價用 SOXX 的價格算", 'px = float(q["SOXL"].close.iloc[-1]); s = stop_price', 'px = float(q["SOXX"].close.iloc[-1]); s = stop_price'),
 ("R02 --signal:多空的漲 / 跌寫反", "'跌' if v['target'] > 0 else '漲'", "'漲' if v['target'] > 0 else '跌'"),
 ("R03 --signal:停損價用前一天的目標", 's = stop_price(px, v["target"])', 's = stop_price(px, v["prev"])'),
 ("R04 advice:歷史不足時不擋(自相關 NaN 當成照常)", "    if not np.isfinite(c.iloc[-1]):\n        raise SystemExit", "    if False:\n        raise SystemExit"),
 ("R05 advice:A、B 平均部位顯示對調", "a=float(a[-1]), b=float(b[-1])", "a=float(b[-1]), b=float(a[-1])"),
 ("R06 advice:VIX 顯示 / 使用錯一天(顯示前一天)", "vix=float(f.vix.iloc[-1])", "vix=float(f.vix.iloc[-2])"),
 ("R07 crash:1987 用 VIX(沒資料 → B 全不觸發)而不是 VXO", "f = G.cut(triple(indicators(x.high, x.low, x.close, align_vix(x.index, V)), x), \"1986-01-02\"", "f = G.cut(triple(indicators(x.high, x.low, x.close, align_vix(x.index, vix)), x), \"1986-01-02\""),
 ("R08 crash:放回 1995–2026 時觸發後就停(halt)", "limit=lim, halt=False)", "limit=lim)"),
 ("R09 basket:平均改中位數", ".clip(-.6, 1).mean(axis=1)", ".clip(-.6, 1).median(axis=1)"),
 ("R10 guarded:用目標部位(不是實際部位)判斷觸發", "if h and h * (lo[t] if h > 0 else hi[t]) <= -limit", "if h and t and w[t - 1] * (lo[t] if h > 0 else hi[t]) <= -limit"),
 ("R11 guarded:看昨天的盤中高低", "h * (lo[t] if h > 0 else hi[t]) <= -limit", "h * (lo[t - 1] if h > 0 else hi[t - 1]) <= -limit"),
 ("R12 guarded:觸發後部位沒歸零就重新建立(少算一次進場費)", "h = 0.; hit.append(t)", "h = w[t]; hit.append(t)"),
 ("R13 perp_frame:剛好在 16:00 結算的資金費算到下一天", 'np.searchsorted(ft, d.t, "right"); d["fund"]', 'np.searchsorted(ft, d.t, "left"); d["fund"]'),
 ("R14 perp_frame:狀態機從永續上市那天才開始", "f = f[f.index >= G.SEEN[0]]\n    w, a, b = core(f)", "f = f[f.index >= d.index[0]]\n    w, a, b = core(f)"),
 ("R15 perp_frame:高低價只用到昨天", "f = indicators(x.high, x.low, x.close, align_vix(x.index, vix), see); f = f[f.index", "f = indicators(x.high.shift(1), x.low.shift(1), x.close, align_vix(x.index, vix), see); f = f[f.index"),
 ("R16 averages:VIX 門檻用 ≥", "(f.vix > v).to_numpy(bool) for v in", "(f.vix >= v).to_numpy(bool) for v in"),
 ("R17 averages:固定持有天數的規則也套用 SMA5 出場", "(z(v[0]), z(v[1])) for k, v in q.items()} for q in (M.OSC, M.TREND, M.EXIT))", "(z(v[0] or M.EXIT['sma5'][0]), z(v[1] or M.EXIT['sma5'][1])) for k, v in q.items()} for q in (M.OSC, M.TREND, M.EXIT))"),
 ("R18 null:第二段沒有平移", "q = [approx(np.roll(w, rng.integers(60, len(w) - 60)), r, d) for w, r, d in P]", "q = [approx(np.roll(w, rng.integers(60, len(w) - 60)) if i == 0 else w, r, d) for i, (w, r, d) in enumerate(P)]"),
 ("R19 robust:停用條款停掉 B 而不是 A", "(a * ~(c >= AC_MAX) + RATIO * b)", "(a + RATIO * b * ~(c >= AC_MAX))"),
 ("R20 mar_boot:一天一天抽(沒有保留連續性)", "reps=2000, block=60, seed=2", "reps=2000, block=1, seed=2"),
 ("R21 run:第一段沒有從 1995-06-01 起算", 'f = f[f.index >= "1995-06-01"] if n[:4] == "1995" else f; r, d = market(f); res[n] = {}', 'r, d = market(f); res[n] = {}'),
 ("R22 run:晚一天執行其實沒有晚", "z, Hz = account(np.r_[0, w[:-1]], r, d)", "z, Hz = account(w, r, d)"),
 ("R23 stop_price:部位剛好等於上限時給 0 元", "limit / w >= 1", "limit / w > 1"),
 ("R24 external:海外組的 VIX 沒有真的用上(算了沒存)", 'f["vix"] = align_vix(G.cut', 'vix_unused = align_vix(G.cut'),
]
ctypes.windll.kernel32.SetPriorityClass(wintypes.HANDLE(-1), 0x40); src = open("soxl_lab5.py", encoding="utf-8", newline="").read().replace("\r\n", "\n"); hit = n = 0; t0 = time.time()
for nm, a, b in M:
    if src.count(a) != 1: print("放不進去(%d 次)" % src.count(a), nm); continue
    ns = {"__name__": "mutant", "__file__": os.path.join(ROOT, "soxl_lab5.py")}; why = ""
    try:
        exec(compile(src.replace(a, b), "m", "exec"), ns)
        with contextlib.redirect_stdout(io.StringIO()): ns["selftest"](stop=True)
    except BaseException as e: why = (type(e).__name__ + ": " if not isinstance(e, AssertionError) else "") + str(e)[:60]
    n += 1; hit += bool(why); print("抓到  " if why else "**沒抓到**", nm, "|", why, flush=True)
print("抓到 %d / %d;%.0f 秒" % (hit, n, time.time() - t0))
