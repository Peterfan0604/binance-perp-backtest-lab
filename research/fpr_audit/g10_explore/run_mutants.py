# -*- coding: utf-8 -*-
import _thread
import contextlib
import ctypes
import io
import os
import sys
import threading
import time
from ctypes import wintypes

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..")); sys.path.insert(0, ROOT); os.chdir(ROOT)
M = [
 ("00 對照(不改)", None, None),
 ("01 VIX 用到明天的", "else vix.reindex(idx).ffill()", "else vix.reindex(idx).ffill().shift(-1).ffill()"),
 ("02 波動縮放用到明天的", "    a, b = averages(f); return risk * (a + ratio * b) * scale(f.sd), a * scale(f.sd), ratio * b * scale(f.sd)", "    a, b = averages(f); q = scale(f.sd.shift(-1).ffill()); return risk * (a + ratio * b) * q, a * q, ratio * b * q"),
 ("03 日曆日一律 1 天", 'np.r_[0, np.diff(f.index.to_numpy()).astype("timedelta64[D]").astype(int)]', "np.r_[0, np.ones(len(f) - 1, int)]"),
 ("04 成本少十倍", 'L.COST["base"] / 2, G.FUND_DAY', 'L.COST["base"] / 20, G.FUND_DAY'),
 ("05 Sharpe 用 365 日", "r = dict(sharpe=float(x.mean() / x.std() * 252 ** .5)", "r = dict(sharpe=float(x.mean() / x.std() * 365 ** .5)"),
 ("06 判定:三項只要過一項", "sum(ok[:3]) >= 2", "sum(ok[:3]) >= 1"),
 ("07 逐筆 PF 不扣成本", "* (s > 0) - 2 * C1))", "* (s > 0)))"),
 ("08 p 值少算", ">= real).sum()", "> real).sum() * 0"),
 ("09 永續訊號改用官方收盤", "see[d.index] = M.est_soxx(x.close.shift(1).reindex(d.index), y.shift(1).reindex(d.index), d.p)", "see[d.index] = x.close.reindex(d.index)"),
 ("10 永續資金費反號", 'np.r_[0, cs[j[1:]] - cs[j[:-1]]]', '-np.r_[0, cs[j[1:]] - cs[j[:-1]]]'),
 ("11 停用方向寫反", "~(np.asarray(ac, float) >= AC_MAX)", "~(np.asarray(ac, float) <= AC_MAX)"),
 ("12 海外用當天 VIX", 'idx - pd.Timedelta(days=1), method="ffill"', 'idx, method="ffill"'),
 ("13 第二段價格沒用 SOXL", '*G.SEALED), build("SOXX", "SOXL", *G.SEEN)]', '*G.SEALED), build("SOXX", None, *G.SEEN)]'),
 ("14 t 值次方錯", "t=float(x.mean() / x.std() * len(x) ** .5)", "t=float(x.mean() / x.std() * len(x) ** .6)"),
 ("15 今天的目標就吃今天的報酬", "        x[t] = h * ret[t] - (max(h, 0) * FUND * days[t] if fund is None else h * fund[t]); h *= 1 + ret[t]\n        if moves", "        x[t] = w[t] * ret[t] - (max(h, 0) * FUND * days[t] if fund is None else h * fund[t]); h *= 1 + ret[t]\n        if moves"),
 ("16 空單也付資金費", "x[t] = h * ret[t] - (max(h, 0) * FUND * days[t] if fund is None", "x[t] = h * ret[t] - (abs(h) * FUND * days[t] if fund is None"),
 ("17 標準差不含今天", "sd = np.sqrt((q + x * x - (a + x) ** 2 / 20) / 19)", "sd = np.sqrt((q - a ** 2 / 19) / 18)"),
 ("18 對帳單漏掉期末未平倉", "return np.array(out + ([u - fee] if h else []))", "return np.array(out)"),
 ("19 判定 9 檔改 5 檔", 'u["both_positive"] >= 9', 'u["both_positive"] >= 5'),
 ("20 盤中 / 收盤判斷寫反", "live=k.date() == now.date() and now.hour < M", "live=k.date() == now.date() and now.hour > M"),
 ("21 重抽樣打折方向反", "z = x - x.mean() * (1 - cut)", "z = x + x.mean() * (1 - cut)"),
 ("22 B 進場用或", "(O[o][0] & V[v], X[x][0]", "(O[o][0] | V[v], X[x][0]"),
 ("23 出場當天不能再進", "pos &= ~(Q[t] | (age >= mh)); new = E[t] & ~pos", "old = pos.copy(); pos &= ~(Q[t] | (age >= mh)); new = E[t] & ~old"),
 ("24 持有天數多一天", "(age >= mh)); new", "(age > mh)); new"),
 ("25 空方用多方出場", "(O[o][i] & T[t][i], X[x][i], M.EXIT[x][2])", "(O[o][i] & T[t][i], X[x][0], M.EXIT[x][2])"),
 ("26 A 的分母用錯", "return a / m, b / len(PANIC)", "return a / (2 * m), b / len(PANIC)"),
 ("27 B 用昨天的 VIX", "V = {v: (f.vix > v)", "V = {v: (f.vix.shift(1) > v)"),
 ("28 單日上限看收盤不看盤中", "h * (lo[t] if h > 0 else hi[t]) <= -limit", "h * ret[t] <= -limit"),
 ("29 觸發後不停", "            if halt:\n                break\n", "            if halt:\n                pass\n"),
 ("30 單日上限:滑價變有利", "x[t] -= limit + abs(h) * (slip + cost)", "x[t] -= limit - abs(h) * (slip + cost)"),
 ("31 單日上限:空單看最低", "h * (lo[t] if h > 0 else hi[t]) <= -limit", "h * lo[t] <= -limit"),
 ("32 停損價方向反", "px * (1 - limit / w)", "px * (1 + limit / w)"),
 ("33 顯示停用但目標沒改", "s = stopped(a, b, f.sd, c); k = f.index[-1]", "s = core(f)[0]; k = f.index[-1]"),
 ("34 反應天數條件反", "i = np.flatnonzero(c >= thr)", "i = np.flatnonzero(c <= thr)"),
 ("35 永續用 16:00 成交", "d.before.pct_change().fillna(0)\n    return d", "d.after.pct_change().fillna(0)\n    return d"),
 ("36 對帳單:手續費不按比例", "u, fee, c = u * (1 - s), fee * (1 - s), c - k", "u, fee, c = u * (1 - s), fee, c - k"),
 ("37 小帳戶:減倉也受限", "add = abs(k) if k * h <= 0 else max(abs(k) - abs(h), 0)", "add = abs(abs(k) - abs(h))"),
 ("38 複利回撤從起點算", "(1 - e / np.maximum.accumulate(np.maximum(e, 1))).max()", "(1 - e).max()"),
 ("39 轉向費用歸新的一筆", "cur = (0. if a else x[t]) if s[t] else None", "cur = x[t] if s[t] else None"),
 ("40 海外組沒開時差", '("海外組", G.INTL, True)', '("海外組", G.INTL, False)'),
 ("41 倍數乘到 A", "risk * (a + ratio * b) * scale(f.sd), a", "risk * (a * ratio + b) * scale(f.sd), a"),
 ("42 自相關差兩天", ".corr(r.shift(1))", ".corr(r.shift(2))"),
 ("43 盤中回撤用今天的部位", "h = np.r_[0, H[:-1]]; bad", "h = H; bad"),
 ("44 旋轉對照用當天部位", "x[1:] = w[:-1] * r[1:]", "x[1:] = w[1:] * r[1:]"),
 ("45 合成三倍漏掉盤中倍數", "(1 + 3 * (q / x.close.shift(1) - 1)) for q in (x.low, x.high)", "(1 + 1 * (q / x.close.shift(1) - 1)) for q in (x.low, x.high)"),
 ("46 調整門檻只看目前部位", "abs(w - h) > band * max(abs(w), abs(h), 1e-12)", "abs(w - h) > band * max(abs(h), 1e-12)"),
 ("47 目標歸零不強制平倉", "return (w == 0 and h != 0) or w * h < 0 or", "return w * h < 0 or"),
 ("48 IBS 分母沒含今天看到的價格", "hi, lo = np.maximum(h, s), np.minimum(l, s); p, r", "hi, lo = h, l; p, r"),
 ("49 RSI2 權重錯", "q.ewm(alpha=.5, adjust=False)", "q.ewm(alpha=1 / 3, adjust=False)"),
 ("50 風險倍數沒乘", "return risk * (a + ratio * b)", "return 1 * (a + ratio * b)"),
 ("51 永續訊號用 15:59 成交價(偷看一分鐘)", "y.shift(1).reindex(d.index), d.p)", "y.shift(1).reindex(d.index), d.before)"),
 ("52 指標暖身不足(從起點才開始讀)", 'x = G.cut(G.rd(under), "1900", b); f = indicators', 'x = G.cut(G.rd(under), a, b); f = indicators'),
 ("53 第一段算過頭(到 2026 年)", 'build("^SOX", None, *G.SEALED)', 'build("^SOX", None, G.SEALED[0], G.SEEN[1])'),
 ("54 1987 籃子:盤中低用收盤", "np.minimum(p * (1 + g(\"low\")), c).fillna(c)", "c"),
 ("R01 停損價用 SOXX 的價格", 'px = float(q["SOXL"].close.iloc[-1])', 'px = float(q["SOXX"].close.iloc[-1])'),
 ("R02 停損文字:漲 / 跌寫反", "'跌' if w > 0 else '漲'", "'漲' if w > 0 else '跌'"),
 ("R03 用前一天的目標", 'w = v["target"] if go else held', 'w = v["prev"] if go else held'),
 ("R04 歷史不足不擋", "    if not np.isfinite(c.iloc[-1]):", "    if False:"),
 ("R05 A / B 顯示對調", "a=float(a[-1]), b=float(b[-1])", "a=float(b[-1]), b=float(a[-1])"),
 ("R06 顯示前一天的 VIX", "vix=float(f.vix.iloc[-1])", "vix=float(f.vix.iloc[-2])"),
 ("R07 1987 用 VIX", 'res["1987"][n] = case87(x, V)', 'res["1987"][n] = case87(x, vix)'),
 ("R08 放回歷史時觸發後就停", "limit=lim, halt=False)", "limit=lim)"),
 ("R09 籃子用中位數", ".clip(-.6, 1).mean(axis=1)", ".clip(-.6, 1).median(axis=1)"),
 ("R10 上限看目標不看實際部位", "if h and h * (lo[t] if h > 0 else hi[t]) <= -limit", "if h and t and w[t - 1] * (lo[t] if h > 0 else hi[t]) <= -limit"),
 ("R11 上限看昨天的高低", "h * (lo[t] if h > 0 else hi[t]) <= -limit", "h * (lo[t - 1] if h > 0 else hi[t - 1]) <= -limit"),
 ("R12 觸發後部位沒歸零", "h = 0.; hit.append(t)", "h = w[t]; hit.append(t)"),
 ("R13 剛好 16:00 的資金費算到隔天", 'np.searchsorted(ft, d.t, "right")', 'np.searchsorted(ft, d.t, "left")'),
 ("R14 狀態機從永續上市才開始", "f = f[f.index >= G.SEEN[0]]\n    w, a, b = core(f)", "f = f[f.index >= d.index[0]]\n    w, a, b = core(f)"),
 ("R15 永續的高低用昨天的", "f = indicators(x.high, x.low, x.close, align_vix(x.index, vix), see); f = f[f.index", "f = indicators(x.high.shift(1), x.low.shift(1), x.close, align_vix(x.index, vix), see); f = f[f.index"),
 ("R16 VIX 門檻用 ≥", "(f.vix > v).to_numpy(bool)", "(f.vix >= v).to_numpy(bool)"),
 ("R17 固定天數也套 SMA5 出場", "{k: (z(v[0]), z(v[1])) for k, v in q.items()}", "{k: (z(v[0] or M.EXIT['sma5'][0]), z(v[1] or M.EXIT['sma5'][1])) for k, v in q.items()}"),
 ("R18 旋轉只平移第一段", "q = [approx(np.roll(w, rng.integers(60, len(w) - 60)), r, d) for w, r, d in P]", "q = [approx(np.roll(w, rng.integers(60, len(w) - 60)) if i == 0 else w, r, d) for i, (w, r, d) in enumerate(P)]"),
 ("R19 停用條款停掉 B", "return (a * ~(np.asarray(ac, float) >= AC_MAX) + ratio * b) * scale(sd)", "return (a + ratio * b * ~(np.asarray(ac, float) >= AC_MAX)) * scale(sd)"),
 ("R20 重抽樣一天一天抽", "reps=2000, block=60, seed=2", "reps=2000, block=1, seed=2"),
 ("R21 第一段沒從 1995-06 起算", 'f = f[f.index >= "1995-06-01"] if n[:4] == "1995" else f; r, d = market(f)', 'r, d = market(f)'),
 ("R22 晚一天其實沒晚", "return np.r_[0, np.asarray(w, float)[:-1]]", "return np.asarray(w, float)"),
 ("R23 剛好等於上限時停損價 0 元", "limit / w >= 1", "limit / w > 1"),
 ("R24 海外的 VIX 算了沒用", 'f["vix"] = align_vix(G.cut', 'unused = align_vix(G.cut'),
 ("55 沒調整時停損價仍用目標", 'w = v["target"] if go else held', 'w = v["target"]'),
 ("56 盤中賠最多:用今天的部位", "h = np.r_[0, H[:-1]]; lo, hi = swing(f)", "h = H; lo, hi = swing(f)"),
 ("57 1987:停下來 / 恢復標反", '(("停下來", True), ("當天恢復", False))', '(("停下來", False), ("當天恢復", True))'),
 ("58 晚一天執行沒用到", "account(late(w), r, d)", "account(w, r, d)"),
 ("59 壓力成本沒加倍", 's, Hs = account(w, r, d, cost=L.COST["stress"] / 2)', 's, Hs = account(w, r, d)'),
 ("60 兩週只算到 10-20", 'weeks=float(s["1987-10-12":"1987-10-23"].sum())', 'weeks=float(s["1987-10-12":"1987-10-20"].sum())'),
 ("S01 停用 / 照常文字寫反", "'停用,目標部位只剩 B' if v['stop'] else '照常'", "'照常' if v['stop'] else '停用,目標部位只剩 B'"),
 ("S02 上一個收盤的目標印成今天的", "的目標部位:{v['prev']:+.1%} 權益", "的目標部位:{v['target']:+.1%} 權益"),
 ("S03 停損公式提示少了除以部位", "(1 − {LIMIT:.0%} ÷ 實際部位)", "(1 − {LIMIT:.0%})"),
 ("S04 小部位多單也叫人掛停損", 'if s else "部位太小', 'if s is not None or (w > 0 and not out.append("單日虧損上限:掛")) else "部位太小'),
 ("S05 有上限的兩週從 10-19 才算", 'z = pd.Series(z, index=f.index[m])["1987-10-12":]', 'z = pd.Series(z, index=f.index[m])["1987-10-19":]'),
 ("S06 有上限的兩週用最差日", "float(z.min()), float(z.sum())]", "float(z.min()), float(z.min())]"),
 ("S07 停用時 B 也打對折", "~(np.asarray(ac, float) >= AC_MAX) + ratio * b)", "~(np.asarray(ac, float) >= AC_MAX) + ratio * b * (1 - .5 * (np.asarray(ac, float) >= AC_MAX)))"),
 ("S08 標普與那斯達克放反", '("^GSPC", G.rd("^GSPC")), ("^NDX", G.rd("^NDX"))):', '("^GSPC", G.rd("^NDX")), ("^NDX", G.rd("^GSPC"))):'),
 ("S09 反應期間的損益算錯段", "float(x[i:i + n].sum()) if n else None", "float(x[i + n:i + 2 * n].sum()) if n else None"),
 ("S10 一直抱沒有波動縮放", '("一直抱 SOXL", lambda f, a, b: scale(f.sd))', '("一直抱 SOXL", lambda f, a, b: scale(f.sd) * 0 + .35)'),
 ("S11 --held 沒讀到", 'if "--held" not in argv:', 'if "--holding" not in argv:'),
 ("S12 SOXL 抓成 SOXX", '("SOXL", "SOXL"))\n\n\ndef held_arg', '("SOXL", "SOXX"))\n\n\ndef held_arg'),
 ("61 --held 不檢查範圍", "if not abs(v) <= 3:", "if False:"),
]


class PMC(ctypes.Structure):
    _fields_ = [("cb", wintypes.DWORD), ("n", wintypes.DWORD)] + [(k, ctypes.c_size_t) for k in ("Peak", "WS", "a", "b", "c", "d", "Pagefile", "PeakPagefile")]


def ws():
    g = ctypes.windll.kernel32.GetCurrentProcess; g.restype = wintypes.HANDLE; p = PMC(); p.cb = ctypes.sizeof(p); ctypes.windll.psapi.GetProcessMemoryInfo(wintypes.HANDLE(g()), ctypes.byref(p), p.cb); return p.WS / 1e6


def watch(done):
    t = time.time()
    while not done.wait(.25):
        if time.time() - t > 60 or ws() > 600:
            _thread.interrupt_main(); return


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8"); ctypes.windll.kernel32.SetPriorityClass(wintypes.HANDLE(-1), 0x40)
    src = open("soxl_lab5.py", encoding="utf-8", newline="").read().replace("\r\n", "\n"); pick = sys.argv[1:]; hit = n = 0; miss = []; t0 = time.time()
    for nm, a, b in M:
        if pick and nm.split()[0] not in pick:
            continue
        if a is not None and src.count(a) != 1:
            print(f"放不進去(字串出現 {src.count(a)} 次)", nm, flush=True); miss.append(nm.split()[0]); n += 1; continue
        ns = {"__name__": "mutant", "__file__": os.path.join(ROOT, "soxl_lab5.py")}; o, why, done = io.StringIO(), "", threading.Event()
        try:
            exec(compile(src if a is None else src.replace(a, b), "soxl_lab5.py", "exec"), ns); threading.Thread(target=watch, args=(done,), daemon=True).start()
            with contextlib.redirect_stdout(o):
                ns["selftest"](stop=True)
        except KeyboardInterrupt:
            why = "逾時或記憶體超限"
        except BaseException as e:
            why = (type(e).__name__ + ": " if not isinstance(e, AssertionError) else "") + str(e)[:60]
        done.set()
        if a is None:
            print("對照:", "**不該失敗** " + why if why else o.getvalue().strip().splitlines()[-1], flush=True); continue
        n += 1; hit += bool(why); print("抓到  " if why else "**沒抓到**", nm, "|", why, flush=True); miss += [] if why else [nm.split()[0]]
    print(f"抓到 {hit} / {n};沒抓到:{miss or '無'};{time.time() - t0:.0f} 秒")
