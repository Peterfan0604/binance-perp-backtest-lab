# -*- coding: utf-8 -*-
import contextlib, ctypes, io, os, sys, time
from ctypes import wintypes
os.environ.setdefault("OMP_NUM_THREADS", "1")
ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..")); sys.path.insert(0, ROOT); os.chdir(ROOT)
M = [
 ("S1 signal_text:停用條款的文字寫反(停用時說照常)", "'停用,目標部位只剩 B' if v['stop'] else '照常'", "'照常' if v['stop'] else '停用,目標部位只剩 B'"),
 ("S2 signal_text:盤中那行『上一個收盤的目標』印成今天的", "的目標部位:{v['prev']:+.1%} 權益", "的目標部位:{v['target']:+.1%} 權益"),
 ("S3 signal_text:停損價公式提示少了除以部位", "停損價 = 收盤價 × (1 − {LIMIT:.0%} ÷ 實際部位)", "停損價 = 收盤價 × (1 − {LIMIT:.0%})"),
 ("S4 signal_text:部位小的多單也印出停損價(負價)", 'if s else "部位太小', 'if s is not None or w > 0 else "部位太小'),
 ("S5 case87:有上限的兩週合計只從 10-19 算起", 'z = pd.Series(z, index=f.index[m])["1987-10-12":]', 'z = pd.Series(z, index=f.index[m])["1987-10-19":]'),
 ("S6 case87:有上限的兩週合計用最差日", "float(z.min()), float(z.sum())]", "float(z.min()), float(z.min())]"),
 ("S7 stopped:停用時 B 也打對折", "~(np.asarray(ac, float) >= AC_MAX) + ratio * b)", "~(np.asarray(ac, float) >= AC_MAX) + ratio * b * (1 - .5 * (np.asarray(ac, float) >= AC_MAX)))"),
 ("S8 crash:標普與那斯達克標籤對調", '("^GSPC", G.rd("^GSPC")), ("^NDX", G.rd("^NDX"))):\n        q = res["1987"]', '("^GSPC", G.rd("^NDX")), ("^NDX", G.rd("^GSPC"))):\n        q = res["1987"]'),
 ("S9 crash:反應期間的損益少算起始段", "float(x[i:i + n].sum()) if n else None", "float(x[i + n:i + 2 * n].sum()) if n else None"),
 ("S10 robust:對照組『一直抱』沒有波動縮放", '("一直抱 SOXL", lambda f, a, b: scale(f.sd))', '("一直抱 SOXL", lambda f, a, b: scale(f.sd) * 0 + .35)'),
 ("S11 --held 沒有讀到(永遠當成沒給)", 'if "--held" in sys.argv else None', 'if "--holding" in sys.argv else None'),
 ("S12 signal:SOXL 抓成 SOXX", '("SOXL", "SOXL")):\n        x = soxl_fetch', '("SOXL", "SOXX")):\n        x = soxl_fetch'),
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
