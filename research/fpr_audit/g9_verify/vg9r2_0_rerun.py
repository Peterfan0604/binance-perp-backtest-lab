# -*- coding: utf-8 -*-
import io, os, sys, contextlib
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")); TMP = r"C:\Users\peter\.claude\jobs\4cc411d4\tmp\verify2\rerun"; os.makedirs(TMP, exist_ok=True); os.chdir(ROOT); sys.path.insert(0, ROOT)
import soxl_lab3 as G3, soxl_lab4 as G4
G3.OUT = G4.OUT = TMP; real = os.path.join(ROOT, "research_out", "soxl_lab")
for fn, fs in ((G4.stress, ["g9d_stress.json"]), (G4.run, ["g9d_results.json", "g9d_trades_C.csv", "g9d_trades_R.csv"]), (G4.perp, ["g9d_perp.json", "g9d_trades_perp_C.csv", "g9d_trades_perp_R.csv"])):
    with contextlib.redirect_stdout(io.StringIO()): fn()
    for f in fs: a, b = (open(os.path.join(p, f), "rb").read().replace(b"\r\n", b"\n") for p in (real, TMP)); print(f, "逐位元相同" if a == b else "不同", flush=True)
