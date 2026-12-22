# -*- coding: utf-8 -*-
import json, os, sys

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")); TMP = r"C:\Users\peter\.claude\jobs\4cc411d4\tmp\verify\rerun"


def main():
    os.makedirs(TMP, exist_ok=True); os.chdir(ROOT); sys.path.insert(0, ROOT)
    import soxl_lab3 as G3, soxl_lab4 as G4
    real = os.path.join(ROOT, "research_out", "soxl_lab"); G3.OUT = G4.OUT = TMP; c = sys.argv[1]; so = sys.stdout; sys.stdout = open(os.path.join(TMP, "log_%s.txt" % c), "w", encoding="utf-8")
    fs = {"run": (G4.run, ["g9d_results.json", "g9d_trades_C.csv", "g9d_trades_R.csv"]), "perp": (G4.perp, ["g9d_perp.json", "g9d_trades_perp_C.csv", "g9d_trades_perp_R.csv"]), "external": (G4.external, ["g9d_external.json"]),
          "wf": (G4.wf, ["g9d_walkforward.json", "g9d_wf_t.csv", "g9d_wf_minpf.csv"]), "lab3": (lambda: (G3.run(), G3.perp(), G3.external(), G3.run_r()), ["g9_results.json", "g9_trades_P1.csv", "g9_trades_P2.csv", "g9_trades_perp.csv", "g9b_external.json", "g9c_results.json", "g9c_trades_R.csv"])}[c]
    fs[0](); sys.stdout.close(); sys.stdout = so
    for f in fs[1]:
        a, b = (open(os.path.join(p, f), "rb").read().replace(b"\r\n", b"\n") for p in (real, TMP))
        same = a == b
        if not same and f.endswith(".json"):
            def flat(x, p=""):
                if isinstance(x, dict): return [q for k, v in x.items() for q in flat(v, p + "/" + str(k))]
                if isinstance(x, list): return [q for k, v in enumerate(x) for q in flat(v, p + "/" + str(k))]
                return [(p, x)]
            A, B = dict(flat(json.loads(a))), dict(flat(json.loads(b))); d = [(k, A.get(k), B.get(k)) for k in A if A.get(k) != B.get(k) and not (isinstance(A[k], float) and isinstance(B.get(k), float) and (abs(A[k] - B[k]) < 1e-9 or (A[k] != A[k] and B[k] != B[k])))]
            print(f, "位元不同;數值不同的欄位", len(d), d[:5])
        else:
            print(f, "逐位元相同" if same else "不同")


if __name__ == "__main__":
    main()
