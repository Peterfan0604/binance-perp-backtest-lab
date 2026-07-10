#!/usr/bin/env python3
# -*- coding: utf-8 -*-
import os, sys, tempfile
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import qr_collect as qc
import pandas as pd

COLS = ["ts", "a", "b"]
def _row(ts, a=1.5, b=2): return dict(ts=ts, a=a, b=b)

results = []
def check(name, cond):
    results.append(bool(cond))
    print("[%d] %s:%s" % (len(results), name, "PASS" if cond else "FAIL"))

def main():
    d = tempfile.mkdtemp()

    p = os.path.join(d, "clean.csv")
    w1 = qc.append_row(p, _row(1000), COLS)
    w2 = qc.append_row(p, _row(2000), COLS)
    w3 = qc.append_row(p, _row(2000), COLS)
    w4 = qc.append_row(p, _row(1500), COLS)
    exp = b"ts,a,b\n1000,1.5,2\n2000,1.5,2\n"
    check("clean path 行為不變(表頭/去重/位元)",
          w1 and w2 and (not w3) and (not w4) and open(p, "rb").read() == exp)

    before = open(p, "rb").read()
    t = qc._repair_tail(p, COLS)
    check("乾淨檔自癒零觸碰", t == 0 and open(p, "rb").read() == before)

    p3 = os.path.join(d, "smallfrag.csv")
    qc.append_row(p3, _row(1000), COLS); qc.append_row(p3, _row(2000), COLS)
    with open(p3, "ab") as f: f.write(b"17")
    ok = qc.append_row(p3, _row(3000), COLS)
    df = pd.read_csv(p3)
    check("小殘值半截自癒(不夾垃圾列)",
          ok and list(df["ts"]) == [1000, 2000, 3000] and bool(df["ts"].is_monotonic_increasing))

    p4 = os.path.join(d, "bigfrag.csv")
    qc.append_row(p4, _row(1000), COLS); qc.append_row(p4, _row(2000), COLS)
    with open(p4, "ab") as f: f.write(b"17829072000000")
    ok = qc.append_row(p4, _row(3000), COLS)
    df = pd.read_csv(p4)
    check("大殘值半截自癒(修資料斷流)", ok and list(df["ts"]) == [1000, 2000, 3000])

    p5 = os.path.join(d, "badline.csv")
    qc.append_row(p5, _row(1000), COLS)
    with open(p5, "ab") as f: f.write(b"garbage,1\n")
    ok = qc.append_row(p5, _row(2000), COLS)
    df = pd.read_csv(p5)
    check("欄數不符壞列自癒", ok and list(df["ts"]) == [1000, 2000] and list(df.columns) == COLS)

    p6 = os.path.join(d, "hdr.csv")
    with open(p6, "wb") as f: f.write(b"ts,a,b\r\n")
    ok = qc.append_row(p6, _row(1000), COLS)
    raw = open(p6, "rb").read()
    check("CRLF 表頭保留+不重複", ok and raw.startswith(b"ts,a,b\r\n")
          and raw.count(b"ts,a,b") == 1 and raw.endswith(b"1000,1.5,2\n"))

    p7 = os.path.join(d, "verify.csv")
    qc.append_row(p7, _row(1000), COLS)
    orig_fsync = os.fsync
    state = {"armed": True}
    def evil_fsync(fd):
        orig_fsync(fd)
        if state["armed"]:
            state["armed"] = False
            os.truncate(p7, os.path.getsize(p7) - 2)
    raised = False
    os.fsync = evil_fsync
    try:
        qc.append_row(p7, _row(2000), COLS)
    except RuntimeError:
        raised = True
    finally:
        os.fsync = orig_fsync
    check("讀回驗證 fail-closed(FS 異常必炸)", raised)

    ok = qc.append_row(p7, _row(3000), COLS)
    df = pd.read_csv(p7)
    check("炸後自癒復原", ok and list(df["ts"]) == [1000, 3000]
          and bool(df["ts"].is_monotonic_increasing))

    print()
    print("appendsafe: %d/%d 通過" % (sum(results), len(results)))
    return 0 if all(results) else 1

if __name__ == "__main__":
    sys.exit(main())
