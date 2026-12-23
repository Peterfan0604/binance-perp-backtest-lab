# -*- coding: utf-8 -*-
import glob, os, re, sys
d = sys.argv[1]
new = set((sys.argv[2] if len(sys.argv) > 2 else "zeros,double,half,onerow,wrongsym").split(","))
rows = []
for fn in sorted(glob.glob(os.path.join(d, "*.log"))):
    if os.path.basename(fn).startswith("_"):
        continue
    txt = open(fn, encoding="utf-8", errors="replace").read().splitlines()
    done = bool(txt) and txt[-1].startswith("secs")
    for l in txt:
        m = re.match(r"(!!|  ) (\S+)\s+(\S+)\s+(\S+) end=(\S+)\s+pos=\(([\d.]+), ([\d.]+)\) algos=(\d+) naked=(\d+)s under=(\d+)s halt=(\S+) last_ok=(\S+)", l)
        if m:
            rows.append(dict(bad=m.group(1) == "!!", ep=m.group(2), kind=m.group(3), win=m.group(4), end=m.group(5), naked=int(m.group(9)), halt=m.group(11) != "None",
                             last_ok=m.group(12), done=done, line=l))
    if not done:
        print("未完成:", os.path.basename(fn))
eps = sorted({r["ep"] for r in rows})
print(f"共 {len(rows)} 列;程序結束不是 Stop 的 {sum(r['end'] != 'Stop' for r in rows)} 列")
for part, sel in (("原有的故障種類", lambda r: r["kind"] not in new), ("第二輪加的「格式正確但數值錯」", lambda r: r["kind"] in new)):
    rs = [r for r in rows if sel(r)]
    print(f"== {part}:{len(rs)} 列,違規 {sum(r['bad'] for r in rs)} 列")
    for ep in eps:
        e = [r for r in rs if r["ep"] == ep]
        if e:
            wins = sorted({r["win"] for r in e})
            print(f"  {ep:11s} {len(e):4d} 列({len(wins)} 個時間窗) 違規 {sum(r['bad'] for r in e):3d} 沒有停損最長 {max(r['naked'] for r in e):6d}s 停機 {sum(r['halt'] for r in e):3d}")
    for r in rs:
        if r["bad"]:
            print("    ", r["line"][:150])
