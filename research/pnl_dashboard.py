
import json
import os
import sys
from datetime import datetime

try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass

HERE = os.path.dirname(os.path.abspath(__file__))
BOT_DIR = os.environ.get("QR_BOT_DIR") or os.path.join(
    os.path.expanduser("~"),
    "source", "repos", "CryptoTrade", "CryptoTrade_papertrade",
)
_BOT_ROOT = BOT_DIR
PAPER_LOG = os.path.join(BOT_DIR, "logs", "live_paper_log.jsonl")
LIVE_LOG  = os.path.join(BOT_DIR, "logs", "live_real_log.jsonl")
HEARTBEAT = os.path.join(BOT_DIR, "logs", "live_real_heartbeat.json")
OUT_PATH  = os.path.join(HERE, "research_out", "pnl_dashboard.html")


def _atomic_write_text(path, text):
    path = os.path.abspath(path)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = f"{path}.tmp.{os.getpid()}"
    try:
        with open(tmp, "w", encoding="utf-8") as f:
            f.write(text)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
    finally:
        if os.path.exists(tmp):
            try:
                os.remove(tmp)
            except OSError:
                pass


def collect_closes(path, active=None):
    out = []
    if not os.path.exists(path):
        return out
    with open(path, encoding="utf-8-sig") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                ev = json.loads(line)
            except Exception:
                continue
            if ev.get("type") != "close":
                continue
            lane = ev.get("lane", "")
            if not lane or (active is not None and lane not in active):
                continue
            if ev.get("pnl_actual") and ev.get("pnl") is not None:
                pnl = ev["pnl"]
            elif ev.get("pnl_est") is not None:
                pnl = ev["pnl_est"]
            else:
                pnl = 0.0
            out.append({"ts": ev.get("ts", ""), "lane": lane,
                        "pnl": pnl, "fund": ev.get("funding", 0.0) or 0.0})
    out.sort(key=lambda t: t["ts"])
    return out


def collect_equity(path, max_pts=900):
    pts = []
    if not os.path.exists(path):
        return pts
    with open(path, encoding="utf-8-sig") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                ev = json.loads(line)
            except Exception:
                continue
            if ev.get("equity") is not None and ev.get("ts"):
                pts.append((ev["ts"], ev["equity"]))
    pts.sort(key=lambda p: p[0])
    if len(pts) <= max_pts:
        return pts
    n_bucket = max_pts // 2
    step = len(pts) / n_bucket
    out = [pts[0]]
    for b in range(n_bucket):
        seg = pts[int(b * step):int((b + 1) * step)]
        if not seg:
            continue
        lo = min(seg, key=lambda p: p[1])
        hi = max(seg, key=lambda p: p[1])
        out.extend(sorted({lo, hi}, key=lambda p: p[0]))
    if out[-1] != pts[-1]:
        out.append(pts[-1])
    return out


def max_drawdown(nets):
    cum = peak = mdd = 0.0
    for n in nets:
        cum += n
        peak = max(peak, cum)
        mdd = max(mdd, peak - cum)
    return mdd


def lane_stats(trades):
    per = {}
    for t in trades:
        per.setdefault(t["lane"], []).append(t)
    rows = []
    for lane, ts_ in per.items():
        realized = sum(t["pnl"] for t in ts_)
        fund = sum(t["fund"] for t in ts_)
        wins = sum(1 for t in ts_ if t["pnl"] > 0)
        rows.append({
            "lane": lane, "start": ts_[0]["ts"][:10], "n": len(ts_),
            "w": wins, "l": len(ts_) - wins,
            "wr": wins / len(ts_) * 100 if ts_ else 0.0,
            "realized": realized, "fund": fund, "net": realized + fund,
            "mdd": max_drawdown([t["pnl"] + t["fund"] for t in ts_]),
        })
    rows.sort(key=lambda r: -r["net"])
    tot_n = sum(r["n"] for r in rows)
    tot_w = sum(r["w"] for r in rows)
    total = {
        "n": tot_n, "w": tot_w, "l": tot_n - tot_w,
        "wr": tot_w / tot_n * 100 if tot_n else 0.0,
        "realized": sum(r["realized"] for r in rows),
        "fund": sum(r["fund"] for r in rows),
        "net": sum(r["net"] for r in rows),
        "mdd": max_drawdown([t["pnl"] + t["fund"] for t in trades]),
    }
    return rows, total


def load_heartbeat():
    try:
        hb = json.load(open(HEARTBEAT, encoding="utf-8-sig"))
        return {
            "lanes": sorted(hb.get("lanes", {}).keys()),
            "equity": hb.get("equity"),
            "kill": bool(hb.get("kill_switch") or hb.get("bot_kill_switch")),
            "ts": hb.get("ts", ""),
        }
    except Exception:
        return None


def fmt(v, nd=2):
    return f"{v:+,.{nd}f}"


def cls(v):
    return "pos" if v >= 0 else "neg"


def _parse_ts(ts):
    try:
        return datetime.fromisoformat(ts.replace("Z", "+00:00")[:19]).timestamp()
    except Exception:
        return None


def _time_xlabels(time_axis, xs_raw, ts_list, x0, x1, sx, H):
    out = []
    for i in range(5):
        if time_axis:
            fx = x0 + (x1 - x0) * i / 4
            lbl = datetime.fromtimestamp(fx).strftime("%Y-%m-%d")
        else:
            idx = round(i * (len(ts_list) - 1) / 4)
            fx = xs_raw[idx]
            lbl = ts_list[idx][:10]
        anchor = "start" if i == 0 else ("end" if i == 4 else "middle")
        out.append(f'<text x="{sx(fx):.1f}" y="{H - 12}" class="ax" text-anchor="{anchor}">{lbl}</text>')
    return out

def line_chart_svg(trades, color, label):
    if len(trades) < 2:
        return '<p class="note">資料點不足，尚無曲線。</p>'
    xs_raw = [_parse_ts(t["ts"]) for t in trades]
    time_axis = not any(x is None for x in xs_raw)
    if not time_axis:
        xs_raw = list(range(len(trades)))
    cums, cum = [], 0.0
    for t in trades:
        cum += t["pnl"] + t["fund"]
        cums.append(cum)

    W, H, L, R, T, B = 1000, 280, 74, 24, 18, 40
    x0, x1 = min(xs_raw), max(xs_raw)
    y0, y1 = min(min(cums), 0.0), max(max(cums), 0.0)
    ypad = (y1 - y0) * 0.08 or 1.0
    y0, y1 = y0 - ypad, y1 + ypad
    sx = lambda x: L + (x - x0) / ((x1 - x0) or 1) * (W - L - R)
    sy = lambda y: T + (y1 - y) / ((y1 - y0) or 1) * (H - T - B)

    grid, ylabels = [], []
    for i in range(5):
        gy = y0 + (y1 - y0) * i / 4
        py = sy(gy)
        grid.append(f'<line x1="{L}" y1="{py:.1f}" x2="{W - R}" y2="{py:.1f}" class="grid"/>')
        ylabels.append(f'<text x="{L - 8}" y="{py + 4:.1f}" class="ax" text-anchor="end">{gy:+,.0f}</text>')
    zero_y = sy(0.0)
    zero = f'<line x1="{L}" y1="{zero_y:.1f}" x2="{W - R}" y2="{zero_y:.1f}" class="zero"/>'

    xlabels = _time_xlabels(time_axis, xs_raw, [t["ts"] for t in trades], x0, x1, sx, H)

    pts = [(sx(x), sy(c)) for x, c in zip(xs_raw, cums)]
    path = "M" + " L".join(f"{x:.1f},{y:.1f}" for x, y in pts)
    area = path + f" L{pts[-1][0]:.1f},{zero_y:.1f} L{pts[0][0]:.1f},{zero_y:.1f} Z"
    dots = "".join(
        f'<circle cx="{x:.1f}" cy="{y:.1f}" r="3" fill="{color}" fill-opacity="0">'
        f'<title>{t["ts"][:16].replace("T", " ")}  {t["lane"]}\n'
        f'本筆 {fmt(t["pnl"] + t["fund"])}   累積 {fmt(c)}</title></circle>'
        for (x, y), t, c in zip(pts, trades, cums))
    final = (f'<text x="{pts[-1][0] - 6:.1f}" y="{pts[-1][1] - 10:.1f}" class="final {cls(cums[-1])}"'
             f' text-anchor="end">{fmt(cums[-1])}</text>')

    return (f'<svg viewBox="0 0 {W} {H}" role="img" preserveAspectRatio="xMidYMid meet" '
            f'aria-label="{label}累積淨損益曲線，最終 {fmt(cums[-1])}">'
            f'{"".join(grid)}{zero}{"".join(ylabels)}{"".join(xlabels)}'
            f'<path d="{area}" fill="{color}" fill-opacity="0.16"/>'
            f'<path d="{path}" fill="none" stroke="{color}" stroke-width="2.5" '
            f'stroke-linejoin="round" stroke-linecap="round"/>'
            f'{dots}{final}</svg>')


def equity_chart_svg(series, color, label):
    if len(series) < 2:
        return '<p class="note">資料點不足，尚無曲線。</p>'
    xs_raw = [_parse_ts(ts) for ts, _ in series]
    time_axis = not any(x is None for x in xs_raw)
    if not time_axis:
        xs_raw = list(range(len(series)))
    ys = [v for _, v in series]

    W, H, L, R, T, B = 1000, 280, 74, 24, 18, 40
    x0, x1 = min(xs_raw), max(xs_raw)
    y0, y1 = min(ys), max(ys)
    ypad = (y1 - y0) * 0.08 or 1.0
    y0, y1 = y0 - ypad, y1 + ypad
    sx = lambda x: L + (x - x0) / ((x1 - x0) or 1) * (W - L - R)
    sy = lambda y: T + (y1 - y) / ((y1 - y0) or 1) * (H - T - B)

    grid, ylabels = [], []
    for i in range(5):
        gy = y0 + (y1 - y0) * i / 4
        py = sy(gy)
        grid.append(f'<line x1="{L}" y1="{py:.1f}" x2="{W - R}" y2="{py:.1f}" class="grid"/>')
        ylabels.append(f'<text x="{L - 8}" y="{py + 4:.1f}" class="ax" text-anchor="end">{gy:,.0f}</text>')
    base_y = sy(ys[0])
    base = (f'<line x1="{L}" y1="{base_y:.1f}" x2="{W - R}" y2="{base_y:.1f}" class="zero"/>'
            f'<text x="{W - R - 4}" y="{base_y - 5:.1f}" class="ax" text-anchor="end">起 {ys[0]:,.2f}</text>')

    xlabels = _time_xlabels(time_axis, xs_raw, [ts for ts, _ in series], x0, x1, sx, H)

    pts = [(sx(x), sy(v)) for x, v in zip(xs_raw, ys)]
    path = "M" + " L".join(f"{x:.1f},{y:.1f}" for x, y in pts)
    floor_y = sy(y0)
    area = path + f" L{pts[-1][0]:.1f},{floor_y:.1f} L{pts[0][0]:.1f},{floor_y:.1f} Z"
    dots = "".join(
        f'<circle cx="{x:.1f}" cy="{y:.1f}" r="3" fill="{color}" fill-opacity="0">'
        f'<title>{ts[:16].replace("T", " ")}\n權益 {v:,.2f}（相對起始 {fmt(v - ys[0])}）</title></circle>'
        for (x, y), (ts, v) in zip(pts, series))
    final = (f'<text x="{pts[-1][0] - 6:.1f}" y="{pts[-1][1] - 10:.1f}" class="final" fill="{color}"'
             f' text-anchor="end">{ys[-1]:,.2f}</text>')

    return (f'<svg viewBox="0 0 {W} {H}" role="img" preserveAspectRatio="xMidYMid meet" '
            f'aria-label="{label}資金曲線，{ys[0]:,.2f} 至 {ys[-1]:,.2f}">'
            f'{"".join(grid)}{base}{"".join(ylabels)}{"".join(xlabels)}'
            f'<path d="{area}" fill="{color}" fill-opacity="0.16"/>'
            f'<path d="{path}" fill="none" stroke="{color}" stroke-width="2.5" '
            f'stroke-linejoin="round" stroke-linecap="round"/>'
            f'{dots}{final}</svg>')


def bar_chart_html(rows):
    if not rows:
        return '<p class="note">尚無資料。</p>'
    mx = max(abs(r["net"]) for r in rows) or 1.0
    items = []
    for r in rows:
        pct = abs(r["net"]) / mx * 100
        side = cls(r["net"])
        bar = f'<span class="bar {side}" style="width:{pct:.1f}%"></span>'
        items.append(
            f'<div class="bar-row">'
            f'<span class="bar-lane" title="{r["lane"]}">{r["lane"]}</span>'
            f'<span class="bar-track">'
            f'<span class="bar-half l">{bar if side == "neg" else ""}</span>'
            f'<span class="bar-half r">{bar if side == "pos" else ""}</span>'
            f'</span>'
            f'<span class="bar-val {side}">{fmt(r["net"])}</span>'
            f'</div>')
    return ('<div class="bars" role="img" aria-label="各 lane 淨損益比較長條圖">'
            + "".join(items) + "</div>")


def stats_table_html(rows, total, table_id):
    cols = [("lane", "Lane", "s"), ("start", "開跑日", "s"), ("n", "筆數", "n"),
            ("w", "W", "n"), ("l", "L", "n"), ("wr", "WR%", "n"),
            ("realized", "Realized", "n"), ("fund", "Fund", "n"),
            ("net", "Net", "n"), ("mdd", "MaxDD", "n")]
    head = "".join(
        f'<th data-key="{k}" data-type="{t}" tabindex="0" role="button" '
        f'aria-sort="none">{lbl}<span class="arrow" aria-hidden="true"></span></th>'
        for k, lbl, t in cols)
    body = []
    for r in rows:
        body.append(
            f'<tr><td class="lane">{r["lane"]}</td><td>{r["start"]}</td>'
            f'<td data-v="{r["n"]}">{r["n"]}</td><td data-v="{r["w"]}">{r["w"]}</td>'
            f'<td data-v="{r["l"]}">{r["l"]}</td><td data-v="{r["wr"]:.4f}">{r["wr"]:.0f}%</td>'
            f'<td data-v="{r["realized"]:.4f}" class="{cls(r["realized"])}">{fmt(r["realized"])}</td>'
            f'<td data-v="{r["fund"]:.4f}">{fmt(r["fund"])}</td>'
            f'<td data-v="{r["net"]:.4f}" class="{cls(r["net"])}">{fmt(r["net"])}</td>'
            f'<td data-v="{r["mdd"]:.4f}">{r["mdd"]:,.1f}</td></tr>')
    foot = (f'<tr class="total"><td>TOTAL</td><td></td><td>{total["n"]}</td>'
            f'<td>{total["w"]}</td><td>{total["l"]}</td><td>{total["wr"]:.0f}%</td>'
            f'<td class="{cls(total["realized"])}">{fmt(total["realized"])}</td>'
            f'<td>{fmt(total["fund"])}</td>'
            f'<td class="{cls(total["net"])}">{fmt(total["net"])}</td>'
            f'<td>{total["mdd"]:,.1f}</td></tr>')
    return (f'<div class="table-wrap"><table class="sortable" id="{table_id}">'
            f'<thead><tr>{head}</tr></thead><tbody>{"".join(body)}</tbody>'
            f'<tfoot>{foot}</tfoot></table></div>')


def summary_cards_html(total, extras):
    cards = [
        ("淨損益 Net", fmt(total["net"]), cls(total["net"])),
        ("Realized（純 pnl）", fmt(total["realized"]), cls(total["realized"])),
        ("交易筆數", f'{total["n"]}', ""),
        ("勝率（pnl&gt;0）", f'{total["wr"]:.0f}% <span class="wl">{total["w"]}W/{total["l"]}L</span>', ""),
        ("MaxDD（時間序）", f'{total["mdd"]:,.1f}', "neg" if total["mdd"] > 0 else ""),
    ] + extras
    return '<div class="cards">' + "".join(
        f'<div class="card"><div class="card-label">{label}</div>'
        f'<div class="card-value {c}">{value}</div></div>'
        for label, value, c in cards) + "</div>"


CSS = """
:root{
  --bg:#0F172A; --fg:#F8FAFC; --muted:#272F42; --border:#334155;
  --primary:#F59E0B; --accent:#8B5CF6; --pos:#10B981; --neg:#EF4444;
  --fg-dim:#94A3B8;
  --font-data:'Fira Code',Consolas,'Courier New',monospace;
  --font-ui:'Fira Sans','Microsoft JhengHei','Segoe UI',sans-serif;
}
*{box-sizing:border-box}
body{margin:0;background:var(--bg);color:var(--fg);font-family:var(--font-ui);
  font-size:16px;line-height:1.5;padding:16px}
.wrap{max-width:1160px;margin:0 auto}
header.page{display:flex;flex-wrap:wrap;align-items:baseline;gap:8px 16px;margin:8px 0 4px}
h1{font-size:22px;margin:0;font-weight:600}
.gen-ts{color:var(--fg-dim);font-size:13px}
.chips{display:flex;flex-wrap:wrap;gap:8px;margin:10px 0 24px}
.chip{border:1px solid var(--border);border-radius:999px;padding:4px 12px;
  font-size:13px;color:var(--fg-dim);background:var(--muted)}
.chip b{color:var(--fg);font-weight:500}
.chip.ok b{color:var(--pos)} .chip.bad b{color:var(--neg)}
section{margin:0 0 40px}
h2{font-size:17px;font-weight:600;margin:0 0 4px;display:flex;align-items:center;gap:8px}
h2 .dot{width:10px;height:10px;border-radius:50%;display:inline-block}
.sub{color:var(--fg-dim);font-size:13px;margin:0 0 14px}
.cards{display:grid;grid-template-columns:repeat(auto-fit,minmax(150px,1fr));gap:10px;margin:0 0 18px}
.card{background:var(--muted);border:1px solid var(--border);border-radius:10px;padding:10px 14px}
.card-label{font-size:12px;color:var(--fg-dim)}
.card-value{font-family:var(--font-data);font-size:19px;font-weight:600;
  font-variant-numeric:tabular-nums;margin-top:2px;overflow-wrap:anywhere}
.card-value .wl{font-size:13px;font-weight:400;color:var(--fg-dim);white-space:nowrap}
.panel{background:#131C31;border:1px solid var(--border);border-radius:10px;
  padding:14px 14px 8px;margin:0 0 14px}
.panel h3{margin:0 0 8px;font-size:14px;font-weight:500;color:var(--fg-dim)}
svg{width:100%;height:auto;display:block}
svg .grid{stroke:#233047;stroke-width:1}
svg .zero{stroke:#475569;stroke-width:1;stroke-dasharray:4 4}
svg .ax{fill:var(--fg-dim);font-size:12px;font-family:var(--font-data)}
svg .final{font-size:13px;font-weight:700;font-family:var(--font-data)}
svg .final.pos{fill:var(--pos)} svg .final.neg{fill:var(--neg)}
svg circle:hover{fill-opacity:1}
.pos{color:var(--pos)} .neg{color:var(--neg)}
.bars{display:flex;flex-direction:column;gap:4px}
.bar-row{display:flex;align-items:center;gap:8px;min-height:24px}
.bar-lane{flex:0 0 220px;font-family:var(--font-data);font-size:12px;
  overflow:hidden;text-overflow:ellipsis;white-space:nowrap;color:var(--fg-dim)}
.bar-track{flex:1;display:flex;height:14px;border-radius:3px;overflow:hidden;
  background:rgba(51,65,85,.35);position:relative}
.bar-track::after{content:'';position:absolute;left:50%;top:0;bottom:0;width:1px;background:#475569}
.bar-half{flex:1;display:flex;position:relative}
.bar-half.l{justify-content:flex-end}
.bar{display:block;height:100%;border-radius:2px;transition:width .25s ease-out}
.bar.pos{background:var(--pos)} .bar.neg{background:var(--neg)}
.bar-val{flex:0 0 92px;text-align:right;font-family:var(--font-data);font-size:12px;
  font-variant-numeric:tabular-nums}
.table-wrap{overflow-x:auto;border:1px solid var(--border);border-radius:10px}
table{border-collapse:collapse;width:100%;font-size:13px;min-width:840px}
th,td{padding:7px 10px;text-align:right;font-family:var(--font-data);
  font-variant-numeric:tabular-nums;white-space:nowrap}
th:first-child,td:first-child,th:nth-child(2),td:nth-child(2){text-align:left}
td.lane{font-size:12px}
thead th{background:var(--muted);color:var(--fg-dim);font-family:var(--font-ui);
  font-weight:500;cursor:pointer;user-select:none;position:sticky;top:0}
thead th:hover,thead th:focus-visible{color:var(--fg)}
thead th:focus-visible{outline:3px solid var(--primary);outline-offset:-3px}
thead th .arrow::after{content:'';display:inline-block;width:0;height:0;margin-left:6px;
  vertical-align:middle;border-left:4px solid transparent;border-right:4px solid transparent}
thead th[aria-sort="descending"] .arrow::after{border-top:5px solid var(--primary)}
thead th[aria-sort="ascending"] .arrow::after{border-bottom:5px solid var(--primary)}
tbody tr{border-top:1px solid #1E293B}
tbody tr:hover{background:rgba(245,158,11,.06)}
tfoot .total td{border-top:2px solid var(--border);font-weight:700;background:var(--muted)}
.note{color:var(--fg-dim);font-size:13px}
footer{color:var(--fg-dim);font-size:12px;margin:32px 0 8px;border-top:1px solid var(--border);padding-top:12px}
@media (max-width:700px){
  body{font-size:15px;padding:12px}
  .bar-lane{flex-basis:120px}
  .bar-val{flex-basis:76px}
}
@media (prefers-reduced-motion:reduce){*{transition:none!important}}
"""

SORT_JS = """
document.querySelectorAll('table.sortable').forEach(function(tbl){
  tbl.querySelectorAll('thead th').forEach(function(th, ci){
    function sortBy(){
      var dir = th.getAttribute('aria-sort') === 'descending' ? 'ascending' : 'descending';
      tbl.querySelectorAll('thead th').forEach(function(o){o.setAttribute('aria-sort','none');});
      th.setAttribute('aria-sort', dir);
      var rows = Array.prototype.slice.call(tbl.tBodies[0].rows);
      var num = th.dataset.type === 'n';
      rows.sort(function(a, b){
        var ta = a.cells[ci], tb = b.cells[ci], va, vb;
        if(num){ va = parseFloat(ta.dataset.v || ta.textContent) || 0;
                 vb = parseFloat(tb.dataset.v || tb.textContent) || 0; }
        else { va = ta.textContent.trim(); vb = tb.textContent.trim();
               return dir === 'descending' ? vb.localeCompare(va) : va.localeCompare(vb); }
        return dir === 'descending' ? vb - va : va - vb;
      });
      rows.forEach(function(r){ tbl.tBodies[0].appendChild(r); });
    }
    th.addEventListener('click', sortBy);
    th.addEventListener('keydown', function(e){
      if(e.key === 'Enter' || e.key === ' '){ e.preventDefault(); sortBy(); }
    });
  });
});
"""


REFRESH_JS = """
(function(){
  var STAMP = __STAMP__;
  setInterval(function(){
    fetch('/api/stamp', {cache: 'no-store'})
      .then(function(r){ return r.json(); })
      .then(function(j){ if (j.stamp !== STAMP) location.reload(); })
      .catch(function(){});   // 服務暫時斷線就下一輪再試
  }, 15000);
})();
"""


def equity_panel_html(series, color, title, caveat):
    if len(series) < 2:
        return ""
    chg = series[-1][1] - series[0][1]
    return (f'<div class="panel"><h3>資金曲線（帳戶權益）'
            f'　{series[0][1]:,.2f} → {series[-1][1]:,.2f}（{fmt(chg)}）'
            f'{"　·　" + caveat if caveat else ""}</h3>'
            f'{equity_chart_svg(series, color, title)}</div>')


def build_section(key, title, color, note, trades, hb_extras, equity_html=""):
    rows, total = lane_stats(trades)
    if not trades:
        return (f'<section id="{key}"><h2><span class="dot" style="background:{color}"></span>'
                f'{title}</h2><p class="note">讀不到資料。</p></section>')
    period = f'{trades[0]["ts"][:10]} ~ {trades[-1]["ts"][:10]}'
    return f"""
<section id="{key}">
  <h2><span class="dot" style="background:{color}"></span>{title}</h2>
  <p class="sub">{period}　·　{note}</p>
  {summary_cards_html(total, hb_extras)}
  {equity_html}
  <div class="panel"><h3>累積淨損益（含 funding，游標懸停看逐筆）</h3>
    {line_chart_svg(trades, color, title)}</div>
  <div class="panel"><h3>各 lane 淨損益</h3>{bar_chart_html(rows)}</div>
  <div class="panel"><h3>明細（點欄位標題排序）</h3>{stats_table_html(rows, total, f"tbl-{key}")}</div>
</section>"""


def log_stamp():
    def m(p):
        try:
            return f"{os.path.getmtime(p):.0f}"
        except OSError:
            return "0"
    hb = load_heartbeat()
    lanes = ",".join(hb["lanes"]) if hb else ""
    return f"{m(PAPER_LOG)}-{m(LIVE_LOG)}-{lanes}"


def build_html(serve=False):
    hb = load_heartbeat()
    active = set(hb["lanes"]) if hb and hb["lanes"] else None

    live_trades = collect_closes(LIVE_LOG, active)
    paper_trades = collect_closes(PAPER_LOG)

    chips = []
    if hb:
        ks = ('<span class="chip bad">Kill switch <b>已觸發</b></span>' if hb["kill"]
              else '<span class="chip ok">Kill switch <b>正常</b></span>')
        chips.append(ks)
        chips.append(f'<span class="chip">Live equity <b>{hb["equity"]}</b></span>')
        chips.append(f'<span class="chip">啟用 lane <b>{len(hb["lanes"])}</b> 條</span>')
        chips.append(f'<span class="chip">心跳 <b>{hb["ts"][:16].replace("T", " ")}</b></span>')
    else:
        chips.append('<span class="chip bad">讀不到 heartbeat <b>—</b></span>')

    live_note = (f'只算啟用中 {len(active)} 條 lane（{", ".join(sorted(active))}）'
                 if active else "讀不到 heartbeat，列全部歷史 lane")
    live_eq = equity_panel_html(collect_equity(LIVE_LOG), "#8B5CF6", "LIVE 實盤",
                                "全帳戶所有歷史 lane，含入金/出金，非純交易損益")
    paper_eq = equity_panel_html(collect_equity(PAPER_LOG), "#F59E0B", "PAPER 模擬",
                                 "模擬帳戶")
    live_html = build_section("live", "LIVE 實盤", "#8B5CF6",
                              live_note + "　·　實際成交 pnl", live_trades, [],
                              equity_html=live_eq)
    paper_html = build_section("paper", "PAPER 模擬", "#F59E0B",
                               "全部 lane　·　pnl_est 估計值", paper_trades, [],
                               equity_html=paper_eq)

    now = datetime.now().strftime("%Y-%m-%d %H:%M")
    if serve:
        ts_line = f'更新於 <b id="upd-ts">{now}</b>　·　log 一有新平倉自動刷新'
        refresh_js = REFRESH_JS.replace("__STAMP__", json.dumps(log_stamp()))
    else:
        ts_line = f"產生於 {now}（重跑 run_pnl_dashboard.bat 更新）"
        refresh_js = ""
    return f"""<!DOCTYPE html>
<html lang="zh-Hant"><head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>損益 Dashboard</title>
<link rel="preconnect" href="https://fonts.googleapis.com">
<link href="https://fonts.googleapis.com/css2?family=Fira+Code:wght@400;600;700&family=Fira+Sans:wght@400;500;600&display=swap" rel="stylesheet">
<style>{CSS}</style>
</head><body><div class="wrap">
<header class="page"><h1>損益 Dashboard</h1>
  <span class="gen-ts">{ts_line}</span></header>
<div class="chips">{"".join(chips)}</div>
{live_html}
{paper_html}
<footer>記法對齊 bot scoreboard：W = pnl&gt;0；Realized = 純 pnl；Net = Realized + Funding；
MaxDD = 淨值序列峰谷回撤（TOTAL 用全體時間序）。paper 為 pnl_est 估計值。</footer>
</div><script>{SORT_JS}{refresh_js}</script></body></html>"""


def main():
    no_open = "--no-open" in sys.argv
    html_doc = build_html()

    _atomic_write_text(OUT_PATH, html_doc)
    print(f"[完成] {OUT_PATH}")

    if not no_open:
        os.startfile(OUT_PATH)


if __name__ == "__main__":
    main()
