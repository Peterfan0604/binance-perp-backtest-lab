from __future__ import annotations

import argparse
import json
import os
from datetime import datetime
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from typing import Any, Dict, List

ROOT = Path(__file__).resolve().parents[1]


def read_jsonl_tail(path: Path, n: int = 200) -> List[Dict[str, Any]]:
    if not path.exists():
        return []
    try:
        lines = path.read_text(encoding="utf-8", errors="ignore").splitlines()[-n:]
        out = []
        for line in lines:
            try:
                out.append(json.loads(line))
            except Exception:
                pass
        return out
    except Exception:
        return []


def latest_file(log_dir: Path, prefix: str) -> Path | None:
    files = sorted(log_dir.glob(f"{prefix}_*.txt"))
    return files[-1] if files else None


def fmt(x, digits=2):
    if x is None:
        return "-"
    if isinstance(x, float):
        return f"{x:.{digits}f}"
    return str(x)


def render(log_dir: Path) -> str:
    hb_path = log_dir / "heartbeat.txt"
    hb = {}
    if hb_path.exists():
        try:
            hb = json.loads(hb_path.read_text(encoding="utf-8"))
        except Exception:
            hb = {}
    trades_path = latest_file(log_dir, "trades")
    events_path = latest_file(log_dir, "events")
    trades = read_jsonl_tail(trades_path, 100) if trades_path else []
    events = read_jsonl_tail(events_path, 100) if events_path else []

    rows = ""
    for s in hb.get("strategies", []):
        pnl = s.get("total_pnl") or 0.0
        cls = "pos" if pnl >= 0 else "neg"
        rows += f"""
        <tr>
          <td>{s.get('strategy')}</td><td>{s.get('phase')}</td>
          <td>{fmt(s.get('signals'),0)}</td><td>{fmt(s.get('fills'),0)}</td>
          <td>{fmt(s.get('closed_trades'),0)}</td><td>{fmt(s.get('wins'),0)}</td>
          <td>{fmt((s.get('win_rate') or 0)*100,1)}%</td>
          <td>{fmt((s.get('fill_rate') or 0)*100,1)}%</td>
          <td>{fmt(s.get('ev_per_trade'),2)}</td>
          <td class='{cls}'>{fmt(s.get('realized_pnl'),2)}</td>
          <td class='{cls}'>{fmt(s.get('unrealized_pnl'),2)}</td>
          <td class='{cls}'>{fmt(s.get('total_pnl'),2)}</td>
          <td>{'YES' if s.get('open_position') else '-'}</td>
          <td>{'YES' if s.get('open_order') else '-'}</td>
        </tr>"""

    trade_rows = ""
    for t in reversed(trades[-20:]):
        pnl = float(t.get("pnl", 0) or 0)
        cls = "pos" if pnl >= 0 else "neg"
        trade_rows += f"""
        <tr><td>{t.get('ts')}</td><td>{t.get('strategy')}</td><td>{t.get('exit_reason')}</td>
        <td>{fmt(t.get('entry_price'),2)}</td><td>{fmt(t.get('exit_price'),2)}</td>
        <td class='{cls}'>{fmt(t.get('pnl'),2)}</td><td class='{cls}'>{fmt(t.get('cumulative_pnl'),2)}</td></tr>"""

    event_rows = ""
    for e in reversed(events[-25:]):
        event_rows += f"<tr><td>{e.get('ts')}</td><td>{e.get('event_type')}</td><td>{e.get('strategy','')}</td><td><code>{json.dumps(e, ensure_ascii=False)[:300]}</code></td></tr>"

    return f"""<!doctype html><html><head><meta charset='utf-8'><meta http-equiv='refresh' content='3'>
    <title>AVMR Paper Trading Dashboard</title>
    <style>
    body {{ font-family: Segoe UI, Arial, sans-serif; background:#0f172a; color:#e5e7eb; margin:24px; }}
    h1,h2 {{ margin-bottom:8px; }} .cards {{ display:grid; grid-template-columns:repeat(4,1fr); gap:12px; }}
    .card {{ background:#1e293b; padding:16px; border-radius:14px; box-shadow:0 4px 16px #0005; }}
    table {{ border-collapse:collapse; width:100%; background:#111827; margin-top:12px; border-radius:12px; overflow:hidden; }}
    th,td {{ padding:9px 10px; border-bottom:1px solid #374151; font-size:14px; }}
    th {{ background:#334155; text-align:left; }} .pos {{ color:#86efac; font-weight:700; }} .neg {{ color:#fca5a5; font-weight:700; }}
    code {{ color:#c4b5fd; white-space:nowrap; }} .small {{ color:#94a3b8; font-size:13px; }}
    </style></head><body>
    <h1>AVMR Paper Trading Dashboard</h1>
    <div class='small'>Auto-refresh 3s · Log dir: {log_dir} · Last heartbeat: {hb.get('ts','-')}</div>
    <div class='cards'>
      <div class='card'><div class='small'>Symbol</div><h2>{hb.get('symbol','-')}</h2></div>
      <div class='card'><div class='small'>Bid / Ask</div><h2>{fmt(hb.get('bid'),2)} / {fmt(hb.get('ask'),2)}</h2></div>
      <div class='card'><div class='small'>Z / RSI</div><h2>{fmt(hb.get('last_zscore'),2)} / {fmt(hb.get('last_rsi'),1)}</h2></div>
      <div class='card'><div class='small'>ADX</div><h2>{fmt(hb.get('last_adx'),1)}</h2></div>
    </div>
    <h2>Strategy Status</h2>
    <table><tr><th>Strategy</th><th>Phase</th><th>Signals</th><th>Fills</th><th>Closed</th><th>Wins</th><th>Win Rate</th><th>Fill Rate</th><th>EV/Trade</th><th>Realized</th><th>Unrealized</th><th>Total PnL</th><th>Position</th><th>Order</th></tr>{rows}</table>
    <h2>Recent Trades</h2><table><tr><th>Time</th><th>Strategy</th><th>Exit</th><th>Entry</th><th>Exit Px</th><th>PnL</th><th>Cum PnL</th></tr>{trade_rows}</table>
    <h2>Recent Events</h2><table><tr><th>Time</th><th>Event</th><th>Strategy</th><th>Payload</th></tr>{event_rows}</table>
    </body></html>"""


class Handler(BaseHTTPRequestHandler):
    log_dir: Path = ROOT / "logs"
    def do_GET(self):
        html = render(self.log_dir).encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Content-Length", str(len(html)))
        self.end_headers()
        self.wfile.write(html)
    def log_message(self, fmt, *args):
        return


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--log-dir", default=str(ROOT / "logs"))
    ap.add_argument("--port", type=int, default=8765)
    args = ap.parse_args()
    Handler.log_dir = Path(args.log_dir)
    srv = HTTPServer(("127.0.0.1", args.port), Handler)
    print(f"Dashboard: http://127.0.0.1:{args.port}")
    srv.serve_forever()


if __name__ == "__main__":
    main()
