# -*- coding: utf-8 -*-
import argparse
import json
import os
import sys
from datetime import datetime, timezone

try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
import pt_guards as G


def _load(path, default=None):
    try:
        return json.load(open(path, encoding="utf-8"))
    except Exception:
        return default


def scan_log(path):
    last_close = (None, None)
    ks, blocked = [], []
    if not os.path.exists(path):
        return last_close, ks, blocked
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                o = json.loads(line)
            except Exception:
                continue
            t = o.get("type")
            if t == "close":
                last_close = (o.get("ts"), o.get("equity"))
            elif t == "kill_switch":
                ks.append(o)
            elif t == "blocked" and o.get("reason") == "kill_switch_daily_loss":
                blocked.append(o)
    return last_close, ks, blocked


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["paper", "real"], default="real")
    ap.add_argument("--quiet", action="store_true")
    args = ap.parse_args()

    log_dir = os.path.join(ROOT, "logs")
    st = _load(os.path.join(log_dir, f"live_{args.mode}_state.json"))
    if not st:
        print(f"[X] 讀不到 logs/live_{args.mode}_state.json")
        return 2
    hb = _load(os.path.join(log_dir, f"live_{args.mode}_heartbeat.json"), {})
    cfg, warns = G.load_guards(os.path.join(HERE, "guards.json"))

    dse, eq = st.get("day_start_equity"), st.get("equity")
    tripped, pnl = G.kill_switch_state(dse, eq, cfg)
    limit = cfg.get("daily_loss_limit_pct")

    if args.quiet:
        print(f"{'TRIPPED' if tripped else 'OK'} day_pnl={pnl:+.2f}% limit=-{limit}% equity={eq}")
        return 1 if tripped else 0

    dk_now = datetime.now(timezone.utc).strftime("%Y-%m-%d")
    day_key = st.get("day_key")
    (lc_ts, lc_eq), ks, blocked = scan_log(os.path.join(log_dir, f"live_{args.mode}_log.jsonl"))

    print(f"=== guards ({args.mode}) ===")
    print(f"  pretrade_risk        = {cfg.get('pretrade_risk')}   (False → 斷路器完全不生效)")
    print(f"  daily_loss_limit_pct = {limit}")
    print(f"  kill_switch_flatten  = {cfg.get('kill_switch_flatten')}   (False → 只擋新倉,既有倉照常管理)")
    for w in warns:
        print(f"  [warn] {w}")

    same_day = (day_key == dk_now)
    print("\n=== 斷路器的三個輸入 ===")
    print(f"  day_key          = {day_key}   (UTC 今日 {dk_now}{'  ✓同日' if same_day else '  ⚠不同日 → 下一輪重設基準'})")
    print(f"  day_start_equity = {dse}")
    print(f"  equity           = {eq}")

    print("\n=== 判定(pt_guards.kill_switch_state,與 bot 同一支函式)===")
    print(f"  day_pnl_pct = {pnl:+.4f}%   門檻 -{limit}%")
    print(f"  tripped     = {tripped}   → {'🔴 已斷路(停開新倉)' if tripped else '🟢 未斷路'}")
    if not tripped and dse:
        print(f"  觸發門檻:equity 跌破 {dse * (1 - float(limit) / 100.0):.4f} USDT")

    print("\n=== ⚠ 取樣新鮮度(斷路器看得到什麼)===")
    print(f"  equity 最後更新於平倉  {lc_ts}  (equity={lc_eq})")
    print(f"  heartbeat 時間         {hb.get('ts')}  (equity={hb.get('equity')})")
    print(f"  equity 取得時刻/來源   {st.get('equity_ts')}  src={st.get('equity_src')}"
          "   (api=真的從交易所讀到 / estimate=讀取失敗時推估 / paper_sim=模擬帳)")
    if cfg.get("live_equity_refresh"):
        print("  live_equity_refresh=ON → 每輪重讀總權益,斷路器為連續監控、heartbeat 顯示的也是當下值。")
    else:
        print("  live_equity_refresh=OFF → st['equity'] 只在『開機』與『lane 平倉』更新")
        print("    → 兩次平倉之間的未實現虧損不會觸發斷路器,heartbeat/Discord 顯示的也是那個舊值。")
    print("  equity = totalMarginBalance,含帳戶上所有部位(**包括你手動開的倉**)的未實現損益。")

    print("\n=== 歷史 ===")
    print(f"  曾斷路次數(kill_switch 事件):{len(ks)}")
    for o in ks[-5:]:
        print(f"    {o.get('ts')}  day={o.get('day')}  day_pnl_pct={o.get('day_pnl_pct')}")
    print(f"  被斷路器擋下的進場:{len(blocked)}")
    for o in blocked[-5:]:
        print(f"    {o.get('ts')}  lane={o.get('lane')}")

    print("\n=== 第二道:bot 自身損益斷路器(策略層)===")
    bd = st.get("bot_day") or {}
    lim, src = G.resolve_bot_daily_limit(cfg, G.effective_bot_base(bd))
    pct_cfg = cfg.get("bot_daily_loss_limit_pct") or 0.0
    usdt_cfg = cfg.get("bot_daily_loss_limit_usdt") or 0.0
    if src == "off":
        print("  兩鍵皆 0(bot_daily_loss_limit_pct / _usdt)→ 停用")
    elif src == "pct_no_base":
        print(f"  bot_daily_loss_limit_pct = {pct_cfg}%,但當日基準權益不可用 → 每輪不判定(bot_ks_no_base)")
        if usdt_cfg:
            print(f"  (殘留 usdt={usdt_cfg} 依 DD-17 被忽略,不會退回)")
    else:
        if src == "pct":
            try:
                _tn = float(bd.get("transfer_net") or 0.0)
            except (TypeError, ValueError):
                _tn = 0.0
            _base_txt = (f"(日始權益 {bd.get('equity_open')} {_tn:+.4f} 當日轉帳)" if _tn
                         else f"日始權益 {bd.get('equity_open')}")
            print(f"  限額 = -{lim:.4f} USDT({pct_cfg}% × {_base_txt}"
                  f",來源={bd.get('equity_open_src')})")
            if usdt_cfg:
                print(f"  (殘留 usdt={usdt_cfg} 依 DD-17 被忽略)")
        else:
            print(f"  限額 = -{lim} USDT(固定;建議改用 bot_daily_loss_limit_pct,隨權益縮放)")
        hb_lim = hb.get("bot_day_limit_usdt")
        if hb_lim is not None and abs(hb_lim - lim) > max(0.01, lim * 0.05):
            print(f"  ⚠ heartbeat 的有效門檻 {hb_lim} 與本工具算出的 {lim:.4f} 不一致(guards 改過未重啟?)")
        b_pnl = hb.get("bot_day_pnl_usdt")
        b_trip = hb.get("bot_kill_switch_tripped")
        print(f"  bot_day = key={bd.get('key')} realized={bd.get('realized')} unreal_open={bd.get('unreal_open')}")
        if b_pnl is None:
            print("  heartbeat 尚無 bot_day_pnl_usdt(bot 未重啟?本輪 mark 讀取失敗未判定?"
                  "或 pct 模式基準不可用 bot_ks_no_base)")
        else:
            print(f"  bot_day_pnl_usdt = {b_pnl:+.4f}   → {'🟠 已斷路' if b_trip else '🟢 未斷路'}")
    sides = hb.get("reserved_sides") or {}
    if sides:
        txt = "; ".join(f"{s}:{'/'.join(v)}" for s, v in sorted(sides.items()))
        print(f"\n  保留(停止進場的 symbol+方向):{txt}")
        print("  (hedge 下對側仍可進場;既有部位照常管理出場)")
    else:
        rs = hb.get("reserved_symbols")
        print(f"\n  保留 symbol(停止進場):{', '.join(rs) if rs else '無'}")

    npos = len([1 for v in st.get("pos", {}).values() if isinstance(v, dict)])
    print(f"  目前持倉 {npos} 檔")
    return 1 if tripped else 0


if __name__ == "__main__":
    sys.exit(main())
