# -*- coding: utf-8 -*-
import argparse, configparser, json, os, sys, time, urllib.request
from datetime import datetime, timezone
try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)


def webhook_url():
    w = os.environ.get("DISCORD_WEBHOOK", "")
    if w:
        return w
    ini = os.path.join(ROOT, "config.ini")
    if os.path.exists(ini):
        try:
            cp = configparser.ConfigParser(); cp.read(ini, encoding="utf-8")
            return cp.get("discord", "webhook", fallback="")
        except Exception:
            pass
    return ""


def push(webhook, content):
    if not webhook:
        print("[watchdog] (no webhook):", content); return
    try:
        req = urllib.request.Request(webhook, data=json.dumps({"content": content}).encode("utf-8"),
                                     headers={"Content-Type": "application/json",
                                              "User-Agent": "Mozilla/5.0 (watchdog)"})
        urllib.request.urlopen(req, timeout=10).read()
    except Exception as e:
        print(f"[watchdog] push failed: {e}")


def hb_age_min(path):
    try:
        hb = json.load(open(path, encoding="utf-8"))
        ts = datetime.fromisoformat(hb["ts"])
        return (datetime.now(timezone.utc) - ts).total_seconds() / 60.0, None
    except FileNotFoundError:
        return None, "heartbeat 檔不存在(bot 未啟動?)"
    except Exception as e:
        return None, f"heartbeat 解析失敗:{type(e).__name__}"


def killswitch_state(path):
    try:
        hb = json.load(open(path, encoding="utf-8"))
    except Exception:
        return None, None
    if "kill_switch_tripped" not in hb:
        return None, None
    return bool(hb.get("kill_switch_tripped")), hb.get("day_pnl_pct")


def bot_killswitch_state(path):
    try:
        hb = json.load(open(path, encoding="utf-8"))
    except Exception:
        return None, None
    if hb.get("bot_day_pnl_usdt") is None:
        return None, None
    return bool(hb.get("bot_kill_switch_tripped")), hb.get("bot_day_pnl_usdt")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", default="real")
    ap.add_argument("--account", default="",
                    help="多帳戶(2026-08-02):追加帳戶的 tag(如 sub2)→ 盯 live_<mode>_<tag>_heartbeat.json;"
                         "空(預設)=第一/唯一帳戶的舊檔名。每個帳戶各開一個 watchdog 實例。")
    ap.add_argument("--stale-min", type=float, default=5.0)
    ap.add_argument("--interval", type=int, default=60)
    ap.add_argument("--once", action="store_true")
    a = ap.parse_args()
    _seg = f"_{a.account}" if a.account else ""
    path = os.path.join(ROOT, "logs", f"live_{a.mode}{_seg}_heartbeat.json")
    wh = webhook_url()
    tag = f"[{a.account}]" if a.account else ""
    alerted = False
    ks_alerted = False
    bks_alerted = False
    while True:
        age, err = hb_age_min(path)
        if err:
            print(f"[watchdog]{tag} {err}")
            if not alerted:
                push(wh, f"🐶 watchdog{tag}:{err}"); alerted = True
        elif age > a.stale_min:
            print(f"[watchdog]{tag} STALE {age:.1f}min > {a.stale_min}")
            if not alerted:
                push(wh, f"🐶 watchdog{tag}:live_trader 心跳已 {age:.1f} 分鐘未更新(閾值 {a.stale_min})——請檢查行程/網路"); alerted = True
        else:
            if alerted:
                push(wh, f"🐶 watchdog{tag}:心跳恢復({age:.1f} 分鐘)")
            alerted = False
            print(f"[watchdog]{tag} OK age={age:.1f}min")

        tripped, day_pnl = killswitch_state(path)
        if tripped is not None:
            if tripped and not ks_alerted:
                push(wh, f"🔴 watchdog{tag}:日虧損斷路器已觸發(day_pnl {day_pnl:+.2f}%)→ bot 停開新倉")
                ks_alerted = True
            elif not tripped and ks_alerted:
                push(wh, f"🟢 watchdog{tag}:斷路器已解除(day_pnl {day_pnl:+.2f}%)")
                ks_alerted = False
            print(f"[watchdog]{tag} kill_switch tripped={tripped} day_pnl={day_pnl}")

        b_tripped, b_pnl = bot_killswitch_state(path)
        if b_tripped is not None:
            if b_tripped and not bks_alerted:
                push(wh, f"🟠 watchdog{tag}:bot 自身日虧損斷路器已觸發({b_pnl:+.2f} USDT)→ 停開新倉")
                bks_alerted = True
            elif not b_tripped and bks_alerted:
                push(wh, f"🟢 watchdog{tag}:bot 自身斷路器已解除({b_pnl:+.2f} USDT)")
                bks_alerted = False
            print(f"[watchdog]{tag} bot_kill_switch tripped={b_tripped} bot_day_pnl={b_pnl}")

        if a.once:
            return 0 if not err and (age is not None and age <= a.stale_min) else 1
        time.sleep(a.interval)


if __name__ == "__main__":
    sys.exit(main())
