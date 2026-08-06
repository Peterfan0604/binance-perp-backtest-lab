
import configparser
import json
import os
import sys
import time
from datetime import datetime, timezone

import discord
from discord import app_commands

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CONFIG_INI = os.path.join(ROOT, "config.ini")
LOG_DIR = os.path.join(ROOT, "logs")
CMD_PATH = os.path.join(LOG_DIR, "bot_cmd.json")

EQUITY_FRESH_S = 180.0
HEARTBEAT_STALE_S = 300.0


def load_config():
    cp = configparser.ConfigParser()
    cp.read(CONFIG_INI, encoding="utf-8")
    s = cp["discord_bot"] if cp.has_section("discord_bot") else {}
    bot_token = s.get("bot_token", "").strip()
    try:
        channel_id = int(s.get("command_channel_id", "0").strip())
    except ValueError:
        channel_id = 0
    raw_users = s.get("allowed_user_ids", "").strip()
    allowed_users = set()
    for uid in raw_users.split(","):
        uid = uid.strip()
        if uid.isdigit():
            allowed_users.add(int(uid))
    mode = s.get("mode", "real").strip()
    return bot_token, channel_id, allowed_users, mode


def read_heartbeat(mode):
    path = os.path.join(LOG_DIR, f"live_{mode}_heartbeat.json")
    try:
        with open(path, encoding="utf-8") as f:
            return json.load(f)
    except FileNotFoundError:
        return None
    except Exception as e:
        return {"_err": str(e)}


def write_cmd(cmd, username):
    os.makedirs(LOG_DIR, exist_ok=True)
    obj = {"cmd": cmd, "ts": time.time(), "user": username}
    tmp = CMD_PATH + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False)
    os.replace(tmp, CMD_PATH)


def age_s(iso_ts, now=None):
    if not iso_ts or not isinstance(iso_ts, str):
        return None
    try:
        t = datetime.fromisoformat(iso_ts)
        if t.tzinfo is None:
            t = t.replace(tzinfo=timezone.utc)
        return (now or datetime.now(timezone.utc)) - t
    except Exception:
        return None


def _secs(iso_ts, now=None):
    d = age_s(iso_ts, now)
    return None if d is None else d.total_seconds()


def fmt_ago(sec):
    if sec is None:
        return "時間不明"
    sec = int(max(0, sec))
    if sec < 60:
        return f"{sec} 秒前"
    if sec < 3600:
        return f"{sec // 60} 分 {sec % 60} 秒前"
    if sec < 86400:
        return f"{sec // 3600} 小時 {(sec % 3600) // 60} 分前"
    return f"{sec // 86400} 天 {(sec % 86400) // 3600} 小時前"


def format_equity(hb, now=None):
    eq = hb.get("equity")
    eq_txt = f"{eq:.2f}" if isinstance(eq, (int, float)) else str(eq if eq is not None else "?")
    src = hb.get("equity_src")
    sec = _secs(hb.get("equity_ts"), now)
    if src == "paper_sim":
        note = "paper 模擬帳，非交易所讀值"
    elif src == "estimate":
        note = f"⚠️ 推估值：當時讀不到交易所，以上次權益＋該筆損益推算 · {fmt_ago(sec)}"
    elif src == "api" and sec is not None and sec <= EQUITY_FRESH_S:
        note = f"即時 · {fmt_ago(sec)}讀到"
    elif src == "api":
        note = f"⚠️ 非即時 · 最後讀到於 {fmt_ago(sec)}"
    else:
        note = "⚠️ 來源不明：bot 未回報 equity_ts／equity_src（舊版 heartbeat，或開機後從未成功讀到權益）"
    return f"💰 Equity: **{eq_txt} USDT**（{note}）"


def format_status(hb, now=None):
    if hb is None:
        return "❓ Heartbeat 檔不存在（live_trader 可能尚未啟動）"
    if "_err" in hb:
        return f"⚠️ 讀取 heartbeat 失敗：{hb['_err']}"
    ts = hb.get("ts", "?")[:19].replace("T", " ")
    equity = hb.get("equity", "?")
    mode = hb.get("mode", "?")
    open_lanes = hb.get("open", [])
    n_open = len(open_lanes)
    ks = "🔴 TRIPPED" if hb.get("kill_switch_tripped") else "🟢 OK"
    bot_ks = "🔴 TRIPPED" if hb.get("bot_kill_switch_tripped") else "🟢 OK"

    bot_pnl = hb.get("bot_day_pnl_usdt")
    day_start = hb.get("day_start_equity")
    if bot_pnl is not None:
        bot_limit = hb.get("bot_day_limit_usdt")
        limit_str = f" / 上限 {bot_limit:.2f}" if bot_limit is not None else ""
        pnl_str = f"{bot_pnl:+.4f} USDT{limit_str}"
    elif day_start and isinstance(equity, (int, float)) and day_start > 0:
        pct = (equity - day_start) / day_start * 100
        pnl_str = f"{pct:+.2f}%"
    else:
        pnl_str = "N/A"

    sb = hb.get("scoreboard", {})
    total_realized = sum(v.get("realized", 0) for v in sb.values())
    total_closed = sum(v.get("closed", 0) for v in sb.values())
    total_wins = sum(v.get("wins", 0) for v in sb.values())
    total_pending = sum(v.get("pending", 0) for v in sb.values())
    total_unknown = sum(v.get("unknown", 0) for v in sb.values())
    win_rate = total_wins / total_closed if total_closed else 0

    hb_sec = _secs(hb.get("ts"), now)
    lines = [
        f"📊 **live_trader** [{mode}] @ {ts} UTC（{fmt_ago(hb_sec)}）",
        format_equity(hb, now),
        f"📅 今日 Bot P&L: {pnl_str}",
        f"📈 持倉 lanes: **{n_open}** / 總平倉: {total_closed} 次  勝率: {win_rate:.1%}  Realized: {total_realized:+.2f} USDT",
        f"🛡️ Kill-switch: {ks}  |  Bot KS: {bot_ks}",
    ]
    if hb_sec is None or hb_sec > HEARTBEAT_STALE_S:
        lines.insert(1, f"⚠️ **heartbeat 已 {fmt_ago(hb_sec)}未更新** — live_trader 可能已停止；"
                        "以下數字都是那個時間點的舊資料。")
    if total_pending or total_unknown:
        lines.append(f"🧾 待對帳: {total_pending} 筆  |  永久未知: {total_unknown} 筆"
                     f"(未計入勝率/Realized——算不出來就不假裝知道)")
    if open_lanes:
        lines.append(f"🔓 開倉: {', '.join(open_lanes[:8])}{'…' if n_open > 8 else ''}")
    return "\n".join(lines)


def main():
    bot_token, channel_id, allowed_users, mode = load_config()

    if not bot_token or bot_token == "YOUR_BOT_TOKEN_HERE":
        print("[discord_bot] ❌ 請先在 config.ini [discord_bot] 填入 bot_token")
        sys.exit(1)
    if channel_id == 0:
        print("[discord_bot] ⚠️  command_channel_id = 0，指令功能停用")
        sys.exit(1)
    if not allowed_users:
        print("[discord_bot] ⚠️  allowed_user_ids 為空，沒有人能發指令")
        sys.exit(1)

    intents = discord.Intents.default()
    client = discord.Client(intents=intents)
    tree = app_commands.CommandTree(client)

    def _guard(interaction: discord.Interaction) -> bool:
        return (interaction.channel_id == channel_id and
                interaction.user.id in allowed_users)

    @client.event
    async def on_ready():
        print(f"[discord_bot] ✅ 已登入：{client.user} (channel={channel_id}, mode={mode})")
        print(f"[discord_bot] allowed_users={allowed_users}")
        ch = client.get_channel(channel_id)
        guild = ch.guild if ch else None
        try:
            if guild:
                tree.copy_global_to(guild=guild)
                synced = await tree.sync(guild=guild)
                print(f"[discord_bot] 同步 {len(synced)} 個斜線指令 → guild {guild.id}（即時生效）")
            else:
                synced = await tree.sync()
                print(f"[discord_bot] 同步 {len(synced)} 個斜線指令 → global（最長 1 小時生效）")
        except Exception as e:
            print(f"[discord_bot] ⚠️ 斜線指令同步失敗：{e}")

    @tree.command(name="status", description="回報 live_trader 目前狀態（權益、P&L、持倉、kill-switch）")
    async def cmd_status(interaction: discord.Interaction):
        print(f"[discord_bot] /status from ch={interaction.channel_id} user={interaction.user.id}")
        if not _guard(interaction):
            print(f"[discord_bot] guard BLOCKED (allowed_ch={channel_id}, allowed_users={allowed_users})")
            await interaction.response.send_message("❌ 無權限", ephemeral=True)
            return
        hb = read_heartbeat(mode)
        await interaction.response.send_message(format_status(hb))

    @tree.command(name="pause", description="要求 live_trader 暫停新進場（下個 tick 生效）")
    async def cmd_pause(interaction: discord.Interaction):
        print(f"[discord_bot] /pause from ch={interaction.channel_id} user={interaction.user.id}")
        if not _guard(interaction):
            await interaction.response.send_message("❌ 無權限", ephemeral=True)
            return
        username = str(interaction.user)
        try:
            write_cmd("pause", username)
            await interaction.response.send_message("⏸ 指令已送出（**pause**），live_trader 下個 tick 生效。")
        except Exception as e:
            await interaction.response.send_message(f"❌ 寫入失敗：{e}")

    @tree.command(name="resume", description="要求 live_trader 恢復進場（下個 tick 生效）")
    async def cmd_resume(interaction: discord.Interaction):
        print(f"[discord_bot] /resume from ch={interaction.channel_id} user={interaction.user.id}")
        if not _guard(interaction):
            await interaction.response.send_message("❌ 無權限", ephemeral=True)
            return
        username = str(interaction.user)
        try:
            write_cmd("resume", username)
            await interaction.response.send_message("▶️ 指令已送出（**resume**），live_trader 下個 tick 生效。")
        except Exception as e:
            await interaction.response.send_message(f"❌ 寫入失敗：{e}")

    client.run(bot_token)


if __name__ == "__main__":
    main()
