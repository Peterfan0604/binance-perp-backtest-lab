# -*- coding: utf-8 -*-
from t2_sweep import *


def rep(name, fx, rig, why, extra=""):
    b = rig.b1()
    posts = [(round((t - OPEN) / MIN, 2), p.split("/")[-1], k.get("side"), k.get("positionSide")) for t, m, p, k in fx.reqs if m == "POST" and "everage" not in p]
    cl = [t - CLOSE for t, m, p, k in fx.reqs if m == "POST" and p.endswith("/order")]
    print(f"[{name}] end={why[:80]} last={b.get('last_result')} day={'OPEN' if b.get('day') else None} 部位={fx.pos['LONG'][0]}/{fx.pos['SHORT'][0]} 下單={posts} 平倉距收盤ms={cl} cum={b.get('cum_pnl', 0):.4f}/{fx.truth():.4f} {extra}", flush=True)
    rig.done()


def sk(skew, guards, name):
    fx = FX(PATHS["L_close"], now=OPEN - 2 * MIN, end=CLOSE + 12 * MIN, skew=skew)
    p0 = fx.path
    rig = Rig(fx, guards); why = rig.run(); rep(name, fx, rig, why)


sk(2500, {}, "本機快 2.5 秒,clock_check+autofix 開")
sk(-40_000, {}, "本機慢 40 秒,clock_check+autofix 開")
sk(300_000, {}, "本機快 5 分鐘(>60 秒,偏移被拒收),autofix 開")
sk(-300_000, {}, "本機慢 5 分鐘,autofix 開")
sk(-3000, {"clock_check": False, "clock_autofix": False}, "本機慢 3 秒,兩個旗標都關")

for name, g in (("盤中時鐘突然跳 -20 秒,autofix 開", {}), ("盤中時鐘突然跳 -20 秒,autofix 關", {"clock_autofix": False})):
    fx = fresh("L_close"); rig = Rig(fx, g)

    def hook(f, m, p, q):
        f.skew = -20_000 if f.now > OPEN + 380 * MIN else 0
    fx.hook = hook
    why = rig.run(); rep(name, fx, rig, why)

fx = fresh("L_close"); rig = Rig(fx); rig.install()
oi = rig.install


def inst():
    oi(); base = lt.discord_push
    lt.discord_push = lambda wh, m: (fx.advance(10_000), base(wh, m))


rig.install = inst
why = rig.run()
ent = [r["time"] for r in fx.trades][:1]; stop = [t for t, m, p, k in fx.reqs if m == "POST" and p.endswith("algoOrder")][2:3]
rep("Discord 每則卡 10 秒", fx, rig, why, f"成交→停損 {[(s - e) / 1000 for s, e in zip(stop, ent)]} 秒")

fx = FX(PATHS["L_close"], now=OPEN - 2 * MIN, end=OPEN + 30 * MIN); rig = Rig(fx, {"soxl_b1": False}); why = rig.run()
print("[旗標關 + 空 portfolio]", why, "SOXL 相關請求:", sum("positionRisk" in p and k.get("symbol") == S or "lgo" in p or p.endswith("/order") for t, m, p, k in fx.reqs), "state 有 b1:", "b1" in rig.state(),
      "睡眠秒數種類:", sorted({s for t, s in rig.clock.sleeps}), "heartbeat 有 soxl_b1:", "soxl_b1" in json.load(open(os.path.join(rig.dir, "live_real_heartbeat.json"), encoding="utf-8")))
rig.done()
