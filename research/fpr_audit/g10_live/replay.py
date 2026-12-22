# -*- coding: utf-8 -*-
import os, sys, time, types
botdir, tmp, part = os.path.abspath(sys.argv[1]), os.path.abspath(sys.argv[2]), sys.argv[3]
research = os.getcwd()
assert os.path.exists(os.path.join(research, "soxl_lab5.py")), "請在研究倉根目錄執行"
os.environ["QR_RESEARCH_DIR"] = research
sys.path.insert(0, research)
sys.path.insert(0, botdir)
os.makedirs(tmp, exist_ok=True)
try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass
import numpy as np
import pandas as pd
import soxl_lab3 as G
import soxl_lab5 as Z
import soxl_avg as A

t0 = time.time()
X, VIX, Y = G.rd("SOXX"), G.rd("^VIX"), G.rd("SOXL")
LIVE_DAYS = pd.Timedelta(days=A.YF_DAYS)


def live_window(xx):
    return xx[xx.index >= xx.index[-1] - LIVE_DAYS]


def part_a(lo, hi):
    now = pd.Timestamp("2026-12-22 20:00", tz="America/New_York")
    keys, rows = ("target", "a", "b", "sd", "ac", "prev", "c", "vix"), []
    for k in range(lo, hi):
        xx = X.iloc[:k + 1]
        r, m = Z.advice(xx, VIX.close, now), A.advice(xx, VIX.close)
        mw, mm = A.advice(live_window(xx), VIX.close), A.advice(xx.iloc[-(A.MIN_ROWS + 1):], VIX.close)
        rows.append((xx.index[-1].date().isoformat(), r["target"], max(abs(r[q] - m[q]) for q in keys), abs(mw["target"] - r["target"]),
                     abs(mm["target"] - r["target"]), len(live_window(xx))))
    D = pd.DataFrame(rows, columns=["day", "research_target", "same_input", "live_window", "min_window", "live_rows"])
    D.to_csv(os.path.join(tmp, f"replay_a_{lo}_{hi}.csv"), index=False)
    print(f"(a) 第 {lo} ~ {hi - 1} 列({D.day.iloc[0]} ~ {D.day.iloc[-1]},{len(D)} 個交易日):同一份輸入最大差 {D.same_input.max():.3g};"
          f"實盤的資料長度(約 6 年,{D.live_rows.min()} ~ {D.live_rows.max()} 列)對完整歷史最大差 {D.live_window.max():.3g};"
          f"最短允許長度(1,001 列)對完整歷史最大差 {D.min_window.max():.3g}")


def report_a():
    files = sorted(f for f in os.listdir(tmp) if f.startswith("replay_a_") and f.endswith(".csv"))
    D = pd.concat([pd.read_csv(os.path.join(tmp, f)) for f in files]).drop_duplicates("day").sort_values("day")
    v = VIX.close.reindex(X.index).ffill()
    fa, fz = A.indicators(X.high, X.low, X.close, v), Z.indicators(X.high, X.low, X.close, v)
    (a1, b1), (a2, b2) = A.averages(fa), Z.averages(fz)
    s1, s2 = A.stopped(a1, b1, fa.sd, A.autocorr(X.close)), Z.stopped(a2, b2, fz.sd, Z.autocorr(X.close))
    print(f"(a) 逐日截斷比對:{len(D)} 個交易日({D.day.iloc[0]} ~ {D.day.iloc[-1]});模組 advice vs soxl_lab5.advice 同一份輸入最大差 {D.same_input.max():.3g};"
          f"實盤資料長度(約 6 年)對完整歷史最大差 {D.live_window.max():.3g};最短允許長度(1,001 列)最大差 {D.min_window.max():.3g}")
    print(f"(a) 整段歷史一次算({len(X)} 個交易日,{X.index[0].date()} ~ {X.index[-1].date()}):A 平均部位最大差 {np.abs(a1 - a2).max():.3g}、"
          f"B {np.abs(b1 - b2).max():.3g}、目標部位 {np.nanmax(np.abs(s1 - s2)):.3g}")
    print("(a) 判定:", "通過(< 1e-9,至少 750 日)" if len(D) >= 750 and max(D.same_input.max(), D.live_window.max()) < 1e-9 else "不通過")


def tuples(x, cols):
    return [(d.date().isoformat(), *map(float, r)) for d, r in zip(x.index, x[list(cols)].to_numpy())]


SOXX_ROWS, VIX_ROWS, SOXL_ROWS = tuples(X, ("high", "low", "close")), tuples(VIX, ("close", "close", "close")), tuples(Y, ("close", "close", "close"))


def upto(rows, iso, start_iso):
    return [r for r in rows if start_iso <= r[0] <= iso]


def part_b():
    saved = pd.read_csv(os.path.join("research_out", "soxl_lab", "g10_perp_daily.csv"), index_col=0, parse_dates=True)
    d = Z.perp_table()
    now = pd.Timestamp("2026-12-22 20:00", tz="America/New_York")
    print(f"(b) 研究現算的永續逐日表對存檔的 g10_perp_daily.csv:{len(d)} / {len(saved)} 天,target 最大差 {(d.target - saved.target).abs().max():.3g}(存檔精度)")
    out = []
    for day, row in d.iterrows():
        iso, start = day.date().isoformat(), (day - LIVE_DAYS).date().isoformat()
        q = {"SOXX": upto(SOXX_ROWS, iso, start), "^VIX": upto(VIX_ROWS, iso, start), "SOXL": upto(SOXL_ROWS, iso, start)}
        try:
            xx, vv, info = A.frame(q, iso, A.prev_session(day.date())["date"], float(row.p), False)
            v = A.advice(xx, vv)
            r = Z.advice(xx, vv, now)
            out.append((iso, row.target, v["target"], abs(r["target"] - v["target"]), None))
        except A.NotReady as e:
            out.append((iso, row.target, np.nan, np.nan, e.why))
    R = pd.DataFrame(out, columns=["day", "research", "module", "vs_advice", "not_ready"])
    R["diff"] = (R.module - R.research).abs()
    R.to_csv(os.path.join(tmp, "replay_b.csv"), index=False)
    see = X.close.copy()
    see[d.index] = A.est_soxx(X.close.shift(1).reindex(d.index), Y.close.shift(1).reindex(d.index), d.p)
    f = A.indicators(X.high, X.low, X.close, VIX.close.reindex(X.index).ffill(), see)
    f = f[f.index >= G.SEEN[0]]
    a, b = A.averages(f)
    same = (pd.Series((a + A.RATIO * b) * A.scale(f.sd), index=f.index).reindex(d.index) - d.target).abs()
    bad = R[R["diff"] > 1e-9]
    print(f"(b) 永續 {R.day.iloc[0]} ~ {R.day.iloc[-1]}({len(R)} 個交易日),每天餵 15:59:00 的永續價:資料檢查沒過 {int(R.not_ready.notna().sum())} 天"
          + (f"({dict(R.not_ready.value_counts())})" if R.not_ready.notna().any() else ""))
    print(f"(b1) 模組 vs 研究的 soxl_lab5.advice()(同一份輸入:過去用官方收盤、今天用永續推估):最大差 {R.vs_advice.max():.3g}")
    print(f"(b2) 模組的函式照研究永續回測的做法(過去每個永續交易日也用當天的推估值)重算 vs 研究的 target:最大差 {same.max():.3g}")
    print(f"(b3) 模組實盤的做法(每天從頭重算,過去用官方收盤)vs 研究永續回測的 target:最大差 {R['diff'].max():.3g},超過 1e-9 的有 {len(bad)} 天,"
          f"平均絕對差 {R['diff'].mean():.3g}(研究 target 的平均絕對值 {R.research.abs().mean():.3g})")
    if len(bad):
        print("     差異最大的幾天(研究 / 模組):" + "、".join(f"{r.day} {r.research:+.4f}/{r.module:+.4f}" for r in bad.sort_values("diff").tail(5).itertuples()))
    print("(b) 判定:", "函式一致(b1、b2 < 1e-9)" if max(same.max(), R.vs_advice.max()) < 1e-9 else "函式不一致",
          "|b3 不是 0:研究的永續回測讓過去的日子沿用當天的推估值,規格 §1 要的是每天從頭重算(= advice());兩者是不同的定義,不是移植錯誤")


def part_c(fill_at_p, research_target=False):
    src = open(os.path.join(botdir, "test_soxl_avg.py"), encoding="utf-8").read().split("# ============================== 訊號")[0]
    T = types.ModuleType("avg_world")
    T.__file__ = os.path.join(botdir, "test_soxl_avg.py")
    exec(compile(src, "test_soxl_avg.py(假交易所)", "exec"), T.__dict__)
    B, MIN, E0 = T.B, 60_000, 1_000_000.0
    A.advice = T.REAL_ADVICE
    k = pd.read_pickle(os.path.join(G.DIR, "perp_SOXLUSDT_1m.pkl"))
    kt, kc, kh, kl = (k[c].to_numpy() for c in ("open_time", "close", "high", "low"))
    ft, fr = np.loadtxt(os.path.join(G.DIR, "funding_SOXLUSDT.csv"), delimiter=",", skiprows=1, unpack=True)
    d = pd.read_csv(os.path.join("research_out", "soxl_lab", "g10_perp_daily.csv"), index_col=0, parse_dates=True)
    if research_target:
        tgt = Z.perp_table().target
        A.advice = lambda x, vix: {**T.REAL_ADVICE(x, vix), "target": float(tgt[x.index[-1]])}

    def px_at(ms):
        i = np.searchsorted(kt, ms - MIN, "right") - 1
        return float(kc[max(i, 0)])

    class RW(T.World):
        fill_px = None

        def yahoo(self, ticker, p1, p2):
            self.yf_n += 1
            today, start = A.ny_date(self.now).isoformat(), A.ny_date(self.now - A.YF_DAYS * 86_400_000).isoformat()
            rows = upto({"SOXX": SOXX_ROWS, "%5EVIX": VIX_ROWS, "SOXL": SOXL_ROWS}[ticker], today, start)
            ts = [self.now // 1000 if r[0] == today else int(pd.Timestamp(r[0]).timestamp()) + 52200 for r in rows]
            q = {n: [r[j] for r in rows] for n, j in (("open", 3), ("high", 1), ("low", 2), ("close", 3))}
            return {"chart": {"result": [{"meta": {}, "timestamp": ts, "indicators": {"quote": [{**q, "volume": [1] * len(rows)}]}}], "error": None}}

        def _order(self, oid, cid, side, ps, q, frac=1.0):
            px = self.px
            self.px = self.fill_px or px
            try:
                super()._order(oid, cid, side, ps, q, frac)
            finally:
                self.px = px

    days = [B.session(x.date()) for x in pd.date_range(d.index[0], d.index[-1]) if B.session(x.date())]
    w = RW(now=days[0]["close_ms"] - 30 * MIN, px=px_at(days[0]["close_ms"] - 30 * MIN), equity=E0)
    b = T.Bot(w, {"pretrade_risk": False})
    b.ctx.filt = {T.S: (0.01, 0.01, 0.01, 5.0)}
    rows, stops_hit, extra_days = [], [], 0

    def tick(ms, px):
        w.now = int(ms)
        w.move(px, 0)
        b.tick()

    def scan(until):
        i, j = np.searchsorted(kt, w.now, "left"), np.searchsorted(kt, until - MIN, "right")
        for a in list(w.algos.values()):
            hit = np.nonzero(kl[i:j] <= a["trig"])[0] if a["side"] == "SELL" else np.nonzero(kh[i:j] >= a["trig"])[0]
            if len(hit):
                stops_hit.append((pd.Timestamp(int(kt[i + hit[0]]), unit="ms"), a["side"], a["trig"]))
                for n in range(8):
                    tick(kt[i + hit[0]] + 30_000 + n * 15_000, a["trig"])
                return

    for ses in days:
        T_ms, iso = ses["close_ms"] - MIN, ses["date"]
        row = d.loc[iso] if iso in d.index else None
        extra_days += row is None
        p, fill = (float(row.p), float(row.before)) if row is not None else (px_at(T_ms), px_at(T_ms + MIN))
        if research_target:
            p = fill
        scan(T_ms - 16 * MIN)
        for ms in (T_ms - 16 * MIN, T_ms - 15 * MIN + 300, T_ms - 2 * MIN + 300):
            tick(ms, px_at(ms))
        w.fill_px = None if fill_at_p else fill
        tick(T_ms + 200, p)
        w.fill_px = None
        for dt in (5_000, 25_000, 65_000, 125_000, 185_000):
            tick(T_ms + dt, fill if dt >= MIN else p)
        last, net = b.av.get("last") or {}, w.pos["LONG"][0] - w.pos["SHORT"][0]
        rows.append((iso, row.target if row is not None else np.nan, row.held if row is not None else np.nan, last.get("w") if b.av.get("last_ok") == iso else np.nan,
                     net * fill / E0, fill, net, bool(b.av.get("halt"))))
    R = pd.DataFrame(rows, columns=["day", "research_target", "research_held", "module_target", "module_held", "px", "qty", "halt"])
    cash = sum((1 if r["side"] == "SELL" else -1) * float(r["qty"]) * float(r["price"]) for r in w.trades)
    turn = sum(float(r["qty"]) * float(r["price"]) for r in w.trades)
    mtm = float(R.qty.iloc[-1]) * float(R.px.iloc[-1])
    fund = 0.0
    for t, rate in zip(ft, fr):
        if rate and w.trades and w.trades[0]["time"] < t <= days[-1]["close_ms"]:
            net = sum((1 if r["side"] == "BUY" else -1) * float(r["qty"]) for r in w.trades if r["time"] <= t)
            fund -= net * px_at(t) * rate
    total = (cash + mtm - Z.C1 * turn + fund) / E0
    held = R.set_index(pd.to_datetime(R.day)).module_held.reindex(d.index)
    x_mod, _ = Z.account(held.to_numpy(), d.ret.to_numpy(), np.zeros(len(d)), band=0.0, fund=d.fund.to_numpy())
    R.to_csv(os.path.join(tmp, "replay_c.csv"), index=False)
    both = R.dropna(subset=["research_target", "module_target"])
    print(f"(c) {R.day.iloc[0]} ~ {R.day.iloc[-1]}:美股交易日 {len(R)} 天(研究的永續回測有 {len(d)} 天,多出來的 {extra_days} 天研究因資料不全跳過);"
          f"模組完成決策 {int(R.module_target.notna().sum())} 天;停損觸發 {len(stops_hit)} 次{stops_hit[:3] if stops_hit else ''};期末停機 {bool(R.halt.iloc[-1])}")
    print(f"(c) 逐日:目標部位(模組 − 研究)最大差 {(both.module_target - both.research_target).abs().max():.3g};"
          f"收盤後實際部位(占權益)最大差 {(both.module_held - both.research_held).abs().max():.3g}、平均絕對差 {(both.module_held - both.research_held).abs().mean():.3g}")
    print(f"(c) 成交 {len(w.trades)} 筆、成交金額 {turn / E0:.2f} 倍權益;價差 {(cash + mtm) / E0:+.4%}、成本(每邊 7 bp){-Z.C1 * turn / E0:+.4%}、資金費 {fund / E0:+.4%}")
    print(f"(c) 合計損益({'訊號 = 研究永續回測的 target;' if research_target else ''}成交價 = {'15:59:00 的價' if fill_at_p else '15:59 那根收盤,同研究'}):模組 {total:+.4%}|研究 {d.pnl.sum():+.4%}(g10_perp_daily.csv 的 pnl 加總)|"
          f"差 {total - d.pnl.sum():+.4%};模組的逐日部位丟進研究的記帳函式 = {x_mod.sum():+.4%}")


if part == "a":
    n = len(X)
    lo, hi = (int(sys.argv[4]), int(sys.argv[5])) if len(sys.argv) > 5 else (n - 800, n)
    part_a(max(lo, 760), min(hi, n))
elif part == "b":
    part_b()
elif part == "c":
    part_c("p" in sys.argv[4:], "r" in sys.argv[4:])
elif part == "report":
    report_a()
print(f"{time.time() - t0:.0f} 秒")
