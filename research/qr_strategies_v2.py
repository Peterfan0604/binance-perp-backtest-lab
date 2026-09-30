#!/usr/bin/env python3
# -*- coding: utf-8 -*-
import sys

try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass

import math

import numpy as np
import pandas as pd

from qr_data import rsi, sma
from qr_strategies import ASSET_CLASSES, EMPTY

LAB_INTERVALS = ("4h", "1d")


def s_tsmom(df, look=60, z_in=0.5):
    look = int(look)
    lc = np.log(df["close"].astype(float))
    r1 = lc.diff()
    mom = lc - lc.shift(look)
    vol = r1.rolling(look, min_periods=look).std() * math.sqrt(look)
    z = mom / vol.where(vol > 0)
    return (z > float(z_in)).fillna(False), (z < -float(z_in)).fillna(False)


def s_dip_long(df, rsi_buy=10, trend_len=200):
    c = df["close"].astype(float)
    long = (c > sma(c, int(trend_len))) & (rsi(c, 2) < float(rsi_buy))
    return long.fillna(False), EMPTY(df)


def bar_dates(df):
    return pd.to_datetime(df["open_time"].values, unit="ms").normalize().values.astype("datetime64[D]")


def month_last_bday(d):
    first_next = (d.astype("datetime64[M]") + 1).astype("datetime64[D]")
    return np.busday_offset(first_next, -1, roll="forward")


def s_turn_of_month(df, lead=0):
    d = bar_dates(df)
    nb = np.busday_offset(d, 1, roll="backward")
    target = np.busday_offset(month_last_bday(nb), -int(lead), roll="backward")
    return pd.Series(nb == target, index=df.index), EMPTY(df)


def _vol_ratio(df, n=20):
    v = df["volume"].astype(float).where(lambda x: x > 0)
    med = v.rolling(int(n), min_periods=int(n)).median().shift(1)
    return v / med.where(med > 0)


def _ret_z(df, n=20):
    r = df["close"].astype(float).pct_change()
    sd = r.rolling(int(n), min_periods=int(n)).std().shift(1)
    return r / sd.where(sd > 0)


def s_vol_breakout(df, dc_n=20, vol_k=1.5):
    hh = df["high"].rolling(int(dc_n)).max().shift(1)
    ll = df["low"].rolling(int(dc_n)).min().shift(1)
    vr = _vol_ratio(df, 20)
    c = df["close"].astype(float)
    return ((c > hh) & (vr > float(vol_k))).fillna(False), ((c < ll) & (vr > float(vol_k))).fillna(False)


def s_vol_climax(df, vol_k=2.0, z_thr=1.5):
    vr = _vol_ratio(df, 20)
    z = _ret_z(df, 20)
    return ((vr > float(vol_k)) & (z < -float(z_thr))).fillna(False), ((vr > float(vol_k)) & (z > float(z_thr))).fillna(False)


def s_climax_novol(df, z_thr=1.5):
    z = _ret_z(df, 20)
    return (z < -float(z_thr)).fillna(False), (z > float(z_thr)).fillna(False)


def s_vol_premium(df, k_hi=1.5, k_lo=0.67):
    v = df["volume"].astype(float).where(lambda x: x > 0)
    v5 = v.rolling(5, min_periods=5).mean()
    v60 = v.rolling(60, min_periods=60).mean().shift(5)
    ratio = v5 / v60.where(v60 > 0)
    return (ratio > float(k_hi)).fillna(False), (ratio < float(k_lo)).fillna(False)


STRATEGIES_VOL = {
    "vol_breakout": dict(
        fn=s_vol_breakout, family="趨勢", cohort="new",
        grid=dict(dc_n=[20, 55], vol_k=[1.5, 2.0], atr_mult=[2.0, 3.0], rr=[2.0, 3.0]),
        hypothesis="放量突破代表機構或知情資金參與,新價格區間較可能被接受;低量突破多半是假突破。用成交量把海龜式突破的假訊號濾掉。",
        expected_regime="有新資訊(財報、產業消息)驅動的趨勢啟動段。",
        failure_regime="放量後立即回吐(消息一次出盡)、指數再平衡日的機械性放量。",
        asset_classes=["equity"], intervals=["1d"]),
    "vol_climax": dict(
        fn=s_vol_climax, family="均值回歸", cohort="new",
        grid=dict(vol_k=[1.5, 2.0], z_thr=[1.0, 1.5], atr_mult=[1.5, 2.5], rr=[1.0, 1.5, 2.0]),
        hypothesis="放量大跌是被迫賣出(停損、追繳、去槓桿)的集中釋放,賣壓耗竭後價格回升;放量大漲是追價高潮,隨後回落。承接流動性需求者取得補償。",
        expected_regime="事件驅動的單日極端(財報、指引、宏觀衝擊)後兩週內。",
        failure_regime="基本面真的改變(大跌後續跌)、連續多日放量的趨勢啟動。",
        asset_classes=["equity"], intervals=["1d"], max_hold_bars=10),
    "climax_novol": dict(
        fn=s_climax_novol, family="均值回歸", cohort="control",
        grid=dict(z_thr=[1.0, 1.5], atr_mult=[1.5, 2.5], rr=[1.0, 1.5, 2.0]),
        hypothesis="對照組:vol_climax 拿掉成交量條件。若它與 vol_climax 表現相同,成交量沒有貢獻。",
        expected_regime="同 vol_climax。", failure_regime="同 vol_climax。",
        asset_classes=["equity"], intervals=["1d"], max_hold_bars=10),
    "vol_premium": dict(
        fn=s_vol_premium, family="動能", cohort="new",
        grid=dict(k_hi=[1.5, 2.0], k_lo=[0.5, 0.67], atr_mult=[2.0, 3.0], rr=[2.0, 3.0]),
        hypothesis="成交量異常放大提高股票的能見度,吸引後續買盤(高成交量溢酬);量縮代表關注度下降。持有約 20 個交易日。",
        expected_regime="資訊事件後的關注度週期。",
        failure_regime="放量來自賣方主導的事件(財報崩跌),能見度帶來的是賣壓。",
        asset_classes=["equity"], intervals=["1d"], max_hold_bars=20),
}


_NON_CRYPTO = ["metal", "energy", "equity"]

STRATEGIES_V2 = {
    "tsmom": dict(
        fn=s_tsmom, family="趨勢",
        grid=dict(look=[20, 60, 120], z_in=[0.5, 1.0, 1.5], atr_mult=[2.0, 3.0], rr=[2.0, 3.0]),
        hypothesis="資訊逐步擴散、機構分批建倉與避險需求,讓過去 1~6 個月的漲跌方向傾向延續;以累積報酬除以同期波動當訊號,"
                   "等於檢定這段走勢是否明顯大於雜訊,門檻以波動為單位所以跨資產可比。",
        expected_regime="宏觀主題明確的單邊段(利率預期、通膨、供給衝擊)。",
        failure_regime="長期橫盤鋸齒(2013~2018 的黃金)、V 型反轉與動能崩跌。",
        asset_classes=_NON_CRYPTO, intervals=["4h", "1d"]),
    "dip_long": dict(
        fn=s_dip_long, family="均值回歸",
        grid=dict(rsi_buy=[5, 10, 15], trend_len=[100, 200], atr_mult=[2.0, 3.0], rr=[1.0, 1.5, 2.0]),
        hypothesis="股票有長期風險溢酬;上升趨勢中的短線急跌多半是流動性需求(停損、去槓桿、再平衡)而非基本面轉壞,"
                   "承接者取得流動性補償。趨勢向下時的反彈沒有溢酬支撐,所以不做空。",
        expected_regime="多頭市場中的鋸齒回檔。",
        failure_regime="趨勢反轉初期(回檔不再回升)、連續跳空下跌。",
        asset_classes=["equity"], intervals=["4h", "1d"]),
    "turn_of_month": dict(
        fn=s_turn_of_month, family="日曆",
        grid=dict(lead=[0, 1], atr_mult=[2.0, 3.0], rr=[2.0, 3.0]),
        hypothesis="退休金提撥、基金月底作帳與月初資金流入集中在月份交界,股票報酬大半落在月底最後一個交易日到次月第 3 個交易日;"
                   "每月一筆、持有 4 天,幅度遠大於交易成本。",
        expected_regime="資金流穩定流入股市的常態期。",
        failure_regime="月初碰上總經利空;效應在學術發表後減弱是已知風險。",
        asset_classes=["equity"], intervals=["1d"], max_hold_bars=3),
}


def applicable_v2(spec, asset_class, interval):
    ac = spec.get("asset_classes")
    iv = spec.get("intervals")
    return (ac is None or asset_class in set(ac)) and (iv is None or interval in set(iv))


def _syn(n, seed=1, drift=0.0, vol=0.01, step_ms=86_400_000, t0_ms=None, weekdays_only=True):
    rng = np.random.default_rng(seed)
    t0_ms = int(pd.Timestamp("2015-01-05", tz="UTC").value // 1_000_000) if t0_ms is None else int(t0_ms)
    rows, p, t = [], 100.0, t0_ms
    while len(rows) < n:
        wd = ((t // 86_400_000) + 3) % 7
        if weekdays_only and wd >= 5:
            t += step_ms
            continue
        c = p * math.exp(rng.normal(drift, vol))
        rows.append((t, p, max(p, c) * 1.002, min(p, c) * 0.998, c, 0.0, t + step_ms - 1))
        p, t = c, t + step_ms
    return pd.DataFrame(rows, columns=["open_time", "open", "high", "low", "close", "volume", "close_time"])


def causal(fn, df, params, cuts=(0.5, 0.8, 0.95)):
    Lf, Sf = fn(df, **params)
    for c in cuts:
        k = int(len(df) * c)
        Lk, Sk = fn(df.iloc[:k].reset_index(drop=True), **params)
        if not (np.array_equal(np.asarray(Lk), np.asarray(Lf)[:k]) and np.array_equal(np.asarray(Sk), np.asarray(Sf)[:k])):
            return False
    return True


def selftest():
    results = []

    def check(name, ok, detail=""):
        results.append((name, bool(ok)))
        print(("  ✓ " if ok else "  ✗ ") + name + (("  " + str(detail)) if detail and not ok else ""))

    import qr_strategies
    import qr_core
    up = _syn(600, seed=3, drift=0.004, vol=0.004)
    dn = _syn(600, seed=4, drift=-0.004, vol=0.004)
    rw = _syn(1500, seed=5)

    L, S = s_tsmom(up, 60, 1.0)
    check("tsmom:穩定上漲 → 有多單訊號、無空單", L.sum() > 100 and S.sum() == 0, (int(L.sum()), int(S.sum())))
    L, S = s_tsmom(dn, 60, 1.0)
    check("tsmom:穩定下跌 → 有空單訊號、無多單", S.sum() > 100 and L.sum() == 0, (int(L.sum()), int(S.sum())))
    check("tsmom:前 look 根無訊號(波動未就緒)", not s_tsmom(up, 60, 0.5)[0].iloc[:60].any())
    i = 300
    lc = np.log(rw["close"].values)
    r1 = np.diff(lc)
    z_manual = (lc[i] - lc[i - 60]) / (np.std(r1[i - 60:i], ddof=1) * math.sqrt(60))
    L, S = s_tsmom(rw, 60, 0.0)
    check("tsmom:z 與手算一致(方向)", bool(L.iloc[i]) == (z_manual > 0) and bool(S.iloc[i]) == (z_manual < 0), z_manual)
    check("tsmom:多空互斥", not (s_tsmom(rw, 20, 0.5)[0] & s_tsmom(rw, 20, 0.5)[1]).any())
    check("tsmom:門檻越高訊號越少", s_tsmom(rw, 60, 1.5)[0].sum() <= s_tsmom(rw, 60, 0.5)[0].sum())

    L, S = s_dip_long(rw, 10, 200)
    c = rw["close"]
    check("dip_long:永不做空", S.sum() == 0)
    check("dip_long:訊號處必滿足 收盤 > SMA 且 RSI2 < 門檻",
          L.sum() > 0 and bool(((c > sma(c, 200)) & (rsi(c, 2) < 10))[L].all()), int(L.sum()))
    check("dip_long:穩定下跌(價在均線下)→ 無訊號", s_dip_long(dn, 15, 100)[0].iloc[150:].sum() == 0)

    cal = pd.DataFrame(dict(open_time=[int(x.value // 1_000_000) for x in pd.bdate_range("2024-01-01", "2024-12-31", tz="UTC")]))
    for col in ("open", "high", "low", "close"):
        cal[col] = 100.0
    cal["volume"] = 0.0
    cal["close_time"] = cal["open_time"] + 86_400_000 - 1
    L, S = s_turn_of_month(cal, 0)
    sig = [str(x)[:10] for x in pd.to_datetime(cal["open_time"][L.values], unit="ms")]
    want0 = ["2024-01-30", "2024-02-28", "2024-03-28", "2024-04-29", "2024-05-30", "2024-06-27", "2024-07-30",
             "2024-08-29", "2024-09-27", "2024-10-30", "2024-11-28", "2024-12-30"]
    check("turn_of_month lead=0:每月 1 根、為最後營業日的前一營業日(2024 全年)", sig == want0, sig)
    check("turn_of_month:永不做空", S.sum() == 0)
    L1, _ = s_turn_of_month(cal, 1)
    sig1 = [str(x)[:10] for x in pd.to_datetime(cal["open_time"][L1.values], unit="ms")]
    check("turn_of_month lead=1:再往前一個營業日", sig1[:3] == ["2024-01-29", "2024-02-27", "2024-03-27"], sig1[:3])
    full = pd.DataFrame(dict(open_time=[int(x.value // 1_000_000) for x in pd.date_range("2024-09-23", "2024-10-04", tz="UTC")]))
    Lw, _ = s_turn_of_month(full, 0)
    sw = [str(x)[:10] for x in pd.to_datetime(full["open_time"][Lw.values], unit="ms")]
    check("turn_of_month:月底落在週一(2024-09-30)→ 週五、六、日三根都出訊號(永續含週末 bar)",
          sw == ["2024-09-27", "2024-09-28", "2024-09-29"], sw)
    d = np.array(["2024-03-15", "2024-06-30", "2026-02-10"], dtype="datetime64[D]")
    check("month_last_bday:2024-03 → 03-29、2024-06 → 06-28、2026-02 → 02-27",
          [str(x) for x in month_last_bday(d)] == ["2024-03-29", "2024-06-28", "2026-02-27"], [str(x) for x in month_last_bday(d)])

    rng_v = np.random.default_rng(9)
    vol_df = rw.copy()
    vol_df["volume"] = rng_v.lognormal(15, 0.4, len(vol_df))
    i_sp = 700
    vol_df.loc[i_sp, "volume"] = vol_df["volume"].iloc[i_sp - 20:i_sp].median() * 5
    vol_df.loc[i_sp, "close"] = vol_df["close"].iloc[i_sp - 1] * 0.94
    vol_df.loc[i_sp, "low"] = min(vol_df["low"].iloc[i_sp], vol_df["close"].iloc[i_sp] * 0.999)
    L, S = s_vol_climax(vol_df, 2.0, 1.5)
    check("vol_climax:放量大跌那根出多單、不出空單", bool(L.iloc[i_sp]) and not bool(S.iloc[i_sp]))
    check("vol_climax:同一根若成交量正常 → 無訊號", not bool(s_vol_climax(vol_df.assign(volume=vol_df["volume"].median()), 2.0, 1.5)[0].iloc[i_sp]))
    Ln, _ = s_climax_novol(vol_df, 1.5)
    check("climax_novol:只看大跌 → 訊號 ⊇ vol_climax 的多單", bool(Ln.iloc[i_sp]) and bool((Ln | ~L).all()))
    Lb, Sb = s_vol_breakout(vol_df, 20, 1.5)
    Ld, Sd = __import__("qr_strategies").s_donchian(vol_df, 20)
    check("vol_breakout:訊號 ⊆ donchian 突破(多了成交量條件)", bool((Ld | ~Lb).all()) and bool((Sd | ~Sb).all()) and Lb.sum() < Ld.sum())
    Lp, Sp = s_vol_premium(vol_df, 1.5, 0.67)
    check("vol_premium:多空互斥、前 65 根無訊號", not (Lp & Sp).any() and not (Lp | Sp).iloc[:65].any())
    zero_v = vol_df.assign(volume=0.0)
    check("成交量全 0(HistData)→ 三把成交量策略無訊號", not any(f(zero_v)[0].any() or f(zero_v)[1].any()
                                                       for f in (s_vol_breakout, s_vol_climax, s_vol_premium)))
    check("_vol_ratio 不含當根(shift):index 20 有值、index 19 NaN(20 根中位數在 19 就緒,再平移一根)",
          np.isfinite(_vol_ratio(vol_df).iloc[20]) and not np.isfinite(_vol_ratio(vol_df).iloc[19]))
    _vr = _vol_ratio(vol_df)
    _manual = vol_df["volume"].iloc[30] / np.median(vol_df["volume"].iloc[10:30])
    check("_vol_ratio 手算:index 30 = 當根 ÷ index 10..29 的中位數", abs(_vr.iloc[30] - _manual) < 1e-9, (_vr.iloc[30], _manual))
    ok_meta_v = True
    for name, spec in STRATEGIES_VOL.items():
        ok_meta_v &= spec.get("cohort") in ("new", "control") and spec["asset_classes"] == ["equity"] and spec["intervals"] == ["1d"] \
            and "atr_mult" in spec["grid"] and len(spec["hypothesis"]) >= 10
        entry_keys = set(spec["grid"]) - {"atr_mult", "rr"}
        ok_meta_v &= entry_keys == set(qr_core.split_entry_params(spec["fn"], {k: 0 for k in entry_keys}))
    check("STRATEGIES_VOL registry 完整、名稱不與既有相撞", ok_meta_v and not (set(STRATEGIES_VOL) & (set(STRATEGIES_V2) | set(qr_strategies.STRATEGIES))))
    for name, spec in STRATEGIES_VOL.items():
        params = {k: v[-1] for k, v in spec["grid"].items() if k not in ("atr_mult", "rr")}
        check("無未來函數:%s 截斷一致" % name, causal(spec["fn"], vol_df, params), params)

    for name, spec in STRATEGIES_V2.items():
        grid = {k: v for k, v in spec["grid"].items() if k not in ("atr_mult", "rr")}
        params = {k: v[-1] for k, v in grid.items()}
        check("無未來函數:%s 截斷一致" % name, causal(spec["fn"], rw, params), params)

    def s_bad(df, look=60, z_in=0.5):
        L, S = s_tsmom(df, look, z_in)
        return L.shift(-1, fill_value=False), S.shift(-1, fill_value=False)
    check("失敗注入:偷看下一根的版本必被截斷一致性抓到", not causal(s_bad, rw, dict(look=60, z_in=0.5)))

    ok_meta = True
    for name, spec in STRATEGIES_V2.items():
        ok_meta &= callable(spec["fn"]) and len(spec["hypothesis"]) >= 10 and len(spec["expected_regime"]) >= 5 \
            and len(spec["failure_regime"]) >= 5 and set(spec["asset_classes"]) <= set(ASSET_CLASSES) \
            and set(spec["intervals"]) <= set(LAB_INTERVALS) and "atr_mult" in spec["grid"] and "rr" in spec["grid"]
        entry_keys = set(spec["grid"]) - {"atr_mult", "rr"}
        ok_meta &= entry_keys == set(qr_core.split_entry_params(spec["fn"], {k: 0 for k in entry_keys}))
    check("registry:假設 / 市況 / 資產類別 / 週期 / 格點鍵齊全,格點的進場鍵 = 函式參數", ok_meta)
    check("registry:名稱不與 qr_strategies.STRATEGIES 相撞", not (set(STRATEGIES_V2) & set(qr_strategies.STRATEGIES)))
    check("registry:新策略都不適用 crypto(資金費家族以外的先驗)", all("crypto" not in s["asset_classes"] for s in STRATEGIES_V2.values()))
    check("沙盒:qr_strategies.STRATEGIES 未被本檔改動(仍 10 把)", len(qr_strategies.STRATEGIES) == 10)
    tom = STRATEGIES_V2["turn_of_month"]
    check("applicable_v2 決策表",
          applicable_v2(tom, "equity", "1d") and not applicable_v2(tom, "equity", "4h") and not applicable_v2(tom, "metal", "1d")
          and applicable_v2(STRATEGIES_V2["tsmom"], "energy", "4h") and not applicable_v2(STRATEGIES_V2["tsmom"], "crypto", "1d")
          and applicable_v2(dict(), "crypto", "15m"))
    check("turn_of_month 時間停損 = 3 根(由假設決定)", tom.get("max_hold_bars") == 3)

    n_ok = sum(1 for _, ok in results if ok)
    print("\nstrategies_v2: %d/%d 通過" % (n_ok, len(results)))
    return 0 if n_ok == len(results) else 1


if __name__ == "__main__":
    if "--selftest" in sys.argv:
        sys.exit(selftest())
    print("日線級新策略(研究沙盒):%s;成交量策略:%s;--selftest 自檢" % (", ".join(STRATEGIES_V2), ", ".join(STRATEGIES_VOL)))
