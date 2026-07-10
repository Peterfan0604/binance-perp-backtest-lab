# -*- coding: utf-8 -*-
import os
import sys

try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass
import json
import hashlib
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)
MANIFEST = os.path.join(HERE, "integrity_manifest.json")
ANCHOR_FILE = os.path.join(HERE, "qr_core.py")
FTOL = 1e-9


def _mk_df(n=800, seed=20260701):
    rng = np.random.default_rng(seed)
    close = 100.0 + rng.normal(0, 1, n).cumsum()
    open_ = np.empty(n); open_[0] = close[0]; open_[1:] = close[:-1]
    high = np.maximum(open_, close) + np.abs(rng.normal(0, 0.3, n))
    low = np.minimum(open_, close) - np.abs(rng.normal(0, 0.3, n))
    ot = (np.arange(n) * 900_000 + 1_600_000_000_000).astype("int64")
    ct = ot + 899_999
    f = np.zeros(n); f[::10] = 0.0006; f[5::10] = -0.0006
    return pd.DataFrame(dict(open_time=ot, open=open_, high=high, low=low,
                             close=close, close_time=ct, funding=f))


def golden():
    import qr_core
    import qr_data
    df = _mk_df()
    spec = dict(strategy="donchian", family="趨勢", params=dict(dc_n=20))
    L, S = qr_core.signals_for_spec(spec, df)
    atr_arr = qr_data.atr(df, 14).values
    exitp = qr_core.exit_params(spec)
    cfg = dict(taker_fee=0.0005, slippage=0.0002, max_hold_bars=48, fill_model="taker")
    out = qr_core.backtest(df, L, S, atr_arr, exitp, cfg, None)
    ot, ct = df["open_time"].values, df["close_time"].values

    def flk(a, b):
        return 0.0004

    xi, xp, rsn = qr_core.simulate_exit(
        1, 0, 100.0, 1.0,
        np.array([100, 101, 102, 103], float),
        np.array([99, 97, 96, 95], float),
        np.array([100, 100.5, 101, 100], float),
        np.array([100, 100, 101, 100], float),
        4, 2.0, 2.0, 48, "fixed", 0.0, 0.0)
    q, qreason = qr_core.size_qty(10000.0, 100.0, 98.0, 0.01, 0.001, 0.001, 5.0, 10)
    L2, S2 = qr_core.signals_for_spec(dict(spec, close_only=True), df)
    return {
        "bt_n_trades": len(out),
        "bt_sum_net": round(float(np.sum(out)), 10),
        "bt_first3": [round(float(x), 10) for x in out[:3]],
        "bt_last3": [round(float(x), 10) for x in out[-3:]],
        "sig_n_long": int(np.asarray(L).sum()),
        "sig_n_short": int(np.asarray(S).sum()),
        "close_only_long": int(np.asarray(L2).sum()),
        "close_only_short": int(np.asarray(S2).sum()),
        "net_long_fundpos": round(float(qr_core.net_return(1, 10, 13, 100.0, 101.0, ot, ct, 0.0, flk)), 10),
        "net_short_fundpos": round(float(qr_core.net_return(-1, 10, 13, 100.0, 101.0, ot, ct, 0.0, flk)), 10),
        "cost_taker": round(qr_core.trade_cost(dict(taker_fee=0.0005, slippage=0.0002)), 10),
        "cost_maker": round(qr_core.trade_cost(dict(taker_fee=0.0005, slippage=0.0002, maker_fee=0.0002, fill_model="maker")), 10),
        "size_qty_q": round(float(q), 10),
        "size_qty_reason": qreason,
        "sim_exit_idx": int(xi),
        "sim_exit_px": round(float(xp), 10),
        "sim_exit_reason": rsn,
    }


def _read_stable(path, n=5):
    hs = []
    for _ in range(n):
        with open(path, "rb") as fh:
            hs.append(hashlib.sha256(fh.read()).hexdigest())
    with open(path, "rb") as fh:
        b = fh.read()
    return hashlib.sha256(b).hexdigest(), hashlib.md5(b).hexdigest(), len(set(hs)) == 1, len(set(hs))


def _cmp(cur, ref):
    bad = []
    for k, rv in ref.items():
        cv = cur.get(k, "<MISSING>")
        if isinstance(rv, bool):
            if cv != rv:
                bad.append((k, cv, rv))
        elif isinstance(rv, float):
            if not (isinstance(cv, (int, float)) and abs(cv - rv) <= FTOL):
                bad.append((k, cv, rv))
        elif isinstance(rv, list):
            if not (isinstance(cv, list) and len(cv) == len(rv)
                    and all(abs(a - b) <= FTOL for a, b in zip(cv, rv))):
                bad.append((k, cv, rv))
        else:
            if cv != rv:
                bad.append((k, cv, rv))
    return bad


def rebaseline():
    g = golden()
    sha, md5, stable, ndist = _read_stable(ANCHOR_FILE)
    if not stable:
        print(f"⚠ rebaseline 時 qr_core.py 多次讀取不一致(distinct={ndist})→ 掛載非決定性,錨點位元雜湊可能不可靠;行為金標準仍有效。")
    man = dict(
        _comment='qr_core parity 錨點 manifest。行為金標準是主守門,位元雜湊為次要診斷。',
        qr_core_sha256=sha,
        qr_core_md5=md5,
        qr_core_bytes=os.path.getsize(ANCHOR_FILE),
        golden=g,
        provenance=dict(
            created='2026-07-06 iter134 interactive_user_approved',
            note='iter134 rebaseline:使用者核准 R-3(機制 C 晉升閘)——SPEC_KEYS_WHITELIST 新增 3 選填 metadata 鍵(hypothesis/expected_regime/failure_regime),供 champion_promotion_gate 晉升閘讀取。純鍵名放行、additive:不進 signals_for_spec/backtest 熱路徑、不驗值、不影響訊號/部位/出場 → 17 項行為金標準逐項重算與前版完全相同(17/17 相符、無語意漂移),僅位元錨點 5b1b368a->(new)。現役 21-lane Champion(未帶這些選填鍵)照樣通過 assert_spec_keys(allowed-not-required)。前身 iter133 C-1 d-A(backtest 帳本 +entry_px/exit_px)為 5b1b368a;live_trader parity 不受影響、Champion 未變。',
            supersedes='iter133 C-1 d-A md5 5b1b368a4326c69943128b80a61d24b1 (pre R-3 whitelist; kept as backups/qr_core.py.iter134bak)',
        ),
    )
    _tmp = "%s.tmp.%d" % (MANIFEST, os.getpid())
    with open(_tmp, "w", encoding="utf-8") as fh:
        json.dump(man, fh, ensure_ascii=False, indent=1)
        fh.flush(); os.fsync(fh.fileno())
    os.replace(_tmp, MANIFEST)
    print("REBASELINED ->", MANIFEST)
    print(json.dumps(man, ensure_ascii=False, indent=1))
    return man


def verify():
    if not os.path.exists(MANIFEST):
        print("[integrity] 無 manifest;先跑  python verify_integrity.py --rebaseline (人為核准)")
        return False
    ref = json.load(open(MANIFEST, encoding="utf-8"))
    ok = True

    try:
        cur = golden()
        bad = _cmp(cur, ref["golden"])
    except Exception as e:
        print(f"[integrity] 行為金標準 EXCEPTION(qr_core 載入/執行失敗)→ FAIL: {e}")
        cur, bad, ok = {}, [("<exception>", str(e), "")], False
    if bad:
        ok = False
        print("[integrity] 行為金標準 FAIL(可能=CI-1#1 語意漂移 或 函式庫版本差異;見診斷矩陣):")
        for k, cv, rv in bad:
            print(f"    {k}: got {cv} != ref {rv}")
    else:
        print(f"[integrity] 行為金標準 PASS(qr_core parity 錨點 {len(ref['golden'])} 項全符)")

    sha, md5, stable, ndist = _read_stable(ANCHOR_FILE)
    if not stable:
        print(f"[integrity] ⚠ qr_core.py 多次讀取不一致(distinct={ndist})→ 掛載非決定性;以行為金標準為準")
    bytes_changed = (sha != ref.get("qr_core_sha256"))
    if bytes_changed:
        print(f"[integrity] ⚠ qr_core.py 位元變更:sha256 {sha[:16]}.. != 記錄 {str(ref.get('qr_core_sha256'))[:16]}..")
        print("    → " + ("位元變但行為金標準通過:多為註解/空白等非語意變更(仍建議人工 diff)。"
                          if not bad else
                          "位元變且行為失敗:語意漂移,CI-1#1 破 → 需人工核准 / G1。"))
    else:
        print("[integrity] qr_core.py 位元與記錄相符。")

    print("[integrity] 結論:", "PASS ✅" if ok else "FAIL ❌ (見上;不通過勿視為 parity 已驗)")
    return ok


if __name__ == "__main__":
    if "--rebaseline" in sys.argv:
        rebaseline()
        sys.exit(0)
    sys.exit(0 if verify() else 1)
