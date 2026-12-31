# -*- coding: utf-8 -*-


def _f(x):
    try:
        return float(x)
    except (TypeError, ValueError):
        return 0.0


def aggregate_realized_by_side(trades, position_side):
    if not isinstance(trades, list):
        return dict(realized_pnl=0.0, commission=0.0, n_fills=0, n_realized_fills=0,
                    n_nonusdt_commission=0, reconciled=False)
    ps = (position_side or "").upper()
    rp = cm = 0.0
    n = nre = nnu = 0
    for t in trades:
        if not isinstance(t, dict):
            continue
        tps = (t.get("positionSide") or "").upper()
        if ps and tps and tps not in (ps, "BOTH"):
            continue
        n += 1
        r = _f(t.get("realizedPnl"))
        rp += r
        if r != 0.0:
            nre += 1
        if (t.get("commissionAsset") or "USDT").upper() in ("USDT", ""):
            cm += _f(t.get("commission"))
        else:
            nnu += 1
    return dict(realized_pnl=rp, commission=cm, n_fills=n, n_realized_fills=nre,
                n_nonusdt_commission=nnu, reconciled=(nre >= 1))
