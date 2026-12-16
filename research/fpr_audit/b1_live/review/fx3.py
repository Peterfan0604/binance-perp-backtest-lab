# -*- coding: utf-8 -*-
from t2_sweep import *


class FX3(FX):
    def __init__(self, *a, **k):
        super().__init__(*a, **k)
        self.bad_cancel, self.seq = [], []

    def _child(self, side, ps, qty, cid):
        plan = self.child_plan[0] if self.child_plan else {}
        if "stages" not in plan:
            return super()._child(side, ps, qty, cid)
        self.child_plan.pop(0); self.nid += 1; oid = self.nid
        self.orders[oid] = {"orderId": oid, "clientOrderId": cid or f"x{oid}", "symbol": S, "side": side, "positionSide": ps, "origQty": qty,
                            "status": "NEW", "executedQty": 0.0, "avgPrice": 0.0}
        for delay, frac, st in plan["stages"]:
            if delay: self.seq.append((self.now + delay, oid, frac, st))
            else: self._to(oid, frac, st)
        return oid

    def _to(self, oid, frac, st):
        o = self.orders[oid]; want = round(o["origQty"] * frac, 2); q = round(want - o["executedQty"], 2)
        p, opens = self.pos[o["positionSide"]], o["side"] == B.ENTER[o["positionSide"]]
        if not opens: q = min(q, p[0])
        if q > 0:
            o["avgPrice"] = (o["avgPrice"] * o["executedQty"] + q * self.px) / (o["executedQty"] + q)
            if opens: p[1] = (p[0] * p[1] + q * self.px) / (p[0] + q)
            p[0] = round(p[0] + (q if opens else -q), 8); self._trade(oid, o["side"], o["positionSide"], q)
            o["executedQty"] = round(o["executedQty"] + q, 8)
        o["status"] = st; self.maxpos = max(self.maxpos, self.pos["LONG"][0], self.pos["SHORT"][0]); self._mark()

    def advance(self, ms):
        left = int(ms)
        while left > 0:
            due = [x for x in self.seq if x[0] <= self.now]
            for x in due: self.seq.remove(x); self._to(*x[1:])
            d = min(1000, left); left -= d; super().advance(d)

    def handle(self, m, path, p):
        a = self.algos.get(int(p["algoId"])) if m == "DELETE" and "algoId" in p else None
        need = a and a["st"] == "NEW" and a["side"] == B.EXIT[a["ps"]] and self.pos[a["ps"]][0] > 0
        out = super().handle(m, path, p)
        if need:
            s = a["ps"]; o = "SHORT" if s == "LONG" else "LONG"
            cov = sum(x["qty"] for x in self.algos.values() if x["st"] == "NEW" and ((x["ps"] == s and x["side"] == B.EXIT[s]) or (x["ps"] == o and x["side"] == B.ENTER[o]))) + self.pos[o][0]
            if cov < self.pos[s][0] - 1e-9: self.bad_cancel.append((self.now, s, a["qty"], self.pos[s][0], cov))
        return out


class Rig3(Rig):
    def install(self):
        super().install(); real = REAL_TICK; me = self

        def tick(ctx, api):
            real(ctx, api); me.ctx = ctx; d = (ctx.st.get("b1") or {}).get("day")
            for s in B.SIDES:
                own = d["own"][s]["qty"] if d else 0.0; act = me.fx.pos[s][0]
                stop = round(sum(a["qty"] for a in me.fx.algos.values() if a["st"] == "NEW" and a["ps"] == s and a["side"] == B.EXIT[s]), 8)
                row = (me.fx.now, s, round(own, 8), act, stop, None if not d else round(d["ext"][s], 8),
                       None if not d else [(o["kind"], o["side"], o["st"], o["exec"]) for o in d["orders"].values() if o["side"] == s and (o["exec"] or o["st"] in ("UNKNOWN", "STUCK", "ADOPTED"))])
                me.rows.append(row)
        B.tick = tick

    def __init__(self, *a, **k):
        super().__init__(*a, **k); self.rows = []

    def mismatch(self):
        worst, since = 0, {}
        for t, s, own, act, stop, ext, _ in self.rows:
            if ext is not None and abs(own - act) > 1e-6: worst = max(worst, t - since.setdefault(s, t))
            else: since.pop(s, None)
        return worst / 1000


REAL_TICK = B.tick


def fresh3(path="L_close", day_end=12):
    fx = FX3(PATHS[path], now=OPEN - 5 * MIN, end=CLOSE + day_end * MIN)
    fx.advance(START - fx.now); fx.n_http = 0
    return fx
