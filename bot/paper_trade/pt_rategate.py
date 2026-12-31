# -*- coding: utf-8 -*-
import time

RL_DEFAULTS = {
    "rate_limit_backoff_s": 8.0,
    "rate_limit_respect_retry_after": True,
    "rate_limit_max_read_retries": 3,
    "rate_limit_used_weight_pct": 0.8,
    "rate_limit_cooldown_on_418": True,
}

IP_WEIGHT_LIMIT_1M = 2400


def parse_http_status(err_str):
    t = str(err_str)
    for code in (418, 429, 500, 502, 503, 504):
        if f"HTTP {code}" in t:
            return code
    return None


def parse_retry_after(headers, default=None):
    if headers is None:
        return default
    try:
        val = headers.get("Retry-After")
    except Exception:
        val = None
    if val is None:
        return default
    try:
        n = float(str(val).strip())
        return n if n >= 0 else default
    except (TypeError, ValueError):
        return default


def used_weight(headers):
    if headers is None:
        return None
    try:
        val = headers.get("X-MBX-USED-WEIGHT-1M")
    except Exception:
        val = None
    if val is None:
        return None
    try:
        return int(float(str(val).strip()))
    except (TypeError, ValueError):
        return None


def throttle_needed(headers, cfg, limit=IP_WEIGHT_LIMIT_1M):
    pct = float(cfg.get("rate_limit_used_weight_pct", RL_DEFAULTS["rate_limit_used_weight_pct"]))
    if pct <= 0:
        return False
    uw = used_weight(headers)
    if uw is None or not limit:
        return False
    return (uw / float(limit)) >= pct


def decide_error_action(status, is_write, attempt, headers, cfg):
    respect = bool(cfg.get("rate_limit_respect_retry_after", RL_DEFAULTS["rate_limit_respect_retry_after"]))
    backoff = float(cfg.get("rate_limit_backoff_s", RL_DEFAULTS["rate_limit_backoff_s"]))
    max_read = int(cfg.get("rate_limit_max_read_retries", RL_DEFAULTS["rate_limit_max_read_retries"]))
    cooldown_on_418 = bool(cfg.get("rate_limit_cooldown_on_418", RL_DEFAULTS["rate_limit_cooldown_on_418"]))
    ra = parse_retry_after(headers) if respect else None

    if status == 418:
        if cooldown_on_418:
            cd = ra if (ra is not None and ra > 0) else max(backoff, 1.0)
            return ("COOLDOWN", 0.0, cd)
        status = 429

    if status in (429, 500, 502, 503, 504):
        if is_write:
            return ("GIVEUP", 0.0, 0.0)
        if attempt >= max_read:
            return ("GIVEUP", 0.0, 0.0)
        wait = ra if (ra is not None and ra > 0) else backoff * (attempt + 1)
        return ("RETRY", float(wait), 0.0)

    return ("RAISE", 0.0, 0.0)


class RateGate:

    def __init__(self, clock=time.monotonic):
        self._clock = clock
        self.banned_until = 0.0
        self.last_used_weight = None

    def is_banned(self):
        return self._clock() < self.banned_until

    def remaining_ban_s(self):
        return max(0.0, self.banned_until - self._clock())

    def set_cooldown(self, cooldown_s):
        target = self._clock() + max(0.0, float(cooldown_s))
        if target > self.banned_until:
            self.banned_until = target
        return self.remaining_ban_s()

    def note_headers(self, headers):
        uw = used_weight(headers)
        if uw is not None:
            self.last_used_weight = uw
        return uw

    def precheck(self):
        rem = self.remaining_ban_s()
        return (rem <= 0.0, rem)
