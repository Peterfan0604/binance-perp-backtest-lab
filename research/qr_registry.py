# -*- coding: utf-8 -*-
import os
import sys
import json
import hashlib
import platform
import subprocess
import datetime


RESEARCH_MODULES = (
    "qr_core.py", "qr_data.py", "qr_strategies.py", "qr_engine.py", "qr_portfolio.py",
    "qr_stats.py", "qr_dataqa.py", "qr_registry.py", "monitor_lanes.py",
    "portfolio_backtest.py", "research.py",
    "placebo_gate.py", "promotion_portfolio_check.py", "gen_research_lanes.py",
    "universe_screen.py", "spot_intraday.py", "spot_proxy_research.py",
    "qr_strategies_v2.py", "strategy_lab.py", "perp_session_eda.py",
    "crypto_panel.py", "xs_lab.py", "fundamental_lab.py", "xs_posthoc.py",
    "equity_panel.py", "event_lab.py",
    "hourly_panel.py", "hourly_lab.py",
    "hypo_lab.py",
    "grid_lab.py",
    "soxl_lab.py", "soxl_lab2.py",
    "soxl_lab3.py", "soxl_lab4.py",
    "soxl_lab5.py",
)


def sha256_file(path, _bufsize=1 << 20):
    try:
        h = hashlib.sha256()
        with open(path, "rb") as f:
            for chunk in iter(lambda: f.read(_bufsize), b""):
                h.update(chunk)
        return h.hexdigest()
    except Exception:
        return None


def file_fingerprint(path):
    if not path or not os.path.exists(path):
        return dict(path=(os.path.basename(path) if path else None), exists=False,
                    sha256=None, bytes=None, mtime=None)
    st = os.stat(path)
    return dict(path=os.path.basename(path), exists=True, sha256=sha256_file(path),
                bytes=int(st.st_size), mtime=int(st.st_mtime))


def module_fingerprints(base_dir, names=RESEARCH_MODULES):
    out = {}
    for nm in names:
        p = os.path.join(base_dir, nm)
        if os.path.exists(p):
            out[nm] = file_fingerprint(p)
    return out


def _csv_provenance(path):
    fp = file_fingerprint(path)
    if not fp["exists"]:
        return fp
    try:
        with open(path, "r", encoding="utf-8", errors="replace") as f:
            header = f.readline().rstrip("\n")
            n = 0
            first_key = None
            last_line = None
            for line in f:
                line = line.rstrip("\n")
                if not line:
                    continue
                if first_key is None:
                    first_key = line.split(",", 1)[0]
                last_line = line
                n += 1
        last_key = last_line.split(",", 1)[0] if last_line else None
        fp.update(rows=n, header=header, first_key=first_key, last_key=last_key, readable=True)
    except Exception as e:
        fp.update(rows=None, readable=False, detail=type(e).__name__)
    return fp


def _default_resolvers():
    try:
        from qr_dataqa import find_kline_cache as fk, find_funding_cache as ff
        return fk, ff
    except Exception:
        import glob
        import re

        def _dn(p):
            m = re.search(r"_(\d+)d\.csv$", p)
            return int(m.group(1)) if m else 0

        def fk(cd, s, tf):
            c = glob.glob(os.path.join(cd, f"kl_{s}_{tf}_*d.csv"))
            return max(c, key=_dn) if c else None

        def ff(cd, s):
            c = glob.glob(os.path.join(cd, f"fund_{s}_*d.csv"))
            return max(c, key=_dn) if c else None

        return fk, ff


def data_provenance(cache_dir, lanes, find_kl=None, find_fd=None):
    if find_kl is None or find_fd is None:
        fk, ff = _default_resolvers()
        find_kl = find_kl or fk
        find_fd = find_fd or ff
    out = []
    seen = set()
    for sp in lanes or []:
        sym = sp.get("symbol")
        tf = sp.get("timeframe")
        klp = find_kl(cache_dir, sym, tf) if (sym and tf) else None
        if klp and ("kl", klp) not in seen:
            seen.add(("kl", klp))
            out.append(dict(_csv_provenance(klp), kind="klines", lane=sp.get("id"),
                            symbol=sym, timeframe=tf))
        if sym:
            fdp = find_fd(cache_dir, sym)
            if fdp and ("fd", fdp) not in seen:
                seen.add(("fd", fdp))
                out.append(dict(_csv_provenance(fdp), kind="funding", symbol=sym))
    return out


def env_fingerprint():
    def ver(mod):
        try:
            return getattr(__import__(mod), "__version__", None)
        except Exception:
            return None
    return dict(python=sys.version.split()[0], numpy=ver("numpy"),
                pandas=ver("pandas"), platform=platform.platform())


def git_commit(base_dir):
    try:
        rev = subprocess.run(["git", "-C", base_dir, "rev-parse", "--short", "HEAD"],
                             capture_output=True, text=True, timeout=5)
        if rev.returncode != 0:
            return None
        commit = rev.stdout.strip()
        st = subprocess.run(["git", "-C", base_dir, "status", "--porcelain"],
                            capture_output=True, text=True, timeout=5)
        dirty = bool(st.stdout.strip()) if st.returncode == 0 else None
        return dict(commit=commit, dirty=dirty)
    except Exception:
        return None


def build_manifest(base_dir, config=None, seeds=None, cache_dir=None, lanes=None,
                   produced=None, modules=RESEARCH_MODULES, now_iso=None, extra=None):
    ts = now_iso or (datetime.datetime.utcnow().isoformat() + "Z")
    man = dict(
        kind="experiment_registry",
        generated_utc=ts,
        env=env_fingerprint(),
        git=git_commit(base_dir),
        seeds=dict(seeds or {}),
        config=dict(config or {}),
        modules=module_fingerprints(base_dir, modules),
        produced=list(produced or []),
    )
    if cache_dir is not None and lanes is not None:
        man["data_provenance"] = data_provenance(cache_dir, lanes)
    if extra:
        man["extra"] = dict(extra)
    return man


def write_manifest(path, manifest):
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(manifest, f, ensure_ascii=False, indent=1, default=str)
    os.replace(tmp, path)
    return path


def main():
    import argparse
    ap = argparse.ArgumentParser(description="Experiment Registry / reproducibility manifest (offline, read-only).")
    ap.add_argument("--cache-dir", default=None)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    base = os.path.dirname(os.path.abspath(__file__))
    cache_dir = a.cache_dir or os.path.join(base, "data_cache")
    champ_path = os.path.join(base, "research_out", "stock_portfolio.json")
    lanes = []
    try:
        lanes = json.load(open(champ_path, encoding="utf-8")).get("portfolio", [])
    except Exception:
        pass
    man = build_manifest(base, config=dict(cache_dir=cache_dir), seeds=dict(bootstrap_seed=12345),
                         cache_dir=cache_dir, lanes=lanes, produced=[])
    print("=" * 96)
    print("Experiment Registry — reproducibility manifest (offline, read-only)")
    print("=" * 96)
    print(f"generated_utc : {man['generated_utc']}")
    print(f"env           : python {man['env']['python']} numpy {man['env']['numpy']} pandas {man['env']['pandas']}")
    print(f"git           : {man['git']}")
    print(f"modules       : {len(man['modules'])} fingerprinted")
    for nm, fp in man["modules"].items():
        print(f"   {nm:24s} sha256={str(fp['sha256'])[:12]}… bytes={fp['bytes']}")
    print(f"data sources  : {len(man.get('data_provenance', []))} cache files")
    for d in man.get("data_provenance", []):
        print(f"   {d.get('path'):28s} kind={d.get('kind'):7s} rows={d.get('rows')} "
              f"last_key={d.get('last_key')} sha256={str(d.get('sha256'))[:12]}…")
    outp = a.out or os.path.join(base, "research_out", "run_manifest_latest.json")
    write_manifest(outp, man)
    print(f"\nWrote {outp}")


if __name__ == "__main__":
    main()
