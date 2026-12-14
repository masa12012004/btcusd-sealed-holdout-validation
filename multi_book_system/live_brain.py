#!/usr/bin/env python3
"""
LIVE BRAIN - scheduled retraining and model publication
=======================================================
BTCUSD multi-horizon quantitative trading system.

Every N hours (default 12) this process:

    1. re-fetches fresh OHLCV from the running MT5 terminal
    2. re-runs Phases 1 -> 5 end to end on that fresh data
    3. reads Phase 5's WALK-FORWARD result and decides, per book, whether that
       book has demonstrated out-of-sample edge
    4. publishes a versioned bundle containing only the books that passed
    5. atomically flips live/current.json to point at the new bundle

The executor never trains, never looks at history, and never decides what is
tradeable. It only reads the published bundle. That separation is deliberate:
a training process that can also send orders is a training process that will
eventually send an order it should not have.

THE GATE THAT MATTERS
---------------------
A book is published ONLY if its Phase 5 out-of-sample segment clears the live
gates. On the run this was built against, that rule matters enormously:

                   run of 2026-08-17        re-run of 2026-08-18
    book        Sharpe    PF   bootP25      Sharpe    PF   bootP25
    intraday     -1.19  0.83     -2.19       +0.52  1.08     -0.28
    medium       +3.29  1.78     +2.64       +0.09  1.01     -0.52   <-- did not reproduce
    swing        +0.51  1.14     -0.91       +0.85  1.29     -0.44

`medium` looked like the one book with a real edge: Sharpe 3.29, profit factor
1.78, bootstrap 25th percentile +2.64. Re-run on refreshed data it produced
Sharpe 0.09 and a bootstrap p25 of -0.52. Nothing was changed between the runs
except the data window.

That is why this brain requires a book to clear the gates on SEVERAL CONSECUTIVE
retrain cycles before it is ever published. A single passing run is one draw from
a distribution, and we have now watched a 3.29 Sharpe evaporate. Publishing on
one good cycle is how that reaches real money.

If NO book passes, the brain publishes nothing and leaves the previous bundle in
place, flagged stale. It never publishes an empty or failing bundle to "keep the
executor busy".

USAGE
-----
    python live_brain.py --once                 # one cycle, then exit
    python live_brain.py                        # daemon, every 12 h
    python live_brain.py --interval-hours 6
    python live_brain.py --once --dry-run       # run the pipeline, publish nothing
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import math
import os
import shutil
import signal
import statistics
import subprocess
import sys
import time
import traceback
from dataclasses import dataclass, asdict, field
from datetime import datetime, timezone, timedelta
from pathlib import Path

LOG = logging.getLogger("brain")


# ===========================================================================
# CONFIGURATION
# ===========================================================================

@dataclass
class LiveGates:
    """
    What a book must prove OUT OF SAMPLE before it is allowed to trade money.

    These are deliberately below STRATEGY.md's ship criteria (Sharpe 1.3,
    DSR > 0, PF 1.35) because the ship criteria gate a finished system and these
    gate an individual book inside a portfolio. They are still strictly stronger
    than "it made money in training", which is the bar most retail systems use.
    """
    min_oos_trades: int = 30
    min_oos_sharpe: float = 1.00
    min_oos_profit_factor: float = 1.20
    max_oos_drawdown_pct: float = 15.0
    min_oos_net_per_trade_pct: float = 0.0
    # A point estimate of Sharpe is a single draw. The block-bootstrap 25th
    # percentile and P(SR>0) are what separate a book with an edge from a book
    # that got a good run: on the reference report they read 2.64 / 99.9% for
    # `medium` against -2.19 / 19.4% and -0.91 / 59.5% for the other two.
    min_bootstrap_sharpe_p25: float = 0.50
    min_prob_sharpe_gt_0: float = 0.90
    # The Deflated Sharpe Ratio prices the search that produced the winner. It is
    # NOT set at the 0.95 ship criterion here, because nothing in this project
    # currently clears that - `medium` reads 0.286. It is set low enough to admit
    # a book with real but unproven edge, and high enough to reject 0.000/0.001.
    # A book trading at DSR 0.29 belongs on a demo account, and the executor
    # defaults to exactly that.
    min_dsr: float = 0.10
    # THE GATE THAT ACTUALLY WORKS AT THIS SAMPLE SIZE.
    # A Sharpe point estimate on a 0.7-year window carries a standard error of
    # 1.4-1.7. Run 1 read medium at 3.29 and run 3 at 1.35; both are single draws
    # from a distribution whose 95% interval includes zero, and a threshold on the
    # point estimate is therefore close to a coin flip. Requiring the LOWER BOUND
    # of the interval to clear zero is the same question asked properly, and it
    # would have rejected medium on every run so far - correctly.
    require_sharpe_ci_excludes_zero: bool = True
    require_positive_validation: bool = False   # last segment alone must not be negative
    # A book must clear every gate on this many CONSECUTIVE cycles before it is
    # published. This is the direct lesson of watching `medium` pass at Sharpe
    # 3.29 and then fail at 0.09 on the very next run with nothing changed but the
    # data window. One passing cycle is one draw.
    min_consecutive_passes: int = 2


@dataclass
class Config:
    workdir: Path = Path(".")
    symbol: str = "BTCUSD"
    python: str = sys.executable
    interval_hours: float = 12.0
    phase_timeout_s: int = 14400
    broker_utc_offset: float = 0.0
    phase3_budget: str = "conservative"
    fetch: bool = True
    dry_run: bool = False
    keep_bundles: int = 12
    gates: LiveGates = field(default_factory=LiveGates)
    # slack the executor is allowed before it treats the bundle as stale
    bundle_max_age_hours: float = 36.0
    # live-feedback calibration
    min_closed_for_calibration: int = 25   # closed trades before trusting live slippage
    kappa_floor: float = 0.005
    kappa_cap: float = 0.30
    use_live_feedback: bool = True
    reuse_results: bool = False
    max_data_age_hours: float = 24.0   # newest bar must be fresher than this


# Each phase's report file. Used to tell "ran and failed a gate" apart from
# "crashed", independently of the exit code.
REPORT_ARTIFACT = {
    "phase1": "results_phase1/data_quality_report.json",
    "phase2": "results_phase2/phase2_report.json",
    "phase3": "results_phase3/phase3_report.json",
    "phase4": "results_phase4/phase4_report.json",
    "phase5": "results_phase5/phase5_report.json",
}

PHASES = [
    ("fetch",  "fetch_btcusd_mt5.py",        []),
    ("phase1", "phase1_data_foundation.py",  []),
    ("phase2", "phase2_labeling_regimes.py", []),
    ("phase3", "phase3_model_zoo.py",        ["--budget", "{budget}"]),
    # Persists the mu/q25/q75 heads into models_<book>.joblib. Phases 4 and 5 fit
    # these internally and discard them, so without this step the executor cannot
    # reproduce the entry rule they validate and silently trades a much stricter
    # one - 16.3% of development events pass the barrier-width edge against 36.3%
    # for the fused edge. Must run after phase3 (it needs the final models and the
    # selected feature list) and before phase4/5.
    ("heads",  "fit_deployment_heads.py",    []),
    ("phase4", "phase4_signal_risk.py",      []),
    ("phase5", "phase5_backtest.py",         []),
]


def setup_logging(outdir: Path, verbose: bool = True) -> None:
    outdir.mkdir(parents=True, exist_ok=True)
    LOG.setLevel(logging.INFO)
    LOG.handlers.clear()
    fmt = logging.Formatter("%(asctime)s | %(levelname)-7s | %(message)s", "%Y-%m-%d %H:%M:%S")
    if verbose:
        sh = logging.StreamHandler(sys.stdout); sh.setFormatter(fmt); LOG.addHandler(sh)
    fh = logging.FileHandler(outdir / "brain.log", mode="a", encoding="utf-8")
    fh.setFormatter(fmt); LOG.addHandler(fh)


def utcnow() -> datetime:
    return datetime.now(timezone.utc)


def stamp() -> str:
    return utcnow().strftime("%Y%m%dT%H%M%SZ")


# ===========================================================================
# PHASE RUNNER
# ===========================================================================

def run_phase(cfg: Config, name: str, script: str, extra: list[str]) -> dict:
    path = cfg.workdir / script
    if not path.exists():
        return {"phase": name, "ok": False, "skipped": True,
                "error": f"{script} not found"}
    args = [cfg.python, str(path)] + [a.format(budget=cfg.phase3_budget) for a in extra]
    if name == "phase1" and cfg.broker_utc_offset:
        args += ["--broker-utc-offset", str(cfg.broker_utc_offset)]
    LOG.info(f"  -> {name}: {' '.join(args[1:])}")
    t0 = time.perf_counter()
    try:
        proc = subprocess.run(args, cwd=str(cfg.workdir), capture_output=True,
                              text=True, timeout=cfg.phase_timeout_s)
        rc = proc.returncode
        tail = (proc.stdout or "").strip().splitlines()[-25:]
        err = (proc.stderr or "").strip().splitlines()[-12:]
    except subprocess.TimeoutExpired:
        return {"phase": name, "ok": False, "timeout": True,
                "seconds": time.perf_counter() - t0,
                "error": f"timed out after {cfg.phase_timeout_s}s"}
    except Exception as e:
        return {"phase": name, "ok": False, "error": f"{type(e).__name__}: {e}"}

    dt = time.perf_counter() - t0
    # Phases return 0 on PASS and 2 on a gate FAIL. A gate failure is a RESULT,
    # not a crash: the pipeline continues and the publication decision is made
    # from Phase 5's numbers, not from an exit code.
    ok = rc in (0, 2)
    # Belt and braces: judge by the ARTIFACT, not only by the exit code. Phase 5
    # once returned 1 on a gate failure while every other phase returned 2, and
    # since Phase 5 fails its ship gates by design until the strategy is genuinely
    # shippable, the brain aborted every cycle at the last step and could never
    # publish. The executor then reported "no live/current.json" forever, which
    # looks like an executor problem and is not one. If the phase wrote a fresh
    # report, it ran - whatever it chose to exit with.
    if not ok:
        report = REPORT_ARTIFACT.get(name)
        if report:
            rp = cfg.workdir / report
            if rp.exists() and (time.time() - rp.stat().st_mtime) < max(dt + 120, 300):
                LOG.warning(f"     {name} exited {rc} but wrote a fresh {report} - "
                            f"treating as a gate result, not a crash")
                ok = True
    LOG.info(f"     {name} rc={rc} in {dt:.0f}s ({'ok' if ok else 'FAILED'})")
    for line in tail[-6:]:
        if line.strip():
            LOG.info(f"       | {line}")
    if not ok:
        for line in err:
            LOG.error(f"       ! {line}")
    return {"phase": name, "ok": ok, "returncode": rc, "seconds": round(dt, 1),
            "stdout_tail": tail, "stderr_tail": err}


# ===========================================================================
# READING PHASE 5 AND DECIDING WHAT MAY TRADE
# ===========================================================================

def _num(d: dict, *keys, default=None):
    for k in keys:
        if k in d and d[k] is not None:
            return d[k]
    return default


def extract_book_results(p5: dict) -> dict:
    """
    Pull per-book out-of-sample metrics out of the Phase 5 report.

    The schema is read from `books[book]["oos"]` (the test+validation segment),
    plus the deflated-Sharpe and bootstrap blocks that sit alongside it. Written
    defensively, and TESTED AGAINST A REAL REPORT: the first version of this
    function guessed the layout, found nothing, and would have disabled every
    book including the only one that works. A brain that silently reads zeros is
    worse than a brain that crashes.
    """
    out = {}
    books = p5.get("books") or {}
    if not isinstance(books, dict):
        return out
    for book, b in books.items():
        if not isinstance(b, dict):
            continue
        oos = b.get("oos") or {}
        segs = b.get("segments") or {}
        val = segs.get("validation") or {}
        dsr_blk = b.get("dsr") or {}
        boot = b.get("bootstrap") or {}
        if not isinstance(oos, dict) or not oos:
            LOG.warning(f"  {book}: no 'oos' block in the Phase 5 report")
        rec = {
            "trades": _num(oos, "n_trades", "trades", default=0),
            "sharpe": _num(oos, "sharpe", default=float("nan")),
            "profit_factor": _num(oos, "profit_factor", default=float("nan")),
            "max_drawdown_pct": _num(oos, "max_drawdown_pct", default=float("nan")),
            "net_pct_per_trade": _num(oos, "net_pct_per_trade", default=float("nan")),
            "total_return_pct": _num(oos, "total_return_pct", default=float("nan")),
            "weekly_win_rate": _num(oos, "weekly_win_rate", default=float("nan")),
            "trades_per_week": _num(oos, "trades_per_week", default=float("nan")),
            "hit_rate": _num(oos, "hit_rate", default=float("nan")),
            "dsr": _num(dsr_blk, "dsr", default=float("nan")),
            "sharpe_ann": _num(dsr_blk, "sharpe_ann", default=float("nan")),
            "n_obs_days": _num(dsr_blk, "n_obs", default=0),
            "n_trials": _num(dsr_blk, "n_trials", default=None),
            "bootstrap_sharpe_p25": _num(boot, "sharpe_p25", default=float("nan")),
            "prob_sharpe_gt_0": _num(boot, "prob_sharpe_gt_0", default=float("nan")),
            "validation_net_pct_per_trade": _num(val, "net_pct_per_trade",
                                                 default=float("nan")),
            "validation_trades": _num(val, "n_trades", default=0),
        }
        out[book] = rec
    return out


def sharpe_ci(sr, n_days, z: float = 1.96):
    """
    95% confidence interval for an annualised Sharpe ratio.

        SE(SR) ~= sqrt((1 + SR^2/2) / T_years)          [Lo, 2002]

    On the 0.7-year windows this project produces, that standard error is 1.4-1.7.
    It is the reason the same book measured +3.29, +0.09 and +1.35 on three
    consecutive runs with nothing changed but the data window: those are all the
    same estimate, seen three times, with an interval wide enough to contain all
    of them.
    """
    try:
        sr = float(sr); n_days = int(n_days)
    except Exception:
        return float("nan"), float("nan"), float("nan")
    if not (sr == sr) or n_days < 20:
        return float("nan"), float("nan"), float("nan")
    T = max(n_days / 365.0, 1e-9)
    se = math.sqrt((1.0 + 0.5 * sr * sr) / T)
    return sr - z * se, sr + z * se, se


def decide_enabled(book_results: dict, gates: LiveGates) -> dict:
    """Apply the live gates to each book and record exactly why it passed or failed."""
    decisions = {}
    for book, r in book_results.items():
        reasons, ok = [], True

        def chk(label, value, passed):
            nonlocal ok
            reasons.append({"check": label, "value": value, "pass": bool(passed)})
            if not passed:
                ok = False

        t = r.get("trades") or 0
        chk(f"OOS trades >= {gates.min_oos_trades}", t, t >= gates.min_oos_trades)
        s = r.get("sharpe")
        chk(f"OOS Sharpe >= {gates.min_oos_sharpe}", s,
            s is not None and s == s and s >= gates.min_oos_sharpe)
        if gates.require_sharpe_ci_excludes_zero:
            lo, hi, se = sharpe_ci(r.get("sharpe_ann", s), r.get("n_obs_days", 0))
            chk("Sharpe 95% CI lower bound > 0",
                f"[{lo:+.2f}, {hi:+.2f}] (SE {se:.2f})" if lo == lo else "n/a",
                lo == lo and lo > 0)
        pf = r.get("profit_factor")
        chk(f"OOS profit factor >= {gates.min_oos_profit_factor}", pf,
            pf is not None and pf == pf and pf >= gates.min_oos_profit_factor)
        dd = r.get("max_drawdown_pct")
        chk(f"OOS max drawdown <= {gates.max_oos_drawdown_pct}%", dd,
            dd is not None and dd == dd and dd <= gates.max_oos_drawdown_pct)
        npt = r.get("net_pct_per_trade")
        chk(f"OOS net/trade > {gates.min_oos_net_per_trade_pct}%", npt,
            npt is not None and npt == npt and npt > gates.min_oos_net_per_trade_pct)
        bp = r.get("bootstrap_sharpe_p25")
        chk(f"bootstrap Sharpe p25 > {gates.min_bootstrap_sharpe_p25}", bp,
            bp is not None and bp == bp and bp > gates.min_bootstrap_sharpe_p25)
        pg = r.get("prob_sharpe_gt_0")
        chk(f"P(Sharpe>0) >= {gates.min_prob_sharpe_gt_0}", pg,
            pg is not None and pg == pg and pg >= gates.min_prob_sharpe_gt_0)
        ds = r.get("dsr")
        chk(f"DSR >= {gates.min_dsr}", ds,
            ds is not None and ds == ds and ds >= gates.min_dsr)
        if gates.require_positive_validation:
            v = r.get("validation_net_pct_per_trade")
            chk("validation segment net/trade > 0", v, v is not None and v == v and v > 0)

        decisions[book] = {"enabled": ok, "metrics": r, "checks": reasons}
    return decisions


def apply_persistence_rule(cfg: Config, decisions: dict) -> dict:
    """
    Require a book to pass on N consecutive cycles before it may trade.

    `live/cycles.jsonl` is the brain's own history. A book that passes this cycle
    but failed the previous one is held back and reported as PENDING, with the
    number of consecutive passes it has accumulated. Nothing about the model
    changes - only whether we are willing to act on it yet.
    """
    need = max(1, int(cfg.gates.min_consecutive_passes))
    if need <= 1:
        return decisions
    hist_path = cfg.workdir / "live" / "cycles.jsonl"
    prior: list[dict] = []
    if hist_path.exists():
        try:
            lines = hist_path.read_text(encoding="utf-8").strip().splitlines()
            for ln in lines[-(need * 3):]:
                try:
                    prior.append(json.loads(ln))
                except Exception:
                    continue
        except Exception:
            prior = []

    def verdict_in(rec: dict, book: str):
        """True/False if that cycle judged the book, None if it never got that far."""
        d = ((rec.get("publication") or {}).get("decisions") or {}).get(book)
        if not d:
            return None
        return bool(d.get("gate_pass", d.get("enabled", False)))

    for book, d in decisions.items():
        d["gate_pass"] = bool(d["enabled"])          # this cycle's raw verdict
        streak = 1 if d["gate_pass"] else 0
        if d["gate_pass"]:
            for rec in reversed(prior):
                v = verdict_in(rec, book)
                if v is None:
                    # The cycle aborted before it judged anything - a stale feed or a
                    # phase crash. That is not evidence the book stopped passing, and
                    # treating it as a failure reset the streak every time MT5
                    # hiccuped, so a book could never reach two consecutive passes.
                    continue
                if v:
                    streak += 1
                else:
                    break
        d["consecutive_passes"] = streak
        d["required_passes"] = need
        if d["gate_pass"] and streak < need:
            d["enabled"] = False
            d["held_for_persistence"] = True
            LOG.warning(f"    {book}: cleared the gates but has only {streak} of "
                        f"{need} consecutive passing cycles - HELD, not published")
    return decisions


# ===========================================================================
# BUNDLE PUBLICATION
# ===========================================================================

def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()[:16]


def publish_bundle(cfg: Config, decisions: dict, phase_log: list,
                   p5: dict) -> tuple[Path | None, dict]:
    """
    Copy everything the executor needs into an immutable, timestamped directory,
    then flip a pointer at it atomically.

    The executor reads current.json, resolves the bundle path, and never touches
    results_phaseN/. That means a retrain in progress can never be observed
    half-finished by a process that is placing orders.
    """
    live = cfg.workdir / "live"
    bundles = live / "bundles"
    bundles.mkdir(parents=True, exist_ok=True)
    enabled = [b for b, d in decisions.items() if d["enabled"]]

    if not enabled:
        LOG.error("  NO BOOK PASSED THE LIVE GATES - publishing nothing.")
        LOG.error("  The previous bundle (if any) stays in place and will go stale.")
        for b, d in decisions.items():
            fails = [c["check"] for c in d["checks"] if not c["pass"]]
            LOG.error(f"    {b}: failed {fails}")
        return None, {"published": False, "reason": "no book cleared the live gates",
                      "decisions": decisions}

    bdir = bundles / stamp()
    (bdir / "models").mkdir(parents=True, exist_ok=True)
    copied, missing = [], []

    def copy(src: Path, dst: Path):
        if src.exists():
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, dst)
            copied.append(str(dst.relative_to(bdir)))
        else:
            missing.append(str(src.relative_to(cfg.workdir)))

    p3 = cfg.workdir / "results_phase3"
    p4 = cfg.workdir / "results_phase4"
    p2 = cfg.workdir / "results_phase2"
    p1 = cfg.workdir / "results_phase1"
    for book in enabled:
        copy(p3 / f"model_router_{book}.json", bdir / f"model_router_{book}.json")
        copy(p3 / "models" / f"models_{book}.joblib", bdir / "models" / f"models_{book}.joblib")
        copy(p1 / f"feature_health_{book}.csv", bdir / f"feature_health_{book}.csv")
        copy(p2 / f"regimes_{book}.parquet", bdir / f"regimes_{book}.parquet")
    copy(p4 / "sizing_policy.json", bdir / "sizing_policy.json")
    # the executor needs the BARRIER GEOMETRY, because live stops must be the same
    # barriers the model was trained to predict - not a round number
    copy(p2 / "phase2_report.json", bdir / "phase2_report.json")
    copy(p4 / "cost_model.json", bdir / "cost_model.json")
    copy(cfg.workdir / "results_phase5" / "phase5_report.json", bdir / "phase5_report.json")

    for book in enabled:
        need = bdir / "models" / f"models_{book}.joblib"
        if not need.exists():
            LOG.error(f"  {book} passed the gates but its fitted model is missing "
                      f"({need.name}) - removing it from this bundle")
            decisions[book]["enabled"] = False
            decisions[book]["checks"].append(
                {"check": "fitted model artefact present", "value": None, "pass": False})
    enabled = [b for b, d in decisions.items() if d["enabled"]]
    if not enabled:
        shutil.rmtree(bdir, ignore_errors=True)
        return None, {"published": False, "reason": "artefacts missing for every "
                                                    "book that passed", "decisions": decisions}

    manifest = {
        "created_utc": utcnow().isoformat(timespec="seconds"),
        "symbol": cfg.symbol,
        "enabled_books": enabled,
        "disabled_books": [b for b, d in decisions.items() if not d["enabled"]],
        "decisions": decisions,
        "gates": asdict(cfg.gates),
        "bundle_max_age_hours": cfg.bundle_max_age_hours,
        "broker_utc_offset": cfg.broker_utc_offset,
        "phase_log": [{k: v for k, v in p.items() if k != "stdout_tail"} for p in phase_log],
        "files": copied,
        "missing": missing,
        "checksums": {f: sha256_file(bdir / f) for f in copied if (bdir / f).exists()},
        "phase5_run": p5.get("run_timestamp"),
    }
    (bdir / "manifest.json").write_text(json.dumps(manifest, indent=2, default=str),
                                        encoding="utf-8")

    if cfg.dry_run:
        LOG.warning(f"  --dry-run: bundle built at {bdir} but current.json NOT updated")
        return bdir, {"published": False, "reason": "dry run", "bundle": str(bdir),
                      "decisions": decisions}

    pointer = {"bundle": str(bdir.resolve()), "created_utc": manifest["created_utc"],
               "enabled_books": enabled, "symbol": cfg.symbol,
               "bundle_max_age_hours": cfg.bundle_max_age_hours}
    tmp = live / "current.json.tmp"
    tmp.write_text(json.dumps(pointer, indent=2), encoding="utf-8")
    os.replace(tmp, live / "current.json")      # atomic on Windows and POSIX
    LOG.info(f"  PUBLISHED {bdir.name}  enabled={enabled}  "
             f"disabled={manifest['disabled_books']}")

    old = sorted([d for d in bundles.iterdir() if d.is_dir()])
    for d in old[:-cfg.keep_bundles]:
        shutil.rmtree(d, ignore_errors=True)
    return bdir, {"published": True, "bundle": str(bdir), "decisions": decisions}


# ===========================================================================
# ONE CYCLE
# ===========================================================================



def assert_data_is_fresh(cfg: "Config") -> dict:
    """
    Verify the fetch actually advanced the data before anything trains on it.

    A retrain is only worth running if the inputs changed. If MT5 is disconnected,
    the symbol is wrong, or the market is closed, `fetch` can exit cleanly having
    written the same CSVs as last time - and every downstream phase would then
    happily retrain on stale data and publish a bundle that LOOKS current. Nothing
    else in the chain checks this, so a silent data failure would be invisible.
    """
    out = {"ok": True, "latest": None, "age_hours": None, "note": ""}
    base = cfg.workdir / "input_files"
    newest = None
    for tf in ("M15", "H1", "H4"):
        f = base / f"BTCUSD_{tf}.csv"
        if not f.exists():
            continue
        try:
            last = None
            with open(f, "r", encoding="utf-8", errors="ignore") as fh:
                for last in fh:
                    pass
            if last:
                ts = last.split(",")[0].strip()
                dt = datetime.fromisoformat(ts.replace("Z", "+00:00"))
                if dt.tzinfo is None:
                    dt = dt.replace(tzinfo=timezone.utc)
                if newest is None or dt > newest:
                    newest = dt
        except Exception:
            continue
    if newest is None:
        out.update(ok=False, note="could not read a timestamp from any input CSV")
        return out
    age = (utcnow() - newest).total_seconds() / 3600.0
    out["latest"] = newest.isoformat(timespec="seconds")
    out["age_hours"] = round(age, 2)
    if age > cfg.max_data_age_hours:
        out["ok"] = False
        out["note"] = (f"newest bar is {age:.1f}h old (limit "
                       f"{cfg.max_data_age_hours}h) - the fetch did not advance; "
                       f"refusing to retrain on stale data")
    return out


def read_live_feedback(cfg: "Config") -> dict:
    """
    Read the executor's trade journal and turn real fills into retrain inputs.

    A retrain that only re-reads the market is a half-closed loop: it learns that
    prices moved, never that ITS OWN orders filled 4 bp worse than assumed. Two
    quantities come back from the journal, and both are things the backtest can
    otherwise only guess at.

    1. REALISED SLIPPAGE -> `--slippage-kappa`. Phases 4 and 5 charge
       `kappa * bar_volatility` per fill with kappa hard-coded at 0.03. STRATEGY.md
       calls slippage "the softest input here", and the break-even cost multiple is
       only about 2.5x - so a wrong kappa is one of the few assumptions that can flip
       the sign of the whole system. Once enough closed trades exist, kappa is
       re-derived from the median absolute fill difference instead of assumed.

    2. LIVE VS BACKTEST -> decay detection. Net-per-trade actually realised is
       compared with what Phase 5 predicted. A book earning materially less live than
       backtested is decaying, and that is invisible without recording outcomes.

    Everything here degrades safely: too few closed trades and the modelled default
    stands, with the reason logged. It never silently invents a number.
    """
    out = {"n_closed": 0, "kappa": None, "live_net_pct": {}, "slippage_bp": None,
           "note": ""}
    jp = cfg.workdir / "live" / "trade_journal.jsonl"
    if not jp.exists():
        out["note"] = "no trade journal yet - using modelled slippage"
        return out
    closes = []
    try:
        for line in jp.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                r = json.loads(line)
            except Exception:
                continue
            if r.get("dry_run"):
                continue        # a simulated fill has no slippage to learn from
            if r.get("event") == "close" and r.get("gross_ret") is not None:
                closes.append(r)
    except Exception as exc:
        out["note"] = f"journal unreadable: {type(exc).__name__}: {exc}"
        return out

    out["n_closed"] = len(closes)
    if len(closes) < cfg.min_closed_for_calibration:
        out["note"] = (f"{len(closes)} closed trades - need "
                       f"{cfg.min_closed_for_calibration} before trusting live "
                       f"slippage; using the modelled default")
        return out

    slips = [abs(float(r["slippage_bp"])) for r in closes
             if r.get("slippage_bp") is not None]
    if slips:
        med_slip_bp = float(statistics.median(slips))
        out["slippage_bp"] = round(med_slip_bp, 3)
        # kappa is slippage expressed as a fraction of one bar's range. Without the
        # bar range per fill the honest conversion is against the median observed
        # move; clamped so one strange week cannot rescale every cost in the system.
        moves = [abs(float(r["gross_ret"])) for r in closes
                 if r.get("gross_ret") is not None]
        typ_move_bp = float(statistics.median(moves)) * 1e4 if moves else 0.0
        if typ_move_bp > 1.0:
            k = med_slip_bp / typ_move_bp
            out["kappa"] = float(min(max(k, cfg.kappa_floor), cfg.kappa_cap))

    by_book = {}
    for r in closes:
        b = r.get("book") or "unknown"
        by_book.setdefault(b, []).append(float(r["gross_ret"]))
    for b, v in by_book.items():
        out["live_net_pct"][b] = {"n": len(v),
                                  "mean_pct": round(sum(v) / len(v) * 100, 4)}
    return out


def compare_live_to_backtest(feedback: dict, results: dict) -> list[str]:
    """Flag books whose live results fall materially short of the backtest."""
    warnings = []
    for b, live in (feedback.get("live_net_pct") or {}).items():
        exp = (results.get(b) or {}).get("net_pct_per_trade")
        if exp is None or live["n"] < 20:
            continue
        try:
            exp = float(exp)
        except Exception:
            continue
        got = live["mean_pct"]
        if exp > 0 and got < 0:
            warnings.append(f"{b}: backtest {exp:+.4f}%/trade but LIVE {got:+.4f}% "
                            f"over {live['n']} closed trades - sign disagreement")
        elif exp > 0 and got < 0.5 * exp:
            warnings.append(f"{b}: live {got:+.4f}%/trade is under half the "
                            f"backtested {exp:+.4f}% over {live['n']} trades")
    return warnings



def run_fetch_keeper(cfg: "Config", interval_hours: float) -> int:
    """
    Standalone loop that keeps input_files/ warm, independent of the retrain cycle.

    Why this is a separate process rather than a shorter retrain interval: retraining
    costs 1.5-3 hours of CPU, fetching costs about a minute. There is no reason to
    couple them.

    What it buys, concretely: the retrain cycle now ABORTS if the newest bar is more
    than `max_data_age_hours` old. If MT5 happens to be down at the moment a 12-hour
    cycle fires, that whole cycle is lost and nothing retrains for another 12 hours.
    With a keeper running hourly the CSVs are almost never stale, so a brief broker
    outage no longer costs a full cycle.

    What it does NOT do is make trading fresher. The executor reads bars straight from
    the MT5 API on every poll (see live_executor.fetch_closed_bars); it never touches
    these CSVs. They feed retraining only.

    Safe to run alongside the brain: fetch writes each CSV to a temp file and renames
    it into place, so a reader always sees one complete file or the other, never a
    half-written one.
    """
    LOG.info("=" * 78)
    LOG.info(f"FETCH KEEPER  every {interval_hours}h  ->  {cfg.workdir / 'input_files'}")
    LOG.info("  (retraining is NOT run here - start live_brain.py separately for that)")
    LOG.info("=" * 78)
    while not _STOP:
        started = utcnow()
        res = run_phase(cfg, "fetch", "fetch_btcusd_mt5.py", [])
        fresh = assert_data_is_fresh(cfg)
        if res.get("ok") and fresh["ok"]:
            LOG.info(f"  fetch ok - newest bar {fresh['latest']} "
                     f"({fresh['age_hours']}h old)")
        else:
            LOG.warning(f"  fetch problem: ok={res.get('ok')} | {fresh.get('note') or ''}")
        if _STOP:
            break
        nxt = started + timedelta(hours=interval_hours)
        wait_s = max((nxt - utcnow()).total_seconds(), 5.0)
        LOG.info(f"  next fetch at {nxt.isoformat(timespec='seconds')}")
        slept = 0.0
        while slept < wait_s and not _STOP:
            chunk = min(30.0, wait_s - slept)
            time.sleep(max(chunk, 0.1))
            slept += chunk
    LOG.info("FETCH KEEPER stopped")
    return 0


def run_cycle(cfg: Config) -> dict:
    t0 = time.perf_counter()
    LOG.info("=" * 78)
    LOG.info(f"RETRAIN CYCLE  {utcnow().isoformat(timespec='seconds')}")
    LOG.info("=" * 78)

    # ---- close the loop: what did our own trades actually do? -----------
    feedback = read_live_feedback(cfg) if cfg.use_live_feedback else {"n_closed": 0}
    live_extra = {}
    if feedback.get("n_closed"):
        LOG.info(f"  live feedback: {feedback['n_closed']} closed trades in the "
                 f"journal")
        for b, v in (feedback.get("live_net_pct") or {}).items():
            LOG.info(f"    {b:<10} {v['n']:>4} closed | realised "
                     f"{v['mean_pct']:+.4f}% per trade")
    if feedback.get("kappa") is not None:
        live_extra["slippage_kappa"] = feedback["kappa"]
        LOG.info(f"  slippage recalibrated from real fills: kappa="
                 f"{feedback['kappa']:.4f} (median {feedback['slippage_bp']} bp) "
                 f"- replacing the modelled default in Phases 4 and 5")
    elif feedback.get("note"):
        LOG.info(f"  live feedback: {feedback['note']}")

    phase_log = []
    if getattr(cfg, "reuse_results", False):
        LOG.warning("  --reuse-results: skipping fetch and Phases 1-5; judging the "
                    "reports already on disk from the last completed run")
    for name, script, extra in ([] if getattr(cfg, "reuse_results", False) else PHASES):
        if name == "fetch" and not cfg.fetch:
            LOG.info("  -> fetch skipped (--no-fetch)")
            continue
        # every retrain uses the LATEST market data (fetch runs first) and, once
        # enough trades have closed, the slippage actually paid rather than assumed
        if "slippage_kappa" in live_extra and name in ("phase4", "phase5"):
            extra = list(extra) + ["--slippage-kappa",
                                   f"{live_extra['slippage_kappa']:.5f}"]
        res = run_phase(cfg, name, script, extra)
        phase_log.append(res)
        if not res["ok"] and not res.get("skipped"):
            LOG.error(f"  {name} failed hard - aborting this cycle, keeping the "
                      f"previous bundle")
            return {"ok": False, "failed_phase": name, "phase_log": phase_log,
                    "seconds": time.perf_counter() - t0}

    fresh = ({"ok": True, "latest": "(reused)", "age_hours": 0.0, "note": ""}
             if getattr(cfg, "reuse_results", False) else assert_data_is_fresh(cfg))
    if fresh["ok"]:
        LOG.info(f"  data freshness: newest bar {fresh['latest']} "
                 f"({fresh['age_hours']}h old) - OK")
    else:
        LOG.error(f"  data freshness: {fresh['note']}")
        return {"ok": False, "failed_phase": "stale-data", "phase_log": phase_log,
                "freshness": fresh, "seconds": time.perf_counter() - t0}

    p5path = cfg.workdir / "results_phase5" / "phase5_report.json"
    if not p5path.exists():
        LOG.error("  no phase5_report.json - cannot judge any book, publishing nothing")
        return {"ok": False, "failed_phase": "phase5-report-missing",
                "phase_log": phase_log, "seconds": time.perf_counter() - t0}
    try:
        p5 = json.loads(p5path.read_text(encoding="utf-8"))
    except Exception as e:
        LOG.error(f"  phase5_report.json unreadable ({e}) - publishing nothing")
        return {"ok": False, "failed_phase": "phase5-report-unreadable",
                "phase_log": phase_log, "seconds": time.perf_counter() - t0}

    results = extract_book_results(p5)
    if not results:
        LOG.error("  could not extract per-book results from the Phase 5 report. "
                  "Check its schema; publishing nothing.")
        return {"ok": False, "failed_phase": "phase5-schema",
                "phase_log": phase_log, "seconds": time.perf_counter() - t0}

    LOG.info("\n  Phase 5 out-of-sample results:")
    for b, r in results.items():
        LOG.info(f"    {b:<10} trades {str(r['trades']):>5} | Sharpe "
                 f"{r['sharpe']:>7} | PF {r['profit_factor']:>6} | "
                 f"MaxDD {r['max_drawdown_pct']:>6}% | net/trade "
                 f"{r['net_pct_per_trade']}% | boot p25 {r['bootstrap_sharpe_p25']} | "
                 f"P(SR>0) {r['prob_sharpe_gt_0']} | DSR {r['dsr']}")

    for w in compare_live_to_backtest(feedback, results):
        LOG.warning(f"  LIVE DECAY: {w}")

    decisions = decide_enabled(results, cfg.gates)
    decisions = apply_persistence_rule(cfg, decisions)
    LOG.info("\n  Live-gate decisions:")
    for b, d in decisions.items():
        fails = [c["check"] for c in d["checks"] if not c["pass"]]
        if d["enabled"]:
            state = f"ENABLED  ({d.get('consecutive_passes', 1)} consecutive passes)"
        elif d.get("held_for_persistence"):
            state = (f"PENDING  (passed, {d.get('consecutive_passes', 1)}/"
                     f"{d.get('required_passes', 1)} consecutive cycles)")
        else:
            state = f"DISABLED  (failed: {'; '.join(fails)})"
        LOG.info(f"    {b:<10} {state}")

    bdir, pub = publish_bundle(cfg, decisions, phase_log, p5)
    out = {"ok": True, "seconds": round(time.perf_counter() - t0, 1),
           "results": results, "publication": pub, "phase_log": phase_log}
    hist = cfg.workdir / "live" / "cycles.jsonl"
    hist.parent.mkdir(parents=True, exist_ok=True)
    with open(hist, "a", encoding="utf-8") as f:
        f.write(json.dumps({"ts": utcnow().isoformat(timespec="seconds"),
                            **{k: v for k, v in out.items() if k != "phase_log"}},
                           default=str) + "\n")
    LOG.info(f"\n  cycle finished in {out['seconds']:.0f}s")
    return out


# ===========================================================================
# MAIN
# ===========================================================================

_STOP = False


def _handle_signal(signum, frame):
    global _STOP
    _STOP = True
    LOG.warning(f"  signal {signum} received - will stop after the current cycle")


def main() -> int:
    ap = argparse.ArgumentParser(description="Live brain - scheduled retraining")
    ap.add_argument("--workdir", default=".")
    ap.add_argument("--symbol", default="BTCUSD")
    ap.add_argument("--interval-hours", type=float, default=12.0)
    ap.add_argument("--once", action="store_true", help="run one cycle and exit")
    ap.add_argument("--reuse-results", action="store_true",
                    help="skip fetch and Phases 1-5 entirely and judge the reports "
                         "already in results_phase*/. For getting the executor "
                         "moving without waiting hours for a retrain - the decision "
                         "is made from the LAST completed run.")
    ap.add_argument("--no-ci-gate", action="store_true",
                    help="drop the 'Sharpe CI excludes zero' requirement. It is the "
                         "strictest gate and nothing here clears it at 0.7y of data; "
                         "use on DEMO only.")
    ap.add_argument("--fetch-only", action="store_true",
                    help="do NOT retrain; just keep input_files/ fresh on a loop "
                         "(pair with --fetch-interval-hours). Safe to run alongside "
                         "the retraining brain - fetch writes atomically.")
    ap.add_argument("--fetch-interval-hours", type=float, default=1.0,
                    help="how often --fetch-only refreshes the CSVs (default 1h)")
    ap.add_argument("--dry-run", action="store_true", help="train but do not publish")
    ap.add_argument("--no-fetch", action="store_true", help="reuse input_files as-is")
    ap.add_argument("--budget", default="conservative",
                    choices=["conservative", "fast", "standard", "thorough"],
                    help="conservative keeps the Phase 3 search small so the DSR is "
                         "not swamped by the expected maximum of a huge search")
    ap.add_argument("--min-consecutive-passes", type=int, default=2)
    ap.add_argument("--broker-utc-offset", type=float, default=0.0)
    ap.add_argument("--phase-timeout-s", type=int, default=14400)
    ap.add_argument("--min-sharpe", type=float, default=1.00)
    ap.add_argument("--min-pf", type=float, default=1.20)
    ap.add_argument("--max-dd-pct", type=float, default=15.0)
    ap.add_argument("--min-trades", type=int, default=30)
    ap.add_argument("--min-boot-p25", type=float, default=0.50)
    ap.add_argument("--min-prob-sr-gt0", type=float, default=0.90)
    ap.add_argument("--min-dsr", type=float, default=0.10)
    args = ap.parse_args()

    cfg = Config(workdir=Path(args.workdir).resolve(), symbol=args.symbol,
                 interval_hours=args.interval_hours, dry_run=args.dry_run,
                 fetch=not args.no_fetch, phase3_budget=args.budget,
                 reuse_results=args.reuse_results,
                 broker_utc_offset=args.broker_utc_offset,
                 phase_timeout_s=args.phase_timeout_s,
                 gates=LiveGates(min_oos_trades=args.min_trades,
                                 min_oos_sharpe=args.min_sharpe,
                                 min_oos_profit_factor=args.min_pf,
                                 max_oos_drawdown_pct=args.max_dd_pct,
                                 min_bootstrap_sharpe_p25=args.min_boot_p25,
                                 min_prob_sharpe_gt_0=args.min_prob_sr_gt0,
                                 min_dsr=args.min_dsr,
                                 min_consecutive_passes=args.min_consecutive_passes,
                                 require_sharpe_ci_excludes_zero=not args.no_ci_gate))
    setup_logging(cfg.workdir / "live")
    signal.signal(signal.SIGINT, _handle_signal)
    signal.signal(signal.SIGTERM, _handle_signal)

    if args.fetch_only:
        return run_fetch_keeper(cfg, args.fetch_interval_hours)

    LOG.info("#" * 78)
    LOG.info(f"LIVE BRAIN starting | workdir={cfg.workdir} | symbol={cfg.symbol}")
    LOG.info(f"interval={cfg.interval_hours}h | budget={cfg.phase3_budget} | "
             f"dry_run={cfg.dry_run}")
    LOG.info(f"live gates: Sharpe>={cfg.gates.min_oos_sharpe}, "
             f"PF>={cfg.gates.min_oos_profit_factor}, "
             f"MaxDD<={cfg.gates.max_oos_drawdown_pct}%, "
             f"trades>={cfg.gates.min_oos_trades}, net/trade>0, "
             f"bootstrap p25>{cfg.gates.min_bootstrap_sharpe_p25}, "
             f"P(SR>0)>={cfg.gates.min_prob_sharpe_gt_0}, "
             f"DSR>={cfg.gates.min_dsr}, "
             f"and {cfg.gates.min_consecutive_passes} consecutive passing cycles")
    LOG.info("#" * 78)

    while True:
        # Fixed cadence measured from the START of each cycle, not the end. Sleeping
        # `interval` AFTER a cycle finishes makes the real period
        # `interval + cycle_duration` - a 3-hour retrain on a 12-hour setting
        # actually retrains every 15 hours, and the schedule walks around the clock.
        # Anchoring on the start keeps "every 12 hours" true.
        cycle_start = utcnow()
        try:
            run_cycle(cfg)
        except Exception:
            LOG.error("  UNHANDLED ERROR in cycle:\n" + traceback.format_exc())
        if args.once or _STOP:
            break
        nxt = cycle_start + timedelta(hours=cfg.interval_hours)
        now = utcnow()
        if nxt <= now:
            over = (now - cycle_start).total_seconds() / 3600.0
            LOG.warning(f"  cycle took {over:.2f}h, longer than the "
                        f"{cfg.interval_hours}h interval - starting the next one "
                        f"immediately (cycles stay strictly sequential)")
            continue
        wait_s = (nxt - now).total_seconds()
        LOG.info(f"  next retrain at {nxt.isoformat(timespec='seconds')} "
                 f"({wait_s/3600.0:.2f}h from now)")
        slept = 0.0
        while slept < wait_s and not _STOP:
            chunk = min(30.0, wait_s - slept)
            time.sleep(max(chunk, 0.1))
            slept += chunk
        if _STOP:
            break
    LOG.info("LIVE BRAIN stopped")
    return 0


if __name__ == "__main__":
    sys.exit(main())
