#!/usr/bin/env python3
"""
DEPLOYMENT HEADS - close the live/backtest gap in the ENTRY RULE
================================================================

Phases 4 and 5 decide whether a setup is worth trading by FUSING two independent
estimates of expected payoff:

    edge_prob = p*|q75| - (1-p)*|q25|      classifier against payoff quantiles
    edge_reg  = mu                          regression estimate
    edge_gross = 0.5 * (edge_prob + edge_reg)

The quantile and regression heads (`mu`, `q25`, `q75`) are HistGradientBoosting
models fitted inside the backtest and then DISCARDED. Nothing persisted them, so
the live executor had no way to reproduce the rule and fell back to raw barrier
widths:

    edge_gross = p*pt - (1-p)*sl

Phase 5's own docstring records what that substitution does: "scoring on the
classifier alone made the edge far more conservative, which starved the intraday
book of trades (31 OOS trades against Phase 4's 486)."

That is train/serve skew in the decision rule itself, and it is why the executor
ran for nine days, scored every bar correctly, and never once cleared its own edge
floor. The models were fine. The question being asked of them was not the question
they were validated on.

This script refits the three heads on ALL development events - the same data
Phase 3's `fit_final_models` uses for the deployment classifiers - and stores them
INSIDE models_<book>.joblib under "heads", so the existing bundle contract is
unchanged and live_brain copies them with no modification.

    python fit_deployment_heads.py                 # all books found in Phase 3
    python fit_deployment_heads.py --books medium

Data construction is delegated to Phase 5's own load_book / make_segments /
feature_matrix. Re-implementing it here is precisely the mistake this script
exists to correct.
"""

from __future__ import annotations

import argparse
import importlib.util
import sys
from pathlib import Path

import joblib
import numpy as np

HEAD_SPECS = (("mu", None), ("q25", 0.25), ("q75", 0.75))


def load_module(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, str(path))
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def fit_heads_for_book(p5, cfg, book: str, seed: int = 7) -> dict:
    from sklearn.ensemble import HistGradientBoostingRegressor

    data = p5.load_book(cfg, book)
    dev = p5.make_segments(data["events"], cfg)
    X = p5.feature_matrix(data, dev)
    ret = dev["ret_side"].to_numpy(float)
    w = dev["weight"].to_numpy(float)
    w = w / max(w.mean(), 1e-12)
    ok = np.isfinite(ret)
    X, ret, w = X[ok], ret[ok], w[ok]
    print(f"  {book}: fitting heads on {len(ret):,} development events, "
          f"{X.shape[1]} features")

    heads = {"feature_list": list(data["features"]), "n_events": int(len(ret))}
    for key, tau in HEAD_SPECS:
        if tau is None:
            m = HistGradientBoostingRegressor(max_iter=200, learning_rate=0.06,
                                              max_depth=4, random_state=seed)
        else:
            m = HistGradientBoostingRegressor(loss="quantile", quantile=tau,
                                              max_iter=150, learning_rate=0.06,
                                              max_depth=4, random_state=seed)
        m.fit(X, ret, sample_weight=w)
        heads[key] = m
        pred = m.predict(X)
        print(f"    {key:<4} fitted | in-sample mean {pred.mean():+.6f} "
              f"| p5/p95 {np.percentile(pred, 5):+.6f}/{np.percentile(pred, 95):+.6f}")

    # Constant fallbacks, used if a head cannot be evaluated live for any reason.
    heads["mu_const"] = float(np.average(ret, weights=w))
    heads["q25_const"] = float(np.quantile(ret, 0.25))
    heads["q75_const"] = float(np.quantile(ret, 0.75))
    return heads


def main() -> int:
    ap = argparse.ArgumentParser(description="Fit and persist deployment heads")
    ap.add_argument("--workdir", default=".")
    ap.add_argument("--symbol", default="BTCUSD")
    ap.add_argument("--books", nargs="*", default=[])
    ap.add_argument("--seed", type=int, default=7)
    args = ap.parse_args()

    wd = Path(args.workdir).resolve()
    p5 = load_module(wd / "phase5_backtest.py", "p5_heads")
    cfg = p5.Config(symbol=args.symbol, input_dir=wd / "input_files",
                    phase1_dir=wd / "results_phase1",
                    phase2_dir=wd / "results_phase2",
                    phase3_dir=wd / "results_phase3",
                    phase4_dir=wd / "results_phase4",
                    output_dir=wd / "results_phase5")

    mdir = wd / "results_phase3" / "models"
    books = args.books or [p.stem.replace("models_", "")
                           for p in sorted(mdir.glob("models_*.joblib"))]
    if not books:
        print("no models_*.joblib found in results_phase3/models")
        return 1

    rc = 0
    for book in books:
        mp = mdir / f"models_{book}.joblib"
        if not mp.exists():
            print(f"  {book}: {mp.name} missing - skipped")
            rc = 1
            continue
        try:
            heads = fit_heads_for_book(p5, cfg, book, args.seed)
        except Exception as exc:
            print(f"  {book}: head fitting FAILED - {type(exc).__name__}: {exc}")
            rc = 1
            continue
        art = joblib.load(mp)
        art["heads"] = heads
        joblib.dump(art, mp)
        print(f"  {book}: heads written into {mp.name}")
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
