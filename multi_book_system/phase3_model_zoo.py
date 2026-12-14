#!/usr/bin/env python3
"""
PHASE 3 - Model Zoo, Regime-Aware Hyperparameter Tuning & Probabilistic Forecasts
=================================================================================
BTCUSD multi-horizon quantitative trading system.

Consumes Phase 1 features + Phase 2 labels/weights/folds/regimes and produces the
calibrated probabilistic forecasts Phase 4 turns into positions.

    results_phase3/predictions_{book}.parquet   OOF p_meta, p_dir, mu, sigma, quantiles,
                                                conformal sets, routed model per event
    results_phase3/model_router_{book}.json     (regime, trend-bias) -> best model+params
    results_phase3/tuning_trials_{book}.csv     EVERY trial evaluated (feeds the DSR)
    results_phase3/leaderboard_{book}.csv       model comparison on purged OOF
    results_phase3/models/                      fitted artefacts
    results_phase3/phase3_report.md / .json

WHAT MAKES THIS DIFFERENT FROM "FIT A CLASSIFIER"
-------------------------------------------------
1. REGIME-AWARE TUNING. Hyperparameters are searched separately for the global
   model and for each conditioning stratum - each HMM regime, each trend-bias
   bucket, each volatility tercile. A model tuned for a quiet mean-reverting tape
   is not the model you want in a trending high-vol tape, and one averaged set of
   hyperparameters is a compromise that is optimal nowhere.

2. A ROUTER, NOT A MODEL. The output is a lookup from (regime, trend-bias) to the
   model that actually won on THAT cell out of sample. A specialist only replaces
   the global model where it beats it by more than one standard error, and only
   where the cell has enough samples to mean anything. Otherwise the global model
   is used. Specialisation has to earn its place.

3. THE OBJECTIVE IS NOT ACCURACY. Trials are ranked by purged out-of-fold
   sample-weighted AUC, then the 1-standard-error rule selects the SIMPLEST model
   within one SE of the best, tie-broken by net economic expectancy. Chasing the
   single highest score is how you fit noise.

4. EVERY TRIAL IS LOGGED. The trial count is an input to the Deflated Sharpe Ratio
   in Phase 5. Unlogged search is silent overfitting.

5. THE BASELINE IS THE ADVERSARY. Phase 2's archetype rules, INCLUDING their
   inverses, are the number to beat. A model that cannot beat a hand-written rule
   is reported as not beating a hand-written rule.

DEPENDENCIES
------------
Required : numpy, pandas, scikit-learn, scipy, joblib  (+ pyarrow for parquet)
Optional : lightgbm, xgboost, catboost  (extra GBDT families)
Optional : torch                        (TCN / GRU-Attention / Transformer tier)
No optuna needed - the TPE + successive-halving searcher is built in.

USAGE
-----
    python phase3_model_zoo.py --selftest
    python phase3_model_zoo.py                      # standard budget
    python phase3_model_zoo.py --budget thorough    # more trials, deep tier on
    python phase3_model_zoo.py --budget fast --books swing
"""

from __future__ import annotations

import argparse
import json
import logging
import math
import sys
import time
import warnings
from dataclasses import dataclass, field, asdict
from datetime import datetime
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")
try:                                    # keep third-party deprecation noise out of the log
    from sklearn.exceptions import ConvergenceWarning
    warnings.filterwarnings("ignore", category=ConvergenceWarning)
except Exception:
    pass
warnings.filterwarnings("ignore", category=FutureWarning, module=r"sklearn\..*")
# LightGBM records feature names even when fitted from a plain array, so every
# predict on a numpy matrix emitted a UserWarning. Harmless, and it drowned the log.
warnings.filterwarnings("ignore", message=".*does not have valid feature names.*")

from sklearn.ensemble import (HistGradientBoostingClassifier,
                              HistGradientBoostingRegressor,
                              ExtraTreesClassifier, RandomForestClassifier)
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.metrics import roc_auc_score
from sklearn.isotonic import IsotonicRegression
import joblib

HAVE = {}
for _lib in ("lightgbm", "xgboost", "catboost", "torch"):
    try:
        __import__(_lib)
        HAVE[_lib] = True
    except Exception:
        HAVE[_lib] = False
if HAVE["torch"]:
    import torch
    import torch.nn as nn

try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    HAVE_MPL = True
except Exception:
    HAVE_MPL = False

PALETTE = {"ink": "#1a1a1a", "grid": "#e2e2e2", "a": "#3b6ea5", "b": "#c46a3f",
           "c": "#4f8f6b", "d": "#8a5fa8", "warn": "#b3423f", "muted": "#9a9a9a"}


# ===========================================================================
# CONFIGURATION
# ===========================================================================

# The deep tier is OFF by default at every budget, and here is why. On the live
# intraday run it consumed 25,487s of a 29,300s job - 87% of the wall clock - and
# came last: TCN 0.5445, GRU-Attn 0.5312, Transformer 0.5624, against a random
# forest at 0.5764 that trained in 387s. With ~6,600 events and 60 features there
# is not enough data for sequence models to earn their capacity. Enable with
# --deep when you have more M15 history; the per-family time cap will still stop
# any single search from running away.
# ---------------------------------------------------------------------------
# WHY THE DEFAULT BUDGET IS NOW SMALL
# ---------------------------------------------------------------------------
# The 2026-08-18 run logged 2,198 tuning trials. Phase 5 then computed the
# expected maximum Sharpe of a search that size: SR* = 4.09 / 4.16 / 3.88 for
# the three books. The Sharpe ratios those books actually delivered out of
# sample were 0.52, 0.09 and 0.85 - so far under SR* that the Deflated Sharpe
# came out at 0.001, 0.000 and 0.003. In plain terms: search 2,200
# configurations and the best one will look good on the development set whether
# or not any edge exists, and Phase 3's PBO agreed (0.45 / 0.90 / 0.60).
#
# The fix is not a better model. It is a smaller search. `conservative` cuts the
# trial count by roughly 15x, which lowers SR* by about a quarter and makes
# whatever survives mean something. It will NOT turn a Sharpe of 0.5 into a
# Sharpe of 1.3 - nothing here will - but it stops the pipeline from
# manufacturing a number that cannot reproduce.
BUDGETS = {
    "conservative": dict(n_trials=12, sh_folds=2, deep=False, n_features=40,
                         seq_len=32, deep_epochs=12, n_seeds=1),
    "fast":     dict(n_trials=18, sh_folds=2, deep=False, n_features=40, seq_len=32,
                     deep_epochs=12, n_seeds=1),
    "standard": dict(n_trials=48, sh_folds=2, deep=False, n_features=60, seq_len=48,
                     deep_epochs=25, n_seeds=2),
    "thorough": dict(n_trials=120, sh_folds=3, deep=False, n_features=80, seq_len=64,
                     deep_epochs=45, n_seeds=3),
}


@dataclass
class Config:
    phase1_dir: Path = Path("results_phase1")
    phase2_dir: Path = Path("results_phase2")
    output_dir: Path = Path("results_phase3")
    budget: str = "standard"
    books: tuple = ("intraday", "medium", "swing")
    n_splits: int = 6
    embargo_pct: float = 0.01
    seed: int = 17
    # strata
    min_stratum_events: int = 300         # below this a cell cannot own a specialist
    promote_se_multiple: float = 1.0      # specialist must beat global by >= 1 SE
    n_bias_buckets: int = 3
    tune_vol_strata: bool = False         # regime + trend-bias are the mandate; vol
                                          # terciles are available with --tune-vol
    use_specialists: bool = True          # stratum specialists on/off
    conservative_families: tuple = ("logit", "hgb", "lgbm", "extratrees")
    spec_families: int = 2                # families re-tuned inside each stratum
    spec_trial_frac: float = 0.5          # stratum trial budget vs the global search
    # economics used inside the objective (refined properly in Phase 4)
    cost_bps: float = 6.0                 # round-trip spread+slippage assumption
    # Model selection and the net-expectancy gate are evaluated AT the operating
    # trade rate, so this must be the rate the book is actually traded at in Phase 4.
    # The intraday edge is real but concentrated in the top slice of signals: on the
    # OOF dev set the top ~500 signals net ~+9 bp/trade while the top ~800 dilute to
    # ~+3 bp. Selecting and gating the model at 12/wk optimised a diluted operating
    # point; 6/wk targets the slice where the edge actually lives. Frequency is
    # traded away for quality on purpose - the >=10 intraday/wk mandate is a target,
    # not a licence to trade below cost (see STRATEGY.md 5.6, 6.8c).
    target_trades_per_week: dict = field(
        default_factory=lambda: {"intraday": 6.0, "medium": 5.0, "swing": 4.0})
    # conformal
    conformal_alpha: float = 0.20         # 80% nominal coverage
    # deep tier
    deep_books: tuple = ("intraday",)     # swing is sample-limited by design
    # gates
    gate_min_auc: float = 0.53
    gate_min_lift_over_baseline: float = 0.015
    gate_max_ece: float = 0.06
    gate_conformal_tol: float = 0.05
    # H1 is gated on SKILL over the persistence forecast, not on R-squared. A
    # pooled R-squared is contaminated by drift in the volatility level between
    # time-ordered folds and can be negative for a genuinely useful model.
    gate_min_vol_r2: float = 0.30
    gate_min_vol_skill: float = 0.05
    finalist_auc_floor: float = 0.02   # a finalist must be within this of the best AUC
    max_family_seconds: float = 900.0     # wall-clock cap on any one family search
    gate_max_pbo: float = 0.40
    # A specialist whose OWN stratum search has a high PBO was selected by a
    # procedure that mostly fits noise, so it is demoted back to the global model
    # even if it cleared the 1-SE promotion bar. Beating the global model once, by
    # a procedure that beats it at random, is not evidence.
    demote_stratum_pbo: float = 0.60


LOG = logging.getLogger("phase3")


def setup_logging(outdir: Path) -> None:
    outdir.mkdir(parents=True, exist_ok=True)
    (outdir / "models").mkdir(exist_ok=True)
    LOG.setLevel(logging.INFO)
    LOG.handlers.clear()
    fmt = logging.Formatter("%(asctime)s | %(levelname)-7s | %(message)s", "%H:%M:%S")
    sh = logging.StreamHandler(sys.stdout); sh.setFormatter(fmt); LOG.addHandler(sh)
    fh = logging.FileHandler(outdir / "phase3_run.log", mode="w", encoding="utf-8")
    fh.setFormatter(fmt); LOG.addHandler(fh)


# ===========================================================================
# PURGED SPLITTING  (re-derived here so Phase 3 is self-contained and re-asserts)
# ===========================================================================

def purged_kfold(t0: np.ndarray, t1: np.ndarray, n_splits: int, embargo_pct: float):
    m = len(t0); idx = np.arange(m)
    bounds = np.linspace(0, m, n_splits + 1).astype(int)
    embargo = int(m * embargo_pct)
    folds = []
    for i in range(n_splits):
        a, b = bounds[i], bounds[i + 1]
        test = idx[a:b]
        if len(test) == 0:
            continue
        ts, te_ = t0[test].min(), t1[test].max()
        overlap = (t1 >= ts) & (t0 <= te_)
        train = idx[~overlap]
        train = train[(train < a) | (train >= min(b + embargo, m))]
        folds.append((train, test))
    return folds


def max_overlap(folds, t0, t1) -> int:
    worst = 0
    for tr, te in folds:
        if len(tr) == 0 or len(te) == 0:
            continue
        ts, te_ = t0[te].min(), t1[te].max()
        worst = max(worst, int(((t1[tr] >= ts) & (t0[tr] <= te_)).sum()))
    return worst


# ===========================================================================
# METRICS
# ===========================================================================

def wauc(y, p, w=None) -> float:
    y = np.asarray(y); p = np.asarray(p)
    if len(np.unique(y)) < 2:
        return 0.5
    try:
        return float(roc_auc_score(y, p, sample_weight=w))
    except Exception:
        return 0.5


def expected_calibration_error(y, p, w=None, bins: int = 12) -> float:
    w = np.ones(len(y)) if w is None else np.asarray(w)
    edges = np.quantile(p, np.linspace(0, 1, bins + 1))
    edges[0] -= 1e-9; edges[-1] += 1e-9
    b = np.digitize(p, edges[1:-1])
    tot = w.sum(); e = 0.0
    for k in range(bins):
        m = b == k
        if not m.any():
            continue
        e += (w[m].sum() / tot) * abs(np.average(y[m], weights=w[m]) - np.average(p[m], weights=w[m]))
    return float(e)


def economics(p: np.ndarray, ret_side: np.ndarray, t0: pd.Series, weeks: float,
              target_tpw: float, cost_bps: float) -> dict:
    """
    Turn probabilities into the only thing that matters: money, after costs.

    The take-threshold is set as the probability quantile that produces the target
    trade rate, so models are compared at EQUAL trade frequency instead of one
    model looking better simply by trading more.
    """
    n_take = max(10, int(round(target_tpw * weeks)))
    if n_take >= len(p):
        thr = -np.inf
    else:
        thr = float(np.quantile(p, 1.0 - n_take / len(p)))
    take = p >= thr
    if take.sum() < 5:
        return {"threshold": thr, "n_trades": int(take.sum()), "trades_per_week": 0.0,
                "hit_rate": 0.0, "mean_net": 0.0, "sharpe_per_trade": 0.0,
                "total_net": 0.0, "profit_factor": 0.0}
    r = ret_side[take] - cost_bps * 1e-4
    return {
        "threshold": float(thr), "n_trades": int(take.sum()),
        "trades_per_week": round(float(take.sum() / weeks), 2),
        "hit_rate": round(float((r > 0).mean()), 4),
        "mean_net": float(np.mean(r)),
        "sharpe_per_trade": float(np.mean(r) / (np.std(r) + 1e-12)),
        "total_net": float(np.sum(r)),
        "profit_factor": float(r[r > 0].sum() / max(-r[r < 0].sum(), 1e-12)),
    }


# ===========================================================================
# HYPERPARAMETER SEARCH  (TPE + successive halving, no optuna required)
# ===========================================================================

class TPESearcher:
    """
    Tree-structured Parzen Estimator, the algorithm behind Optuna's default
    sampler, implemented directly so this phase has no extra dependency.

    After `n_startup` random trials it splits history at the gamma-quantile of the
    objective, builds a kernel density over the GOOD parameter values and another
    over the BAD ones, and samples candidates that maximise l(x)/g(x). That ratio
    is the acquisition function - it concentrates search where good values have
    been seen and bad ones have not.

    Paired with successive halving: every trial is first scored on a small subset
    of folds and only promoted to the full purged CV if it is competitive. Most of
    the search budget therefore lands on configurations that deserve it.
    """

    def __init__(self, space: dict, seed: int = 0, n_startup: int = 8,
                 gamma: float = 0.25, n_candidates: int = 24):
        self.space = space
        self.rng = np.random.default_rng(seed)
        self.n_startup = n_startup
        self.gamma = gamma
        self.n_candidates = n_candidates
        self.X: list[dict] = []
        self.y: list[float] = []

    def _sample_one(self) -> dict:
        out = {}
        for k, spec in self.space.items():
            kind = spec[0]
            if kind == "int":
                lo, hi = spec[1], spec[2]
                log = len(spec) > 3 and spec[3]
                v = (math.exp(self.rng.uniform(math.log(lo), math.log(hi))) if log
                     else self.rng.uniform(lo, hi))
                out[k] = int(round(v))
            elif kind == "float":
                lo, hi = spec[1], spec[2]
                log = len(spec) > 3 and spec[3]
                out[k] = float(math.exp(self.rng.uniform(math.log(lo), math.log(hi)))
                               if log else self.rng.uniform(lo, hi))
            else:
                out[k] = spec[1][self.rng.integers(len(spec[1]))]
        return out

    @staticmethod
    def _kde_logpdf(vals: np.ndarray, x: float, lo: float, hi: float) -> float:
        if len(vals) == 0:
            return 0.0
        bw = max((hi - lo) / max(len(vals) ** 0.2 * 4.0, 1.0), (hi - lo) * 0.02, 1e-12)
        z = (x - vals) / bw
        return float(np.log(np.mean(np.exp(-0.5 * z ** 2)) / (bw * math.sqrt(2 * math.pi)) + 1e-300))

    def ask(self) -> dict:
        if len(self.y) < self.n_startup:
            return self._sample_one()
        order = np.argsort(self.y)[::-1]
        n_good = max(2, int(len(self.y) * self.gamma))
        good = [self.X[i] for i in order[:n_good]]
        bad = [self.X[i] for i in order[n_good:]] or good
        best, best_score = None, -np.inf
        for _ in range(self.n_candidates):
            cand = self._sample_one()
            score = 0.0
            for k, spec in self.space.items():
                if spec[0] == "cat":
                    gv = sum(1 for d in good if d[k] == cand[k]) + 1
                    bv = sum(1 for d in bad if d[k] == cand[k]) + 1
                    score += math.log(gv / len(good)) - math.log(bv / len(bad))
                else:
                    lo, hi = float(spec[1]), float(spec[2])
                    gv = np.array([float(d[k]) for d in good])
                    bv = np.array([float(d[k]) for d in bad])
                    score += (self._kde_logpdf(gv, float(cand[k]), lo, hi)
                              - self._kde_logpdf(bv, float(cand[k]), lo, hi))
            if score > best_score:
                best, best_score = cand, score
        return best or self._sample_one()

    def tell(self, params: dict, score: float) -> None:
        self.X.append(params)
        self.y.append(float(score) if np.isfinite(score) else -1e9)


# ===========================================================================
# MODEL REGISTRY
# ===========================================================================

def _pipe(est):
    return Pipeline([("imp", SimpleImputer(strategy="median")),
                     ("sc", StandardScaler()), ("est", est)])


def build_model(name: str, p: dict, seed: int):
    if name == "hgb":
        return HistGradientBoostingClassifier(
            max_iter=p["max_iter"], learning_rate=p["lr"], max_depth=p["max_depth"],
            min_samples_leaf=p["min_leaf"], l2_regularization=p["l2"],
            max_leaf_nodes=p["max_leaves"], early_stopping=False, random_state=seed)
    if name == "extratrees":
        return ExtraTreesClassifier(
            n_estimators=p["n_est"], max_depth=p["max_depth"],
            min_samples_leaf=p["min_leaf"], max_features=p["max_features"],
            n_jobs=-1, random_state=seed)
    if name == "randomforest":
        return RandomForestClassifier(
            n_estimators=p["n_est"], max_depth=p["max_depth"],
            min_samples_leaf=p["min_leaf"], max_features=p["max_features"],
            n_jobs=-1, random_state=seed)
    if name == "logit":
        # penalty= is deprecated in scikit-learn 1.8; L2 is the default, and
        # passing it explicitly emitted a FutureWarning on every single fit.
        return _pipe(LogisticRegression(C=p["C"], solver="lbfgs", max_iter=2000,
                                        random_state=seed))
    if name == "mlp":
        return _pipe(MLPClassifier(
            hidden_layer_sizes=tuple([p["width"]] * p["depth"]), alpha=p["alpha"],
            learning_rate_init=p["lr"], max_iter=p["max_iter"], early_stopping=False,
            random_state=seed))
    if name == "lgbm" and HAVE["lightgbm"]:
        import lightgbm as lgb
        return lgb.LGBMClassifier(
            n_estimators=p["n_est"], learning_rate=p["lr"], num_leaves=p["num_leaves"],
            min_child_samples=p["min_leaf"], subsample=p["subsample"], subsample_freq=1,
            colsample_bytree=p["colsample"], reg_lambda=p["l2"], verbose=-1,
            n_jobs=-1, random_state=seed)
    if name == "xgb" and HAVE["xgboost"]:
        import xgboost as xgb
        return xgb.XGBClassifier(
            n_estimators=p["n_est"], learning_rate=p["lr"], max_depth=p["max_depth"],
            min_child_weight=p["min_child"], subsample=p["subsample"],
            colsample_bytree=p["colsample"], reg_lambda=p["l2"], n_jobs=-1,
            eval_metric="logloss", random_state=seed, tree_method="hist")
    if name == "catboost" and HAVE["catboost"]:
        from catboost import CatBoostClassifier
        return CatBoostClassifier(
            iterations=p["n_est"], learning_rate=p["lr"], depth=p["max_depth"],
            l2_leaf_reg=p["l2"], verbose=0, random_seed=seed, allow_writing_files=False)
    raise ValueError(f"unknown or unavailable model '{name}'")


SPACES = {
    "hgb": {"max_iter": ("int", 60, 600, True), "lr": ("float", 0.01, 0.3, True),
            "max_depth": ("int", 2, 8), "min_leaf": ("int", 10, 200, True),
            "l2": ("float", 1e-3, 30.0, True), "max_leaves": ("int", 6, 63, True)},
    "extratrees": {"n_est": ("int", 100, 700, True), "max_depth": ("int", 3, 20),
                   "min_leaf": ("int", 5, 150, True),
                   "max_features": ("cat", ["sqrt", "log2", 0.3, 0.6])},
    "randomforest": {"n_est": ("int", 100, 600, True), "max_depth": ("int", 3, 18),
                     "min_leaf": ("int", 5, 150, True),
                     "max_features": ("cat", ["sqrt", "log2", 0.3])},
    "logit": {"C": ("float", 1e-4, 30.0, True)},
    "mlp": {"width": ("int", 16, 96, True), "depth": ("int", 1, 2),
            "alpha": ("float", 1e-5, 1.0, True), "lr": ("float", 1e-3, 0.03, True),
            "max_iter": ("int", 60, 220, True)},
    "lgbm": {"n_est": ("int", 60, 700, True), "lr": ("float", 0.01, 0.3, True),
             "num_leaves": ("int", 6, 96, True), "min_leaf": ("int", 10, 200, True),
             "subsample": ("float", 0.5, 1.0), "colsample": ("float", 0.4, 1.0),
             "l2": ("float", 1e-3, 30.0, True)},
    "xgb": {"n_est": ("int", 60, 700, True), "lr": ("float", 0.01, 0.3, True),
            "max_depth": ("int", 2, 9), "min_child": ("float", 1.0, 60.0, True),
            "subsample": ("float", 0.5, 1.0), "colsample": ("float", 0.4, 1.0),
            "l2": ("float", 1e-3, 30.0, True)},
    "catboost": {"n_est": ("int", 100, 700, True), "lr": ("float", 0.01, 0.3, True),
                 "max_depth": ("int", 3, 8), "l2": ("float", 1.0, 30.0, True)},
}
# Complexity rank drives the 1-SE rule: among statistically indistinguishable
# models we keep the simplest, because simpler generalises and is easier to trust.
COMPLEXITY = {"logit": 0, "extratrees": 1, "randomforest": 1, "hgb": 2,
              "lgbm": 2, "xgb": 2, "catboost": 2, "mlp": 3,
              "tcn": 4, "gru_attn": 4, "transformer": 5,
              "lstm": 4, "cnn_lstm": 5, "enc_dec": 5}

# every sequence family, in one place so the guards cannot drift out of sync
DEEP_FAMILIES = ("tcn", "lstm", "gru_attn", "cnn_lstm", "enc_dec", "transformer")


# Restrict the family list with --families. Every configuration evaluated is a real
# statistical cost: the Deflated Sharpe Ratio in Phase 5 benchmarks the result
# against the expected MAXIMUM of N trials, so searching 8 families x 3 books
# (2,208 trials) raises the bar the strategy must clear. Searching only families
# that have earned their place is not cherry-picking - it is declining to pay for
# lottery tickets. What WOULD be cherry-picking is choosing the family after seeing
# its out-of-sample result, so the restriction must be decided up front.
FAMILY_FILTER: list[str] | None = None


def available_models() -> list[str]:
    base = ["logit", "extratrees", "randomforest", "hgb", "mlp"]
    for lib, nm in (("lightgbm", "lgbm"), ("xgboost", "xgb"), ("catboost", "catboost")):
        if HAVE[lib]:
            base.append(nm)
    if FAMILY_FILTER:
        keep = [m for m in base if m in FAMILY_FILTER]
        return keep or base
    return base


# ===========================================================================
# DEEP SEQUENCE TIER  (optional - requires torch)
# ===========================================================================

if HAVE["torch"]:

    class CausalConv1d(nn.Module):
        """Left-padded convolution. A centred kernel would read the future."""
        def __init__(self, cin, cout, k, dilation):
            super().__init__()
            self.pad = (k - 1) * dilation
            self.conv = nn.Conv1d(cin, cout, k, dilation=dilation)

        def forward(self, x):
            return self.conv(nn.functional.pad(x, (self.pad, 0)))

    class TCN(nn.Module):
        def __init__(self, n_feat, width=64, levels=4, k=3, dropout=0.15):
            super().__init__()
            layers, cin = [], n_feat
            for i in range(levels):
                layers += [CausalConv1d(cin, width, k, 2 ** i), nn.GELU(),
                           nn.GroupNorm(1, width), nn.Dropout(dropout)]
                cin = width
            self.body = nn.Sequential(*layers)
            self.head = nn.Linear(width, 1)

        def forward(self, x):                     # x: (B, T, F)
            h = self.body(x.transpose(1, 2))      # (B, C, T)
            return self.head(h[:, :, -1]).squeeze(-1)

    class GRUAttn(nn.Module):
        def __init__(self, n_feat, width=64, layers=1, dropout=0.15):
            super().__init__()
            self.rnn = nn.GRU(n_feat, width, layers, batch_first=True,
                              dropout=dropout if layers > 1 else 0.0)
            self.att = nn.Linear(width, 1)
            self.head = nn.Linear(width, 1)
            self.do = nn.Dropout(dropout)

        def forward(self, x):
            h, _ = self.rnn(x)
            a = torch.softmax(self.att(h).squeeze(-1), dim=1).unsqueeze(-1)
            return self.head(self.do((h * a).sum(1))).squeeze(-1)

    class SeqTransformer(nn.Module):
        def __init__(self, n_feat, width=64, heads=4, layers=2, dropout=0.15):
            super().__init__()
            self.inp = nn.Linear(n_feat, width)
            self.pos = nn.Parameter(torch.randn(1, 512, width) * 0.02)
            enc = nn.TransformerEncoderLayer(width, heads, width * 2, dropout,
                                             batch_first=True, norm_first=True)
            self.enc = nn.TransformerEncoder(enc, layers)
            self.head = nn.Linear(width, 1)

        def forward(self, x):
            T = x.shape[1]
            h = self.inp(x) + self.pos[:, :T]
            mask = torch.triu(torch.ones(T, T, device=x.device, dtype=torch.bool), 1)
            h = self.enc(h, mask=mask)            # causal mask - no peeking forward
            return self.head(h[:, -1]).squeeze(-1)

    class LSTMAttn(nn.Module):
        """
        LSTM with additive attention over the lookback.

        The gated cell state is the point: a GRU couples its forget and input gates,
        an LSTM keeps them separate, which lets it hold a level (a volatility regime)
        while still reacting to a shock. Attention over the sequence means the head
        reads a weighted summary of the whole window instead of only the last state.
        """
        def __init__(self, n_feat, width=64, layers=1, dropout=0.15):
            super().__init__()
            self.rnn = nn.LSTM(n_feat, width, layers, batch_first=True,
                               dropout=dropout if layers > 1 else 0.0)
            self.att = nn.Linear(width, 1)
            self.head = nn.Linear(width, 1)
            self.do = nn.Dropout(dropout)

        def forward(self, x):
            h, _ = self.rnn(x)
            a = torch.softmax(self.att(h).squeeze(-1), dim=1).unsqueeze(-1)
            return self.head(self.do((h * a).sum(1))).squeeze(-1)

    class CNNLSTM(nn.Module):
        """
        Multi-scale causal CNN front end feeding an LSTM.

        The convolutions act as learned band-pass filters over the lookback - short
        kernels pick up impulses, long ones pick up drift - and the LSTM integrates
        the resulting multi-scale representation over time. Every convolution is
        LEFT-PADDED so no output position can see a future input; that is the same
        causality contract Phase 1 enforces on its rolling features.
        """
        def __init__(self, n_feat, width=48, kernels=(3, 5, 9), lstm_width=64,
                     dropout=0.15):
            super().__init__()
            self.convs = nn.ModuleList([CausalConv1d(n_feat, width, k, 1)
                                        for k in kernels])
            self.norm = nn.GroupNorm(1, width * len(kernels))
            self.rnn = nn.LSTM(width * len(kernels), lstm_width, 1, batch_first=True)
            self.head = nn.Linear(lstm_width, 1)
            self.do = nn.Dropout(dropout)

        def forward(self, x):
            z = x.transpose(1, 2)                            # (B, F, T)
            z = torch.cat([torch.nn.functional.gelu(c(z)) for c in self.convs], dim=1)
            z = self.norm(z).transpose(1, 2)                 # (B, T, C)
            h, _ = self.rnn(z)
            return self.head(self.do(h[:, -1])).squeeze(-1)

    class EncoderDecoder(nn.Module):
        """
        Sequence-to-one encoder-decoder with Bahdanau-style attention.

        A bidirectional encoder would leak - reading the window backwards lets an
        early position see a later one - so the encoder is UNIDIRECTIONAL. The
        decoder emits a single step, attending over the encoder states, which is the
        seq2seq formulation reduced to the one prediction we actually need.
        """
        def __init__(self, n_feat, width=64, layers=1, dropout=0.15):
            super().__init__()
            self.enc = nn.GRU(n_feat, width, layers, batch_first=True,
                              dropout=dropout if layers > 1 else 0.0)
            self.dec = nn.GRUCell(width, width)
            self.Wa = nn.Linear(width, width)
            self.Ua = nn.Linear(width, width)
            self.va = nn.Linear(width, 1)
            self.head = nn.Linear(width * 2, 1)
            self.do = nn.Dropout(dropout)

        def forward(self, x):
            enc_out, hN = self.enc(x)                        # (B, T, W)
            s = hN[-1]                                       # decoder init state
            e = self.va(torch.tanh(self.Wa(enc_out) + self.Ua(s).unsqueeze(1)))
            a = torch.softmax(e.squeeze(-1), dim=1).unsqueeze(-1)
            ctx = (enc_out * a).sum(1)                        # attention context
            s2 = self.dec(ctx, s)                             # one decode step
            return self.head(self.do(torch.cat([s2, ctx], dim=-1))).squeeze(-1)

    DEEP_SPACES = {
        "tcn": {"width": ("int", 24, 128, True), "levels": ("int", 2, 5),
                "dropout": ("float", 0.0, 0.4), "lr": ("float", 3e-4, 8e-3, True),
                "wd": ("float", 1e-6, 1e-2, True)},
        "lstm": {"width": ("int", 24, 128, True), "layers": ("int", 1, 2),
                 "dropout": ("float", 0.0, 0.4), "lr": ("float", 3e-4, 8e-3, True),
                 "wd": ("float", 1e-6, 1e-2, True)},
        "cnn_lstm": {"width": ("int", 16, 64, True), "lstm_width": ("int", 24, 96, True),
                     "dropout": ("float", 0.0, 0.4), "lr": ("float", 3e-4, 8e-3, True),
                     "wd": ("float", 1e-6, 1e-2, True)},
        "enc_dec": {"width": ("int", 24, 96, True), "layers": ("int", 1, 2),
                    "dropout": ("float", 0.0, 0.4), "lr": ("float", 3e-4, 8e-3, True),
                    "wd": ("float", 1e-6, 1e-2, True)},
        "gru_attn": {"width": ("int", 24, 128, True), "layers": ("int", 1, 2),
                     "dropout": ("float", 0.0, 0.4), "lr": ("float", 3e-4, 8e-3, True),
                     "wd": ("float", 1e-6, 1e-2, True)},
        "transformer": {"width": ("int", 32, 96, True), "heads": ("cat", [2, 4]),
                        "layers": ("int", 1, 3), "dropout": ("float", 0.0, 0.4),
                        "lr": ("float", 2e-4, 5e-3, True), "wd": ("float", 1e-6, 1e-2, True)},
    }

    def build_deep(name, p, n_feat, seed):
        torch.manual_seed(seed)
        if name == "tcn":
            return TCN(n_feat, p["width"], p["levels"], dropout=p["dropout"])
        if name == "gru_attn":
            return GRUAttn(n_feat, p["width"], p["layers"], p["dropout"])
        if name == "lstm":
            return LSTMAttn(n_feat, p["width"], p["layers"], p["dropout"])
        if name == "cnn_lstm":
            return CNNLSTM(n_feat, p["width"], (3, 5, 9), p["lstm_width"], p["dropout"])
        if name == "enc_dec":
            return EncoderDecoder(n_feat, p["width"], p["layers"], p["dropout"])
        # nn.TransformerEncoderLayer REQUIRES d_model % nhead == 0. Sampling width
        # freely from [32,96] meant most (width, heads) pairs raised, the fold was
        # skipped, and the trial was dropped without a word - 27 of 48 transformer
        # trials vanished that way. Snap the width to a valid multiple instead.
        heads = int(p["heads"])
        width = max(heads, int(round(p["width"] / heads)) * heads)
        return SeqTransformer(n_feat, width, heads, p["layers"], p["dropout"])

    def fit_predict_deep(name, p, Xtr, ytr, wtr, Xte, epochs, seed):
        dev = "cuda" if torch.cuda.is_available() else "cpu"
        model = build_deep(name, p, Xtr.shape[2], seed).to(dev)
        opt = torch.optim.AdamW(model.parameters(), lr=p["lr"], weight_decay=p["wd"])
        xb = torch.tensor(Xtr, dtype=torch.float32)
        yb = torch.tensor(ytr, dtype=torch.float32)
        wb = torch.tensor(wtr / wtr.mean(), dtype=torch.float32)
        n, bs = len(xb), 256
        sched = torch.optim.lr_scheduler.OneCycleLR(
            opt, max_lr=p["lr"], total_steps=max(1, epochs * math.ceil(n / bs)))
        lossf = nn.BCEWithLogitsLoss(reduction="none")
        g = torch.Generator().manual_seed(seed)
        model.train()
        for _ in range(epochs):
            perm = torch.randperm(n, generator=g)
            for i in range(0, n, bs):
                j = perm[i:i + bs]
                opt.zero_grad()
                out = model(xb[j].to(dev))
                loss = (lossf(out, yb[j].to(dev)) * wb[j].to(dev)).mean()
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step(); sched.step()
        model.eval()
        outs = []
        with torch.no_grad():
            xt = torch.tensor(Xte, dtype=torch.float32)
            for i in range(0, len(xt), 1024):
                outs.append(torch.sigmoid(model(xt[i:i + 1024].to(dev))).cpu().numpy())
        return np.concatenate(outs) if outs else np.zeros(len(Xte)), model


# ===========================================================================
# DATA ASSEMBLY
# ===========================================================================

def _read(base: Path) -> pd.DataFrame | None:
    for p in (base.with_suffix(".parquet"), Path(str(base) + ".csv.gz")):
        if p.exists():
            return pd.read_parquet(p) if p.suffix == ".parquet" else pd.read_csv(p)
    return None


def load_book(cfg: Config, book: str):
    feats = _read(cfg.phase1_dir / f"feature_store_{book}")
    ev = _read(cfg.phase2_dir / f"events_{book}")
    if feats is None or ev is None:
        raise FileNotFoundError(f"missing Phase 1/2 artefacts for '{book}'")
    feats["datetime"] = pd.to_datetime(feats["datetime"])
    ev["t0"] = pd.to_datetime(ev["t0"]); ev["t1"] = pd.to_datetime(ev["t1"])

    health = cfg.phase1_dir / f"feature_health_{book}.csv"
    drop = set()
    if health.exists():
        h = pd.read_csv(health)
        drop = set(h.loc[~h["usable"], "feature"])
    clusters = None
    cp = cfg.phase1_dir / f"correlation_clusters_{book}.csv"
    if cp.exists():
        clusters = pd.read_csv(cp)

    leak = {"datetime", "decision_time", "open", "high", "low", "close", "volume"}
    cols = [c for c in feats.columns
            if c not in drop and c not in leak and not c.endswith("__available_at")
            and np.issubdtype(feats[c].dtype, np.number)]

    idx = ev["t0_idx"].to_numpy()
    X = feats.iloc[idx][cols].reset_index(drop=True)
    dev_mask = ev["vault"].to_numpy() == 0
    return X, ev, cols, clusters, feats


def select_features(X: pd.DataFrame, y: np.ndarray, w: np.ndarray,
                    clusters: pd.DataFrame | None, n_keep: int,
                    seed: int) -> list[str]:
    """
    Cluster-then-rank selection, computed on TRAINING ROWS ONLY.

    With ~650 features that are heavily co-linear, plain importance ranking hits
    the substitution effect: ten copies of the same signal split the credit and
    all rank mid-table, while a unique but weaker feature outranks them. So we
    take at most one representative per Phase 1 correlation cluster, then rank
    the survivors by a fast weighted importance.
    """
    cols = list(X.columns)
    Xv = X.to_numpy(dtype=np.float32)
    Xv = np.nan_to_num(Xv, nan=0.0, posinf=0.0, neginf=0.0)
    est = ExtraTreesClassifier(n_estimators=120, max_depth=8, min_samples_leaf=25,
                               n_jobs=-1, random_state=seed)
    est.fit(Xv, y, sample_weight=w)
    imp = pd.Series(est.feature_importances_, index=cols)

    if clusters is not None and "cluster" in clusters.columns:
        cl = clusters.set_index("feature")["cluster"].to_dict()
        best_per_cluster: dict = {}
        for c in cols:
            k = cl.get(c, f"_solo_{c}")
            if k not in best_per_cluster or imp[c] > imp[best_per_cluster[k]]:
                best_per_cluster[k] = c
        pool = list(best_per_cluster.values())
    else:
        pool = cols
    return list(imp[pool].sort_values(ascending=False).head(n_keep).index)


def build_sequences(feats: pd.DataFrame, cols: list[str], t0_idx: np.ndarray,
                    seq_len: int) -> np.ndarray:
    """(n_events, seq_len, n_feat) lookback tensor ending AT the event bar."""
    M = np.nan_to_num(feats[cols].to_numpy(np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    mu, sd = M.mean(0), M.std(0) + 1e-8
    M = (M - mu) / sd
    n, F = len(t0_idx), len(cols)
    out = np.zeros((n, seq_len, F), dtype=np.float32)
    for i, t in enumerate(t0_idx):
        a = max(0, t - seq_len + 1)
        blk = M[a:t + 1]
        out[i, seq_len - len(blk):] = blk
    return out


# ===========================================================================
# STRATA:  regime / trend-bias / volatility
# ===========================================================================

def build_strata(ev: pd.DataFrame, X: pd.DataFrame, cfg: Config) -> pd.DataFrame:
    """
    The conditioning cells that hyperparameters are tuned within.

    regime  - the Phase 2 HMM state (what kind of market)
    bias    - cross-timeframe alignment tercile (which way the higher TFs lean)
    vol     - realised-volatility tercile (how violent it is)

    Terciles are computed on the DEVELOPMENT set only and stored as fixed edges,
    so the same boundaries apply to the vault later without re-fitting on it.
    """
    out = pd.DataFrame(index=ev.index)
    out["regime"] = ev["regime"].to_numpy() if "regime" in ev.columns else 0

    bias_col = next((c for c in ("align_score", "align_strength") if c in X.columns), None)
    if bias_col is None:
        bias_col = next((c for c in X.columns if c.startswith("trend_strength")), None)
    if bias_col is not None:
        v = X[bias_col].to_numpy(float)
        dev = ev["vault"].to_numpy() == 0
        q = np.nanquantile(v[dev], [1 / 3, 2 / 3])
        out["bias"] = np.digitize(v, q)
        out.attrs["bias_col"] = bias_col
        out.attrs["bias_edges"] = [float(x) for x in q]
    else:
        out["bias"] = 1

    vol_col = next((c for c in X.columns if c.startswith("rvol_")), None)
    if vol_col is not None:
        v = X[vol_col].to_numpy(float)
        dev = ev["vault"].to_numpy() == 0
        q = np.nanquantile(v[dev], [1 / 3, 2 / 3])
        out["vol"] = np.digitize(v, q)
        out.attrs["vol_col"] = vol_col
        out.attrs["vol_edges"] = [float(x) for x in q]
    else:
        out["vol"] = 1
    return out


def stratum_masks(strata: pd.DataFrame, cfg: Config) -> dict:  # noqa: D401
    m = {"global": np.ones(len(strata), dtype=bool)}
    for k in sorted(strata["regime"].unique()):
        m[f"regime_{int(k)}"] = (strata["regime"] == k).to_numpy()
    names = {0: "down", 1: "flat", 2: "up"}
    for k in sorted(strata["bias"].unique()):
        m[f"bias_{names.get(int(k), k)}"] = (strata["bias"] == k).to_numpy()
    if cfg.tune_vol_strata:
        vnames = {0: "low", 1: "mid", 2: "high"}
        for k in sorted(strata["vol"].unique()):
            m[f"vol_{vnames.get(int(k), k)}"] = (strata["vol"] == k).to_numpy()
    return m


# ===========================================================================
# CORE:  tune one (model, stratum) pair on purged folds
# ===========================================================================

_OOF_CACHE: dict = {}


def clear_oof_cache() -> None:
    _OOF_CACHE.clear()


def oof_predict(name: str, params: dict, Xv: np.ndarray, y: np.ndarray, w: np.ndarray,
                folds, fold_subset, seed: int, seq: np.ndarray | None = None,
                epochs: int = 20, smask: np.ndarray | None = None,
                scope: str = "global", boost: float = 1.0
                ) -> tuple[np.ndarray, np.ndarray]:
    """
    Out-of-fold probabilities on the requested folds. Returns (pred, evaluated_mask).

    Memoised on (model, params, folds): stratum tuning and the router request the
    same fits repeatedly, and a cache turns an O(strata x families) cost into
    O(distinct configurations).
    """
    ck = (name, json.dumps(params, sort_keys=True, default=str), tuple(fold_subset),
          seed, scope, round(float(boost), 3),
          None if smask is None else int(smask.sum()))
    if ck in _OOF_CACHE:
        c = _OOF_CACHE[ck]
        return c.copy(), ~np.isnan(c)
    p = np.full(len(y), np.nan)
    mp = {k: v for k, v in params.items() if not k.startswith("_")}
    for fi in fold_subset:
        tr, te = folds[fi]
        wtr = w
        # A "specialist" that trains on all data and is merely SELECTED on a
        # stratum is not a specialist. scope controls what it actually learns on:
        #   global   - train on everything (the original behaviour)
        #   stratum  - train only on in-stratum rows
        #   weighted - train on everything with in-stratum rows up-weighted
        if smask is not None and scope != "global":
            if scope == "stratum":
                sub = tr[smask[tr]]
                # A stratum can be big enough overall (>= min_stratum_events) and
                # still leave almost nothing in a given purged fold. The old code
                # then skipped the fold, every fold went empty, and the whole trial
                # was discarded: swing/bias_down burned 24 of 24 trials on both
                # families that way, twice, and logged it as a parameter-space
                # problem. It is not - it is a sample-size problem, and the right
                # response is to widen the training set for THAT fold rather than
                # throw the configuration away.
                if len(sub) >= 60:
                    tr = sub
                else:
                    wtr = w.copy()
                    wtr[smask] = wtr[smask] * max(boost, 5.0)
            else:
                wtr = w.copy()
                wtr[smask] = wtr[smask] * boost
        if len(tr) < 60 or len(te) < 20 or len(np.unique(y[tr])) < 2:
            continue
        try:
            if name in DEEP_FAMILIES:
                pr, _ = fit_predict_deep(name, mp, seq[tr], y[tr], wtr[tr],
                                         seq[te], epochs, seed)
            else:
                mdl = build_model(name, mp, seed)
                mdl.fit(Xv[tr], y[tr], **({"est__sample_weight": wtr[tr]}
                                          if isinstance(mdl, Pipeline) else
                                          {"sample_weight": wtr[tr]}))
                pr = mdl.predict_proba(Xv[te])[:, 1]
            p[te] = pr
        except Exception as e:
            LOG.debug(f"      fold {fi} {name} failed: {type(e).__name__}: {e}")
    if len(_OOF_CACHE) < 4000:
        _OOF_CACHE[ck] = p.copy()
    return p, ~np.isnan(p)


def tune(name: str, Xv: np.ndarray, y: np.ndarray, w: np.ndarray, ret: np.ndarray,
         t0: pd.Series, folds, mask: np.ndarray, cfg: Config, bud: dict,
         book: str, stratum: str, seq=None, trial_log: list | None = None) -> dict:
    """
    Search hyperparameters for one model family within one stratum.

    Successive halving: score on `sh_folds` first, promote only the competitive
    configurations to the full purged CV. Selection is the 1-SE rule - among all
    trials within one standard error of the best AUC, take the simplest, breaking
    remaining ties on net expectancy.
    """
    space = dict(SPACES[name] if name in SPACES else DEEP_SPACES[name])
    is_stratum = stratum != "global"
    if is_stratum:
        # HOW the model trains is itself a hyperparameter for a specialist.
        space["_scope"] = ("cat", ["global", "stratum", "weighted"])
        space["_boost"] = ("float", 1.5, 25.0, True)
    s = TPESearcher(space, seed=cfg.seed, n_startup=max(6, bud["n_trials"] // 5))
    t_family_start = time.perf_counter()
    n_failed = 0
    weeks = max(1.0, (t0.max() - t0.min()).days / 7.0)
    n_folds = len(folds)
    sub = list(range(min(bud["sh_folds"], n_folds)))
    results = []
    promo_bar = -np.inf

    for t in range(bud["n_trials"]):
        if time.perf_counter() - t_family_start > cfg.max_family_seconds:
            LOG.info(f"      {name}/{stratum}: hit the {cfg.max_family_seconds}s family "
                     f"budget after {t} trials - stopping this search early")
            break
        params = s.ask()
        scope = params.get("_scope", "global")
        boost = float(params.get("_boost", 1.0))
        p1, m1 = oof_predict(name, params, Xv, y, w, folds, sub, cfg.seed, seq,
                             bud["deep_epochs"] // 2, mask if is_stratum else None,
                             scope, boost)
        sel = m1 & mask
        if sel.sum() < 40:
            s.tell(params, -1e9)
            n_failed += 1
            continue
        a1 = wauc(y[sel], p1[sel], w[sel])
        promoted = a1 >= promo_bar
        auc, econ, cover = a1, None, int(sel.sum())
        fold_aucs = None
        if promoted:
            rest = [f for f in range(n_folds) if f not in sub]
            p2, m2 = oof_predict(name, params, Xv, y, w, folds, rest, cfg.seed, seq,
                                 bud["deep_epochs"], mask if is_stratum else None,
                                 scope, boost)
            pf = np.where(np.isnan(p1), p2, p1)
            mf = (~np.isnan(pf)) & mask
            if mf.sum() >= 40:
                auc = wauc(y[mf], pf[mf], w[mf])
                econ = economics(pf[mf], ret[mf], t0[mf], weeks,
                                 cfg.target_trades_per_week[book], cfg.cost_bps)
                cover = int(mf.sum())
                # Per-fold AUC is free here and is exactly the matrix CSCV needs
                # to estimate the Probability of Backtest Overfitting. Computing
                # it later would mean refitting every configuration.
                fa = []
                for _, te_ix in folds:
                    sub_m = mf[te_ix]
                    if sub_m.sum() > 25 and len(np.unique(y[te_ix][sub_m])) > 1:
                        fa.append(round(float(wauc(y[te_ix][sub_m], pf[te_ix][sub_m],
                                                   w[te_ix][sub_m])), 5))
                    else:
                        fa.append(float("nan"))
                fold_aucs = fa
        s.tell(params, auc)
        rec = {"book": book, "stratum": stratum, "model": name, "trial": t,
               "auc": round(float(auc), 5), "n_eval": cover, "promoted": bool(promoted),
               "sharpe": round(float(econ["sharpe_per_trade"]), 5) if econ else np.nan,
               "mean_net": float(econ["mean_net"]) if econ else np.nan,
               "fold_aucs": json.dumps(fold_aucs) if fold_aucs else "",
               "params": json.dumps(params, default=str)}
        results.append(rec)
        if trial_log is not None:
            trial_log.append(rec)
        done = [r["auc"] for r in results if r["promoted"]]
        if len(done) >= 4:
            promo_bar = float(np.quantile(done, 0.45))

    if n_failed:
        LOG.warning(f"      {name}/{stratum}: {n_failed} of {n_failed+len(results)} "
                    f"trials produced too few evaluable predictions and were discarded "
                    f"- check the parameter space for invalid combinations")
    full = [r for r in results if r["promoted"] and np.isfinite(r["auc"])]
    if not full:
        return {"model": name, "stratum": stratum, "auc": 0.5, "params": {},
                "n_trials": len(results), "n_failed": n_failed, "ok": False}
    best_auc = max(r["auc"] for r in full)
    n_eff = max(1, int(np.median([r["n_eval"] for r in full])))
    se = math.sqrt(max(best_auc * (1 - best_auc), 0.01) / n_eff)
    within = [r for r in full if r["auc"] >= best_auc - cfg.promote_se_multiple * se]
    within.sort(key=lambda r: (COMPLEXITY.get(r["model"], 9),
                               -(r["sharpe"] if np.isfinite(r["sharpe"]) else -9)))
    pick = within[0]
    return {"model": name, "stratum": stratum, "auc": pick["auc"], "best_auc": best_auc,
            "se": se, "sharpe": pick["sharpe"], "mean_net": pick["mean_net"],
            "params": json.loads(pick["params"]), "n_trials": len(results),
            "n_failed": n_failed, "n_within_1se": len(within),
            "n_eval": pick["n_eval"], "ok": True}


def calibrate_oof(p_raw: np.ndarray, y: np.ndarray, w: np.ndarray, folds) -> tuple:
    """
    Cross-fitted probability calibration that is allowed to decline.

    Isotonic regression is the usual choice, but on a few thousand samples it
    overfits the training fold and can make calibration WORSE - it did here,
    ECE 0.040 -> 0.070. So we fit isotonic AND Platt scaling, measure the
    out-of-fold ECE of each against the raw scores, and keep whichever is
    actually best. A calibration step that does not improve calibration is not
    kept just because the textbook says to apply one.
    """
    cands = {"raw": p_raw.copy()}
    for method in ("isotonic", "platt"):
        p = np.full(len(y), np.nan)
        for tr, te in folds:
            try:
                if method == "isotonic":
                    m = IsotonicRegression(out_of_bounds="clip")
                    m.fit(p_raw[tr], y[tr], sample_weight=w[tr])
                    p[te] = m.predict(p_raw[te])
                else:
                    z = np.log(np.clip(p_raw, 1e-6, 1 - 1e-6) /
                               (1 - np.clip(p_raw, 1e-6, 1 - 1e-6)))
                    m = LogisticRegression(C=1e6, max_iter=1000)
                    m.fit(z[tr].reshape(-1, 1), y[tr], sample_weight=w[tr])
                    p[te] = m.predict_proba(z[te].reshape(-1, 1))[:, 1]
            except Exception:
                p[te] = p_raw[te]
        cands[method] = np.nan_to_num(p, nan=0.5)
    eces = {k: expected_calibration_error(y, v, w) for k, v in cands.items()}
    best = min(eces, key=eces.get)
    return cands[best], best, eces


# ===========================================================================
# CONFORMAL PREDICTION  (Mondrian, conditioned on regime)
# ===========================================================================

def mondrian_conformal(p: np.ndarray, y: np.ndarray, groups: np.ndarray,
                       alpha: float) -> tuple[np.ndarray, dict]:
    """
    Split-conformal prediction sets with per-regime (Mondrian) calibration.

    Guarantees marginal coverage >= 1-alpha within each group under exchangeability.
    When the set contains BOTH classes the model is formally saying "I don't know"
    and Phase 4 abstains. Knowing when not to trade is most of the edge.
    """
    n = len(p)
    half = np.zeros(n, dtype=bool); half[::2] = True     # calibration half
    sets = np.zeros((n, 2), dtype=bool)
    qs = {}
    for g in np.unique(groups):
        gm = groups == g
        cal = gm & half
        te = gm & ~half
        if cal.sum() < 30:
            cal, te = gm, gm
        score1 = 1 - p[cal & (y == 1)] if (cal & (y == 1)).any() else np.array([1.0])
        score0 = p[cal & (y == 0)] if (cal & (y == 0)).any() else np.array([1.0])
        k1 = float(np.quantile(score1, min(1.0, 1 - alpha)))
        k0 = float(np.quantile(score0, min(1.0, 1 - alpha)))
        qs[int(g)] = {"q_class1": k1, "q_class0": k0, "n_cal": int(cal.sum())}
        sets[gm, 1] = (1 - p[gm]) <= k1
        sets[gm, 0] = p[gm] <= k0
    both = sets.all(1); none_ = ~sets.any(1)
    covered = sets[np.arange(n), y.astype(int)]
    info = {"empirical_coverage": float(covered.mean()), "nominal": 1 - alpha,
            "abstain_rate_both": float(both.mean()),
            "abstain_rate_empty": float(none_.mean()),
            "decisive_rate": float((sets.sum(1) == 1).mean()),
            "group_quantiles": qs}
    return sets, info


# ===========================================================================
# PBO  (Combinatorially Symmetric Cross Validation, Bailey et al.)
# ===========================================================================

def probability_of_backtest_overfitting(perf: np.ndarray, n_sub: int = 6) -> dict:
    """
    perf: (n_configs, n_periods) matrix of performance.

    Split periods into n_sub blocks, take every half/half combination, pick the
    config that won in-sample and record its out-of-sample RANK. If winners are
    genuinely good, they rank high out of sample. PBO is the fraction of splits
    where the in-sample winner lands in the bottom half - i.e. the probability
    that the selection procedure itself is fitting noise.
    """
    n_cfg, n_per = perf.shape
    n_sub = min(n_sub, n_per)
    if n_cfg < 4 or n_sub < 4 or n_sub % 2:
        n_sub = max(4, n_sub - (n_sub % 2))
    if n_cfg < 4 or n_per < 4:
        return {"pbo": float("nan"), "n_splits": 0, "note": "insufficient data"}
    keep = np.isfinite(perf).sum(axis=1) >= max(2, n_per // 2)
    perf = perf[keep]
    n_cfg = perf.shape[0]
    if n_cfg < 4:
        return {"pbo": float("nan"), "n_splits": 0, "note": "too few usable configs"}
    blocks = np.array_split(np.arange(n_per), n_sub)
    logits = []
    for comb in combinations(range(n_sub), n_sub // 2):
        is_idx = np.concatenate([blocks[i] for i in comb])
        oos_idx = np.concatenate([blocks[i] for i in range(n_sub) if i not in comb])
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")          # all-NaN slices are handled below
            is_perf = np.nanmean(perf[:, is_idx], axis=1)
            oos_perf = np.nanmean(perf[:, oos_idx], axis=1)
        good = np.isfinite(is_perf) & np.isfinite(oos_perf)
        if good.sum() < 4:
            continue
        is_perf = np.where(good, is_perf, -np.inf)
        oos_perf = np.where(good, oos_perf, -np.inf)
        star = int(np.argmax(is_perf))
        rank = float(np.sum(oos_perf[good] <= oos_perf[star])) / (int(good.sum()) + 1)
        rank = min(max(rank, 1e-6), 1 - 1e-6)
        logits.append(math.log(rank / (1 - rank)))
    if not logits:
        return {"pbo": float("nan"), "n_splits": 0}
    logits = np.array(logits)
    return {"pbo": float((logits <= 0).mean()), "n_splits": int(len(logits)),
            "n_configs": int(n_cfg), "n_periods": int(n_per),
            "median_logit": float(np.median(logits))}


# ===========================================================================
# PER-BOOK PIPELINE
# ===========================================================================

def run_book(book: str, cfg: Config, bud: dict) -> dict:
    LOG.info(f"\n{'='*78}\n{book.upper()} BOOK\n{'='*78}")
    clear_oof_cache()
    X_all, ev, cols, clusters, feats = load_book(cfg, book)
    dev = ev["vault"].to_numpy() == 0
    LOG.info(f"  {len(ev):,} events ({dev.sum():,} dev / {(~dev).sum():,} vault), "
             f"{len(cols)} candidate features")

    strata_all = build_strata(ev, X_all, cfg)
    X = X_all[dev].reset_index(drop=True)
    e = ev[dev].reset_index(drop=True)
    strata = strata_all[dev].reset_index(drop=True)

    y = e["meta_label"].to_numpy().astype(int)
    ydir = (e["label_dir"].to_numpy() > 0).astype(int)
    w = e["weight"].to_numpy(float); w = w / w.mean()
    ret = e["ret_side"].to_numpy(float)
    t0 = e["t0"]
    t0i, t1i = e["t0_idx"].to_numpy(), e["t1_idx"].to_numpy()
    weeks = max(1.0, (t0.max() - t0.min()).days / 7.0)

    folds = purged_kfold(t0i, t1i, cfg.n_splits, cfg.embargo_pct)
    ov = max_overlap(folds, t0i, t1i)
    LOG.info(f"  {len(folds)} purged folds, train/test label overlap = {ov} "
             f"({'PASS' if ov == 0 else 'FAIL'})")

    # ---- feature selection, on training rows only ------------------------
    # The feature budget is scaled to the EFFECTIVE sample, not fixed. Effective n
    # is events x mean uniqueness, and over a common two-year window that differs by
    # an order of magnitude between books (~3,000 intraday, ~1,000 medium, ~420
    # swing). Handing all three the same 60 features would give the swing book about
    # seven effective observations per feature, which is a memorisation machine. The
    # rule below keeps roughly 15 observations per feature and is capped by the
    # budget, so a bigger budget can never overwhelm a small book.
    tr0 = folds[0][0]
    eff_n = float(w.sum() ** 2 / max(np.sum(w ** 2), 1e-12))
    n_feat_cap = int(np.clip(eff_n / 15.0, 12, bud["n_features"]))
    sel = select_features(X.iloc[tr0], y[tr0], w[tr0], clusters, n_feat_cap, cfg.seed)
    LOG.info(f"  feature selection: {len(cols)} -> {len(sel)} "
             f"(effective n {eff_n:,.0f} -> budget {n_feat_cap}, "
             f"cluster representatives, ranked on fold-0 training rows only)")
    Xv = np.nan_to_num(X[sel].to_numpy(np.float32), nan=0.0, posinf=0.0, neginf=0.0)

    seq = None
    deep_models = []
    if bud["deep"] and book in cfg.deep_books:
        if HAVE["torch"]:
            seq = build_sequences(feats, sel, t0i, bud["seq_len"])
            deep_models = ["tcn", "lstm", "gru_attn", "cnn_lstm", "enc_dec", "transformer"]
            LOG.info(f"  deep tier ON: sequence tensor {seq.shape}")
        else:
            LOG.warning("  deep tier requested but torch is not installed - "
                        "skipping TCN/GRU/Transformer (install torch to enable)")

    # ---- Stage 1: tune every family on the GLOBAL stratum -----------------
    masks = stratum_masks(strata, cfg)
    trial_log: list = []
    families = available_models() + deep_models
    if cfg.budget == "conservative":
        keep = [f for f in families if f in cfg.conservative_families]
        if len(keep) >= 2:
            families = keep
        LOG.info(f"  conservative budget: {len(families)} families "
                 f"({', '.join(families)}), {bud['n_trials']} trials each, "
                 f"stratum specialists {'ON' if cfg.use_specialists else 'OFF'}")
    LOG.info(f"\n  [1/5] Global tuning over {len(families)} families "
             f"x {bud['n_trials']} trials")
    global_results = {}
    for fam in families:
        t = time.perf_counter()
        r = tune(fam, Xv, y, w, ret, t0, folds, masks["global"], cfg, bud, book,
                 "global", seq, trial_log)
        global_results[fam] = r
        LOG.info(f"    {fam:<12} AUC {r['auc']:.4f} (best {r.get('best_auc', r['auc']):.4f}, "
                 f"1SE band {r.get('n_within_1se','-')}) "
                 f"sharpe {r.get('sharpe', float('nan')):.3f} "
                 f"[{r['n_trials']} trials, {time.perf_counter()-t:.0f}s]")

    ranked = sorted([r for r in global_results.values() if r["ok"]],
                    key=lambda r: -r["auc"])
    if not ranked:
        raise RuntimeError(f"{book}: no model family produced a usable result")
    champion = ranked[0]
    LOG.info(f"  global champion: {champion['model']} AUC {champion['auc']:.4f}")

    # ---- Stage 2: OOF predictions for every family (for stacking) ---------
    LOG.info("\n  [2/5] Full purged OOF predictions per family")
    oof = {}
    all_folds = list(range(len(folds)))
    for fam, r in global_results.items():
        if not r["ok"]:
            continue
        p, m = oof_predict(fam, r["params"], Xv, y, w, folds, all_folds, cfg.seed,
                           seq, bud["deep_epochs"])
        oof[fam] = p
        ok = ~np.isnan(p)
        ec = economics(p[ok], ret[ok], t0[ok], weeks,
                       cfg.target_trades_per_week[book], cfg.cost_bps)
        LOG.info(f"    {fam:<12} AUC {wauc(y[ok], p[ok], w[ok]):.4f} | "
                 f"{ec['trades_per_week']:.1f} trades/wk | net/trade {ec['mean_net']*1e4:+.1f}bp "
                 f"| PF {ec['profit_factor']:.2f}")

    # ---- Stage 3: regime / bias / vol specialists -------------------------
    LOG.info("\n  [3/5] Stratum specialists (regime / trend-bias / volatility)")
    if not cfg.use_specialists:
        LOG.info("    specialists DISABLED (--no-specialists). On the reference run "
                 "they contributed roughly half of all 2,198 trials and the router "
                 "they produced was worth +0.1 bp/trade on intraday against +26.5 bp "
                 "for the plain stack. Turning them off removes the trials from the "
                 "DSR penalty and loses nothing measurable.")
        specialists = {}
        pbo_by_stratum = {}
    else:

        top_fams = [r["model"] for r in ranked[:cfg.spec_families]]
        spec_bud = dict(bud); spec_bud["n_trials"] = max(8, int(bud["n_trials"] * cfg.spec_trial_frac))
        LOG.info(f"    re-tuning {top_fams} inside each stratum "
                 f"({spec_bud['n_trials']} trials per family per stratum)")
        specialists = {}
        for sname, smask in masks.items():
            if sname == "global" or smask.sum() < cfg.min_stratum_events:
                if sname != "global":
                    LOG.info(f"    {sname:<14} n={int(smask.sum()):>5} -> too few events, "
                             f"global model will serve this cell")
                continue
            best = None
            for fam in top_fams:
                r = tune(fam, Xv, y, w, ret, t0, folds, smask, cfg, spec_bud, book, sname,
                         seq, trial_log)
                if r["ok"] and (best is None or r["auc"] > best["auc"]):
                    best = r
            if best is None:
                continue
            gp = oof[champion["model"]]
            gm = (~np.isnan(gp)) & smask
            g_auc = wauc(y[gm], gp[gm], w[gm]) if gm.sum() > 40 else 0.5
            n_s = int(smask.sum())
            se = math.sqrt(max(g_auc * (1 - g_auc), 0.01) / max(n_s, 1))
            promote = best["auc"] > g_auc + cfg.promote_se_multiple * se
            best.update({"global_auc_on_stratum": g_auc, "se": se, "n": n_s,
                         "promoted": bool(promote)})
            specialists[sname] = best
            LOG.info(f"    {sname:<14} n={n_s:>5} specialist {best['model']:<12} "
                     f"AUC {best['auc']:.4f} vs global {g_auc:.4f} (+/-{se:.4f}) "
                     f"-> {'PROMOTE' if promote else 'keep global'}")

    # ---- Stage 3b: demote specialists whose own search is overfitting ------
    pbo_by_stratum = {}
    for sname in sorted({r.get("stratum") for r in trial_log} - {"global"}):
        Ms = trial_perf_matrix(trial_log, oof, y, w, folds, sname)
        if Ms is not None:
            rs = probability_of_backtest_overfitting(Ms)
            pbo_by_stratum[sname] = {"pbo": rs["pbo"], "n_configs": rs.get("n_configs")}
    n_demoted = 0
    for sname, sp in specialists.items():
        sp["stratum_pbo"] = pbo_by_stratum.get(sname, {}).get("pbo", float("nan"))
        if sp.get("promoted") and np.isfinite(sp["stratum_pbo"]) \
                and sp["stratum_pbo"] > cfg.demote_stratum_pbo:
            sp["promoted"] = False
            sp["demoted_by_pbo"] = True
            n_demoted += 1
    if pbo_by_stratum:
        LOG.info("    stratum PBO: " +
                 ", ".join(f"{k}={v['pbo']:.2f}" for k, v in pbo_by_stratum.items()))
        LOG.info(f"    {n_demoted} specialist(s) demoted back to global for "
                 f"stratum PBO > {cfg.demote_stratum_pbo}")

    # ---- Stage 4: router, stacking, calibration, conformal ----------------
    LOG.info("\n  [4/5] Router, stacking, calibration, conformal")
    router = build_router(specialists, champion, strata, cfg)
    LOG.info(f"    router: {router['n_specialised_cells']} of {router['n_cells']} "
             f"(regime x bias) cells use a specialist")

    stack_cols = [f for f in oof if np.isfinite(oof[f]).sum() > 100]
    S = np.column_stack([np.nan_to_num(oof[f], nan=0.5) for f in stack_cols])
    p_stack = np.full(len(y), np.nan)
    for tr, te in folds:
        try:
            meta = LogisticRegression(C=1.0, max_iter=1000)
            meta.fit(S[tr], y[tr], sample_weight=w[tr])
            p_stack[te] = meta.predict_proba(S[te])[:, 1]
        except Exception:
            pass
    ok = ~np.isnan(p_stack)
    stack_auc = wauc(y[ok], p_stack[ok], w[ok])
    LOG.info(f"    stack ({len(stack_cols)} bases) AUC {stack_auc:.4f} "
             f"vs champion {wauc(y, np.nan_to_num(oof[champion['model']], nan=0.5), w):.4f}")

    p_routed = apply_router(router, oof, specialists, champion, strata, y, w, Xv, ret,
                            folds, cfg, bud, book, seq)
    ok_r = ~np.isnan(p_routed)
    routed_auc = wauc(y[ok_r], p_routed[ok_r], w[ok_r])
    LOG.info(f"    routed AUC {routed_auc:.4f}")

    finalists = {"champion": np.nan_to_num(oof[champion["model"]], nan=0.5),
                 "stack": np.nan_to_num(p_stack, nan=0.5),
                 "routed": np.nan_to_num(p_routed, nan=0.5)}
    # AUC ranks the ENTIRE score distribution, but only the top ~12 signals a week
    # are ever traded. Selecting on AUC picked the routed model on the intraday
    # book - rank 1 of 11 by AUC and rank 8 of 11 by money, at -0.7 bp per trade,
    # while the stack it beat on AUC made +5.9 bp. Selection is therefore on the
    # t-statistic of net expectancy AT THE OPERATING THRESHOLD, with an AUC floor
    # so a model that ranks badly overall cannot win on a lucky top slice.
    fin_stats = {}
    for k, pv in finalists.items():
        ec = economics(pv, ret, t0, weeks, cfg.target_trades_per_week[book], cfg.cost_bps)
        n_t = max(ec["n_trades"], 1)
        tstat = ec["sharpe_per_trade"] * math.sqrt(n_t)
        fin_stats[k] = {"auc": wauc(y, pv, w), "tstat": float(tstat), **ec}
    best_auc_f = max(v["auc"] for v in fin_stats.values())
    eligible = {k: v for k, v in fin_stats.items()
                if v["auc"] >= best_auc_f - cfg.finalist_auc_floor}
    final_name = max(eligible, key=lambda k: eligible[k]["tstat"])
    p_final_raw = finalists[final_name]
    for k, v in fin_stats.items():
        LOG.info(f"      {k:<10} AUC {v['auc']:.4f} | net {v['mean_net']*1e4:+6.1f}bp | "
                 f"PF {v['profit_factor']:.2f} | t {v['tstat']:+.2f}"
                 f"{'   <-- selected' if k == final_name else ''}"
                 f"{'' if k in eligible else '   (below AUC floor)'}")
    LOG.info(f"    FINAL selection: {final_name} "
             f"(AUC {fin_stats[final_name]['auc']:.4f}, "
             f"net {fin_stats[final_name]['mean_net']*1e4:+.1f}bp, "
             f"t {fin_stats[final_name]['tstat']:+.2f})")

    p_cal, cal_method, eces = calibrate_oof(p_final_raw, y, w, folds)
    ece_before = eces["raw"]; ece_after = eces[cal_method]
    LOG.info(f"    calibration: raw {eces['raw']:.4f} | isotonic {eces['isotonic']:.4f} | "
             f"platt {eces['platt']:.4f} -> using '{cal_method}' ({ece_after:.4f})")

    csets, cinfo = mondrian_conformal(p_cal, y, strata["regime"].to_numpy(),
                                      cfg.conformal_alpha)
    LOG.info(f"    conformal: coverage {cinfo['empirical_coverage']:.3f} "
             f"(nominal {cinfo['nominal']:.2f}), decisive {cinfo['decisive_rate']:.1%}, "
             f"abstain {cinfo['abstain_rate_both']:.1%}")

    # ---- Stage 5: probabilistic heads (mu, sigma, quantiles) -------------
    LOG.info("\n  [5/5] Probabilistic heads (H1 volatility test + quantiles)")
    hb = horizon_bars_for(cfg, book, e)
    fwd_vol = forward_realized_vol(feats, t0i, hb)
    trail_vol = trailing_realized_vol(feats, t0i, hb)
    heads = fit_probabilistic_heads(Xv, ret, e, folds, w, cfg, fwd_vol, trail_vol)
    LOG.info(f"    volatility head: forward realised vol over {hb} bars, "
             f"{heads['vol_n']:,} events")
    LOG.info(f"      R2 vs mean: model {heads['vol_r2']:+.4f} | persistence "
             f"{heads['vol_r2_persistence']:+.4f} | constant {heads['vol_r2_naive']:+.4f}")
    LOG.info(f"      SKILL vs persistence = {heads['vol_skill_vs_persistence']:+.4f}, "
             f"corr = {heads['vol_corr']:+.4f}, shrinkage lambda = "
             f"{heads['vol_shrinkage']:.3f}  -> "
             f"{'H1 SUPPORTED' if heads['vol_skill_vs_persistence'] >= cfg.gate_min_vol_skill else 'H1 NOT SUPPORTED'}")
    LOG.info(f"    quantile head: pinball {heads['pinball']:.6f}, "
             f"q10/q90 empirical coverage {heads['q_coverage']:.3f}")

    # ---- evaluation ------------------------------------------------------
    # The net-expectancy gate ranks trades to pick the top target-rate slice. That
    # RANKING must come from the model's own score (p_final_raw), NOT the calibrated
    # one: calibration is fitted per fold with its own (a, b), so pooling folds
    # rescales them inconsistently and corrupts the GLOBAL top-N ordering the gate
    # selects on - it turned a genuine +2.9 bp intraday book into -1.5 bp while the
    # per-fold ECE actually improved. Calibration exists for probability MAGNITUDE
    # (ECE, Kelly sizing, conformal), not for deciding which trades to take. So the
    # gate is scored on the raw ranking; the calibrated economics are kept for the
    # report. Phase 4 (fusion ranking, real cost) independently confirms the raw read.
    econ_final = economics(p_final_raw, ret, t0, weeks,
                           cfg.target_trades_per_week[book], cfg.cost_bps)
    econ_calibrated = economics(p_cal, ret, t0, weeks,
                                cfg.target_trades_per_week[book], cfg.cost_bps)
    LOG.info(f"    net expectancy/trade: raw ranking {econ_final['mean_net']*1e4:+.1f}bp "
             f"| calibrated ranking {econ_calibrated['mean_net']*1e4:+.1f}bp "
             f"(gate uses raw) @ {econ_final['trades_per_week']:.1f}/wk")
    baseline = phase2_baseline(cfg, book)
    lift = wauc(y, p_cal, w) - 0.5

    perf = trial_perf_matrix(trial_log, oof, y, w, folds, "global")
    pbo = (probability_of_backtest_overfitting(perf) if perf is not None
           else {"pbo": float("nan"), "n_splits": 0})
    if perf is not None:
        LOG.info(f"    PBO (global stratum, {perf.shape[0]} configs x "
                 f"{perf.shape[1]} folds) = {pbo['pbo']:.3f} over "
                 f"{pbo['n_splits']} CSCV splits")

    trials_df = pd.DataFrame(trial_log)
    trials_df.to_csv(cfg.output_dir / f"tuning_trials_{book}.csv", index=False)

    lb = pd.DataFrame([
        {"model": f, "auc": round(wauc(y, np.nan_to_num(oof[f], nan=0.5), w), 5),
         "complexity": COMPLEXITY.get(f, 9),
         "n_trials": global_results[f]["n_trials"],
         **{k: round(v, 6) if isinstance(v, float) else v
            for k, v in economics(np.nan_to_num(oof[f], nan=0.5), ret, t0, weeks,
                                  cfg.target_trades_per_week[book], cfg.cost_bps).items()}}
        for f in oof])
    for nm, pp in (("stack", p_stack), ("routed", p_routed), ("FINAL_calibrated", p_cal)):
        lb = pd.concat([lb, pd.DataFrame([{
            "model": nm, "auc": round(wauc(y, np.nan_to_num(pp, nan=0.5), w), 5),
            "complexity": 9, "n_trials": 0,
            **{k: round(v, 6) if isinstance(v, float) else v
               for k, v in economics(np.nan_to_num(pp, nan=0.5), ret, t0, weeks,
                                     cfg.target_trades_per_week[book],
                                     cfg.cost_bps).items()}}])], ignore_index=True)
    lb = lb.sort_values("auc", ascending=False)
    lb.to_csv(cfg.output_dir / f"leaderboard_{book}.csv", index=False)

    # ---- persist ---------------------------------------------------------
    preds = pd.DataFrame({
        "t0": t0, "t1": e["t1"], "t0_idx": t0i, "t1_idx": t1i,
        "side": e["side"], "archetype": e["archetype"],
        "regime": strata["regime"], "bias": strata["bias"], "vol_bucket": strata["vol"],
        "y_meta": y, "y_dir": ydir, "ret_side": ret, "weight": w,
        "p_meta_raw": p_final_raw, "p_meta": p_cal,
        "p_champion": np.nan_to_num(oof[champion["model"]], nan=0.5),
        "p_stack": np.nan_to_num(p_stack, nan=0.5),
        "p_routed": np.nan_to_num(p_routed, nan=0.5),
        "conformal_up": csets[:, 1], "conformal_down": csets[:, 0],
        "conformal_decisive": csets.sum(1) == 1,
        "mu_hat": heads["mu"], "sigma_hat": heads["sigma"],
    })
    for q, v in heads["quantiles"].items():
        preds[f"q{int(q*100):02d}"] = v
    try:
        preds.to_parquet(cfg.output_dir / f"predictions_{book}.parquet", index=False)
    except Exception:
        preds.to_csv(cfg.output_dir / f"predictions_{book}.csv.gz", index=False,
                     compression="gzip")

    final_models = fit_final_models(champion, specialists, router, Xv, y, w, sel, cfg)
    joblib.dump(final_models, cfg.output_dir / "models" / f"models_{book}.joblib")
    (cfg.output_dir / f"model_router_{book}.json").write_text(
        json.dumps({**router, "feature_list": sel,
                    "bias_col": strata_all.attrs.get("bias_col"),
                    "bias_edges": strata_all.attrs.get("bias_edges"),
                    "vol_col": strata_all.attrs.get("vol_col"),
                    "vol_edges": strata_all.attrs.get("vol_edges")},
                   indent=2, default=str), encoding="utf-8")

    return {
        "book": book, "n_events_dev": int(dev.sum()), "n_events_vault": int((~dev).sum()),
        "n_features_candidate": len(cols), "n_features_selected": len(sel),
        "purge_overlap": ov, "folds": len(folds), "weeks": round(weeks, 1),
        "families": list(global_results.keys()),
        "deep_tier": bool(deep_models), "torch_available": HAVE["torch"],
        "global_results": {k: {kk: vv for kk, vv in v.items() if kk != "params"}
                           for k, v in global_results.items()},
        "champion": {"model": champion["model"], "auc": champion["auc"],
                     "params": champion["params"]},
        "stack_auc": round(stack_auc, 5), "routed_auc": round(routed_auc, 5),
        "final_choice": final_name, "final_auc": round(float(wauc(y, p_cal, w)), 5),
        "finalist_comparison": {k: {kk: (round(vv, 6) if isinstance(vv, float) else vv)
                                    for kk, vv in v.items()} for k, v in fin_stats.items()},
        "auc_lift_over_coinflip": round(float(lift), 5),
        "ece_before": round(ece_before, 5), "ece_after": round(ece_after, 5),
        "calibration_method": cal_method,
        "calibration_ece_all": {k: round(v, 5) for k, v in eces.items()},
        "conformal": cinfo, "economics": econ_final,
        "economics_calibrated": econ_calibrated, "heads": {
            "vol_r2": heads["vol_r2"], "vol_r2_naive": heads["vol_r2_naive"],
            "vol_r2_persistence": heads["vol_r2_persistence"],
            "vol_skill_vs_persistence": heads["vol_skill_vs_persistence"],
            "vol_corr": heads["vol_corr"], "vol_horizon_bars": int(hb),
            "vol_shrinkage": heads["vol_shrinkage"],
            "vol_n": heads["vol_n"], "pinball": heads["pinball"],
            "q_coverage": heads["q_coverage"]},
        "specialists": {k: {kk: vv for kk, vv in v.items() if kk != "params"}
                        for k, v in specialists.items()},
        "router": router, "pbo": pbo, "pbo_by_stratum": pbo_by_stratum,
        "baseline": baseline,
        "total_trials": int(len(trial_log)),
        "leaderboard": lb.head(12).to_dict("records"),
    }


# ---------------------------------------------------------------------------

def build_router(specialists: dict, champion: dict, strata: pd.DataFrame,
                 cfg: Config) -> dict:
    """
    (regime, trend-bias) -> the model that actually won on that cell.

    Two comparisons happen here and BOTH must be same-population, which the first
    version got wrong. `sp["auc"]` is measured on that stratum only; the champion's
    headline AUC is measured on everything. Testing `sp["auc"] > champion["auc"]`
    compared scores computed on different populations, so a stratum that is simply
    easier to predict won automatically - the same class of error as mixing strata
    into the PBO matrix.

    Candidates are now ranked by their PROMOTION MARGIN,
        z = (specialist_auc - global_auc_on_the_same_stratum) / SE,
    which is dimensionless and computed against the global model on identical
    events. A specialist is used only where z exceeds the promotion threshold;
    everywhere else the global model serves.
    """
    cells, n_spec = {}, 0
    regimes = sorted(strata["regime"].unique())
    biases = sorted(strata["bias"].unique())
    bnames = {0: "down", 1: "flat", 2: "up"}
    for r in regimes:
        for b in biases:
            n = int(((strata["regime"] == r) & (strata["bias"] == b)).sum())
            key = f"regime{int(r)}|bias_{bnames.get(int(b), b)}"
            chosen = {"source": "global", "model": champion["model"],
                      "params": champion["params"], "auc": champion["auc"],
                      "margin_z": 0.0}
            best_z = cfg.promote_se_multiple
            for cand_name in (f"regime_{int(r)}", f"bias_{bnames.get(int(b), b)}"):
                sp = specialists.get(cand_name)
                if not sp or not sp.get("promoted"):
                    continue
                se = max(sp.get("se", 0.0), 1e-9)
                z = (sp["auc"] - sp.get("global_auc_on_stratum", 0.5)) / se
                if z > best_z:
                    best_z = z
                    chosen = {"source": cand_name, "model": sp["model"],
                              "params": sp["params"], "auc": sp["auc"],
                              "margin_z": round(float(z), 3),
                              "scope": sp["params"].get("_scope", "global")}
            if chosen["source"] != "global":
                n_spec += 1
            cells[key] = {**chosen, "n_events": n}
    return {"cells": cells, "n_cells": len(cells), "n_specialised_cells": n_spec,
            "fallback": {"model": champion["model"], "params": champion["params"],
                         "auc": champion["auc"]}}


def apply_router(router, oof, specialists, champion, strata, y, w, Xv, ret,
                 folds, cfg, bud, book, seq) -> np.ndarray:
    """OOF predictions where each event is scored by the model its cell routes to."""
    p = np.array(oof[champion["model"]], dtype=float)
    cache = {}
    bnames = {0: "down", 1: "flat", 2: "up"}
    for key, cell in router["cells"].items():
        if cell["source"] == "global":
            continue
        r = int(key.split("|")[0].replace("regime", ""))
        bname = key.split("bias_")[1]
        b = next((k for k, v in bnames.items() if v == bname), 1)
        m = ((strata["regime"] == r) & (strata["bias"] == b)).to_numpy()
        if not m.any():
            continue
        sp = specialists.get(cell["source"], {})
        smask = None
        scope = cell["params"].get("_scope", "global")
        boost = float(cell["params"].get("_boost", 1.0))
        if scope != "global":
            smask = stratum_masks(strata, cfg).get(cell["source"])
        ck = (cell["model"], json.dumps(cell["params"], sort_keys=True, default=str),
              scope, round(boost, 3))
        if ck not in cache:
            pp, _ = oof_predict(cell["model"], cell["params"], Xv, y, w, folds,
                                list(range(len(folds))), cfg.seed, seq,
                                bud["deep_epochs"], smask, scope, boost)
            cache[ck] = pp
        src = cache[ck]
        p[m & ~np.isnan(src)] = src[m & ~np.isnan(src)]
    return p


def forward_realized_vol(feats: pd.DataFrame, t0_idx: np.ndarray,
                         horizon_bars: int) -> np.ndarray:
    """
    Realised volatility over a FIXED forward horizon, from the base-timeframe
    close series. This is the quantity H1 is actually about.

    The previous target was log|ret_barrier| - and for the ~86-94% of events that
    touch a barrier, ret_barrier is +/- pt * sigma_t * sqrt(h) BY CONSTRUCTION.
    So the "volatility head" was regressing log(sigma_t) on features that already
    contain estimates of sigma_t: a tautology that reports an R-squared and tells
    you nothing about forecasting. A fixed forward window is genuinely unknown at
    t0 and cannot be recovered from the label.
    """
    logc = np.log(feats["close"].to_numpy(dtype=float))
    r = np.diff(logc, prepend=logc[0])
    r2 = np.nan_to_num(r ** 2)
    cum = np.concatenate([[0.0], np.cumsum(r2)])
    n = len(r2)
    a = np.clip(t0_idx + 1, 0, n)
    b = np.clip(t0_idx + 1 + horizon_bars, 0, n)
    rv = np.sqrt(np.maximum(cum[b] - cum[a], 0.0))
    rv[b - a < max(3, horizon_bars // 4)] = np.nan       # truncated at the series end
    return rv


def trailing_realized_vol(feats: pd.DataFrame, t0_idx: np.ndarray,
                          horizon_bars: int) -> np.ndarray:
    """
    Realised volatility over the SAME length of window ending at t0.

    This is the persistence forecast - "tomorrow's volatility equals today's" -
    and it is the only benchmark that makes H1 a real question. Beating the
    unconditional mean is trivial and beating nothing at all is meaningless; the
    claim worth testing is whether the model beats simply extrapolating the
    volatility that is already visible.
    """
    logc = np.log(feats["close"].to_numpy(dtype=float))
    r = np.diff(logc, prepend=logc[0])
    cum = np.concatenate([[0.0], np.cumsum(np.nan_to_num(r ** 2))])
    n = len(r)
    b = np.clip(t0_idx + 1, 0, n)
    a = np.clip(t0_idx + 1 - horizon_bars, 0, n)
    rv = np.sqrt(np.maximum(cum[b] - cum[a], 0.0))
    rv[b - a < max(3, horizon_bars // 4)] = np.nan
    return rv


def fit_probabilistic_heads(Xv, ret, e, folds, w, cfg, fwd_vol=None,
                            trail_vol=None) -> dict:
    """
    mu_hat / sigma_hat / quantiles - what Kelly sizing in Phase 4 actually needs.

    The volatility head is the direct test of H1, the load-bearing hypothesis:
    even with a coin-flip on direction, a good sigma forecast produces positive
    expectancy through sizing and barrier placement alone.
    """
    n = len(ret)
    mu = np.full(n, np.nan); sig = np.full(n, np.nan)
    qs = {q: np.full(n, np.nan) for q in (0.10, 0.25, 0.50, 0.75, 0.90)}
    if fwd_vol is None:
        fwd_vol = np.abs(ret)                       # degraded fallback only
    target_vol = np.log(np.clip(fwd_vol, 1e-8, None))
    # HAR-style framing: predict the log RATIO to the persistence forecast, not
    # the level. On the swing book the level model reached correlation +0.54 with
    # the target and still LOST to persistence on MSE - it tracked the shape but
    # shrank toward the training-fold mean and under-responded to level shifts.
    # Predicting the innovation anchors the forecast on persistence, so the model
    # can only add to it; predicting zero reproduces persistence exactly.
    anchor = (np.log(np.clip(trail_vol, 1e-8, None)) if trail_vol is not None
              else np.zeros_like(target_vol))
    anchor = np.where(np.isfinite(anchor), anchor, np.nanmedian(anchor[np.isfinite(anchor)])
                      if np.isfinite(anchor).any() else 0.0)
    resid_target = target_vol - anchor
    vol_ok = np.isfinite(target_vol) & np.isfinite(resid_target)
    # give the vol head the persistence level explicitly as a feature
    Xvol = np.column_stack([Xv, anchor])
    shrunk = np.zeros(n)
    for tr, te in folds:
        try:
            m = HistGradientBoostingRegressor(max_iter=250, learning_rate=0.06,
                                              max_depth=4, random_state=cfg.seed)
            m.fit(Xv[tr], ret[tr], sample_weight=w[tr]); mu[te] = m.predict(Xv[te])
        except Exception:
            mu[te] = np.nanmean(ret[tr])
        try:
            vtr = tr[vol_ok[tr]]
            # Nested shrinkage. Predicting the innovation anchors the forecast on
            # persistence, but a GBDT will still fit noise in that residual and can
            # end up WORSE than persistence. So: split the training fold, fit on
            # half, and regress the realised innovation on the predicted one. The
            # OLS slope - clipped to [0, 1] - is how much of the prediction has
            # survived out of sample. If the innovation is unpredictable the slope
            # collapses to 0 and the forecast reverts to persistence exactly.
            half = len(vtr) // 2
            lam = 0.0
            if half > 80:
                a_, b_ = vtr[:half], vtr[half:]
                v0 = HistGradientBoostingRegressor(max_iter=200, learning_rate=0.06,
                                                   max_depth=4, random_state=cfg.seed)
                v0.fit(Xvol[a_], resid_target[a_], sample_weight=w[a_])
                ph = v0.predict(Xvol[b_])
                den = float(np.dot(ph, ph))
                if den > 1e-12:
                    lam = float(np.clip(np.dot(ph, resid_target[b_]) / den, 0.0, 1.0))
            v = HistGradientBoostingRegressor(max_iter=250, learning_rate=0.06,
                                              max_depth=4, random_state=cfg.seed)
            v.fit(Xvol[vtr], resid_target[vtr], sample_weight=w[vtr])
            shrunk[te] = lam
            sig[te] = np.exp(anchor[te] + lam * v.predict(Xvol[te]))
        except Exception:
            sig[te] = np.exp(anchor[te])
        for q in qs:
            try:
                g = HistGradientBoostingRegressor(loss="quantile", quantile=q,
                                                  max_iter=180, learning_rate=0.06,
                                                  max_depth=4, random_state=cfg.seed)
                g.fit(Xv[tr], ret[tr], sample_weight=w[tr]); qs[q][te] = g.predict(Xv[te])
            except Exception:
                qs[q][te] = np.nanquantile(ret[tr], q)
    ok = np.isfinite(sig) & vol_ok
    ss_res = np.sum((target_vol[ok] - np.log(sig[ok] + 1e-12)) ** 2)
    ss_tot = np.sum((target_vol[ok] - target_vol[ok].mean()) ** 2)
    r2 = float(1 - ss_res / max(ss_tot, 1e-12))
    # Two baselines. A pooled R-squared can go NEGATIVE purely because the
    # volatility LEVEL drifts between time-ordered folds, which says nothing about
    # forecasting skill - so the number that decides H1 is the SKILL SCORE against
    # the persistence forecast, not R-squared against the mean.
    naive = np.full(len(target_vol), np.nan)
    for tr, te in folds:
        naive[te] = np.nanmedian(target_vol[tr])
    pers = np.where(np.isfinite(anchor), anchor, naive) if trail_vol is not None else naive
    okn = ok & np.isfinite(naive) & np.isfinite(pers)
    var_tot = max(np.sum((target_vol[okn] - target_vol[okn].mean()) ** 2), 1e-12)
    r2_naive = float(1 - np.sum((target_vol[okn] - naive[okn]) ** 2) / var_tot)
    r2_pers = float(1 - np.sum((target_vol[okn] - pers[okn]) ** 2) / var_tot)
    mse_model = float(np.mean((target_vol[okn] - np.log(sig[okn] + 1e-12)) ** 2))
    mse_pers = float(np.mean((target_vol[okn] - pers[okn]) ** 2))
    skill = float(1.0 - mse_model / max(mse_pers, 1e-12))
    corr = float(np.corrcoef(target_vol[okn], np.log(sig[okn] + 1e-12))[0, 1])
    pin = float(np.mean([np.mean(np.maximum(q * (ret - qs[q]), (q - 1) * (ret - qs[q])))
                         for q in qs]))
    cov = float(np.mean((ret >= qs[0.10]) & (ret <= qs[0.90])))
    return {"mu": mu, "sigma": sig, "quantiles": qs, "vol_r2": r2,
            "vol_r2_naive": r2_naive, "vol_r2_persistence": r2_pers,
            "vol_skill_vs_persistence": skill, "vol_corr": corr,
            "vol_shrinkage": float(np.mean(shrunk)),
            "vol_n": int(ok.sum()), "pinball": pin, "q_coverage": cov}


def fit_final_models(champion, specialists, router, Xv, y, w, sel, cfg) -> dict:
    """Refit the routed models on ALL development data for Phase 4/5 to load."""
    out = {"feature_list": sel, "router": router, "fitted": {}}
    todo = {("global", champion["model"], json.dumps(champion["params"], default=str))}
    for k, sp in specialists.items():
        if sp.get("promoted"):
            todo.add((k, sp["model"], json.dumps(sp["params"], default=str)))
    for key, name, pj in todo:
        if name in DEEP_FAMILIES:
            continue                                   # torch artefacts saved separately
        try:
            mdl = build_model(name, json.loads(pj), cfg.seed)
            mdl.fit(Xv, y, **({"est__sample_weight": w} if isinstance(mdl, Pipeline)
                              else {"sample_weight": w}))
            out["fitted"][key] = {"model_name": name, "params": json.loads(pj),
                                  "estimator": mdl}
        except Exception as e:
            LOG.warning(f"    final refit failed for {key}/{name}: {e}")
    return out


def trial_perf_matrix(trial_log, oof, y, w, folds, stratum: str = "global"):
    """
    (n_configurations x n_folds) performance matrix for CSCV, for ONE stratum.

    The stratum filter is essential and its absence was a real bug. A specialist
    tuned inside `regime_2` has fold AUCs measured only on regime-2 events, so
    ranking it against a global configuration compares scores computed on
    different populations. Mixing them moved the estimate from 0.10 to 0.85 on
    the intraday book and from 0.40 to 0.15 on the swing book - in opposite
    directions, which is exactly what a meaningless comparison looks like.
    """
    rows = []
    for r in trial_log:
        if r.get("stratum") != stratum:
            continue
        fa = r.get("fold_aucs")
        if not fa:
            continue
        try:
            v = json.loads(fa)
        except Exception:
            continue
        if v and len(v) == len(folds):
            rows.append(v)
    if len(rows) >= 8:
        return np.array(rows, dtype=float)
    if stratum != "global":
        return None
    fams = [f for f in oof if np.isfinite(oof[f]).sum() > 100]
    if len(fams) < 4:
        return None
    M = np.full((len(fams), len(folds)), np.nan)
    for i, f in enumerate(fams):
        for j, (_, te) in enumerate(folds):
            pp = oof[f][te]; ok = ~np.isnan(pp)
            if ok.sum() > 30 and len(np.unique(y[te][ok])) > 1:
                M[i, j] = wauc(y[te][ok], pp[ok], w[te][ok])
    return M


def horizon_bars_for(cfg: Config, book: str, e: pd.DataFrame) -> int:
    """Vertical-barrier length in bars, read from the Phase 2 report when present."""
    p = cfg.phase2_dir / "phase2_report.json"
    if p.exists():
        try:
            hb = json.loads(p.read_text())["books"][book].get("horizon_bars")
            if hb:
                return int(hb)
        except Exception:
            pass
    return int(max(4, np.nanpercentile(e["holding_bars"].to_numpy(float), 95)))


def phase2_baseline(cfg: Config, book: str) -> dict:
    p = cfg.phase2_dir / "phase2_report.json"
    if not p.exists():
        return {}
    try:
        r = json.loads(p.read_text())["books"][book]
        arch = r.get("archetypes", [])
        rb = r.get("random_side_baseline", 0.47)
        if not arch:
            return {"random_side_baseline": rb}
        tot = sum(a["n"] for a in arch)
        best = max(a.get("best_of_both", a["hit_rate"]) for a in arch)
        wmean = sum(a.get("best_of_both", a["hit_rate"]) * a["n"] for a in arch) / tot
        return {"random_side_baseline": rb, "best_archetype_hit": round(best, 4),
                "weighted_best_of_both": round(wmean, 4),
                "implied_auc_equivalent": round(0.5 + (wmean - rb), 4)}
    except Exception:
        return {}


# ===========================================================================
# PLOTS
# ===========================================================================

def make_plots(results: dict, cfg: Config) -> None:
    if not HAVE_MPL:
        return
    pdir = cfg.output_dir / "plots"; pdir.mkdir(exist_ok=True)
    plt.rcParams.update({"figure.dpi": 120, "savefig.dpi": 120, "axes.grid": True,
                         "grid.color": PALETTE["grid"], "grid.linewidth": 0.6,
                         "font.size": 9, "axes.spines.top": False,
                         "axes.spines.right": False, "axes.edgecolor": PALETTE["grid"]})
    for book, r in results.items():
        lb = pd.DataFrame(r["leaderboard"])
        if len(lb):
            fig, ax = plt.subplots(figsize=(8, 0.32 * len(lb) + 1.4))
            colors = [PALETTE["c"] if m == "FINAL_calibrated" else PALETTE["a"]
                      for m in lb["model"]]
            ax.barh(lb["model"][::-1], lb["auc"][::-1], color=colors[::-1], height=0.65)
            ax.axvline(0.5, color=PALETTE["warn"], lw=1.0, ls="--", label="coin flip")
            base = r.get("baseline", {}).get("implied_auc_equivalent")
            if base:
                ax.axvline(base, color=PALETTE["b"], lw=1.0, ls=":",
                           label="Phase 2 rule baseline")
            ax.set_xlim(0.45, max(0.62, lb["auc"].max() + 0.02))
            ax.legend(frameon=False, fontsize=7)
            ax.set_xlabel("purged out-of-fold weighted AUC")
            ax.set_title(f"{book}: model leaderboard", loc="left", fontweight="bold")
            fig.tight_layout(); fig.savefig(pdir / f"01_leaderboard_{book}.png")
            plt.close(fig)

        tp = cfg.output_dir / f"tuning_trials_{book}.csv"
        if tp.exists():
            t = pd.read_csv(tp)
            g = t[t["stratum"] == "global"]
            if len(g):
                fig, ax = plt.subplots(figsize=(8, 3.2))
                for fam, sub in g.groupby("model"):
                    ax.plot(range(len(sub)), sub["auc"].cummax(), lw=1.1, label=fam)
                ax.axhline(0.5, color=PALETTE["warn"], lw=0.9, ls="--")
                ax.set_xlabel("trial"); ax.set_ylabel("best AUC so far")
                ax.legend(frameon=False, fontsize=7, ncol=3)
                ax.set_title(f"{book}: hyperparameter search progress", loc="left",
                             fontweight="bold")
                fig.tight_layout(); fig.savefig(pdir / f"02_tuning_{book}.png")
                plt.close(fig)

        cells = r["router"]["cells"]
        if cells:
            rows = sorted({k.split("|")[0] for k in cells})
            colsb = sorted({k.split("|")[1] for k in cells})
            M = np.zeros((len(rows), len(colsb)))
            for i, rr in enumerate(rows):
                for j, cc in enumerate(colsb):
                    M[i, j] = cells.get(f"{rr}|{cc}", {}).get("auc", np.nan)
            fig, ax = plt.subplots(figsize=(5.6, 0.5 * len(rows) + 2))
            im = ax.imshow(M, cmap="BuPu", aspect="auto")
            ax.set_xticks(range(len(colsb))); ax.set_xticklabels(colsb, rotation=30, ha="right")
            ax.set_yticks(range(len(rows))); ax.set_yticklabels(rows)
            for i in range(len(rows)):
                for j in range(len(colsb)):
                    src = cells.get(f"{rows[i]}|{colsb[j]}", {}).get("source", "")
                    ax.text(j, i, f"{M[i,j]:.3f}\n{'*' if src != 'global' else ''}",
                            ha="center", va="center", fontsize=7)
            fig.colorbar(im, ax=ax, label="cell AUC")
            ax.set_title(f"{book}: router (* = specialist)", loc="left", fontweight="bold")
            ax.grid(False)
            fig.tight_layout(); fig.savefig(pdir / f"03_router_{book}.png"); plt.close(fig)
    LOG.info(f"  plots written to {pdir}")


# ===========================================================================
# SELF-TEST
# ===========================================================================

def run_selftest(cfg: Config) -> int:
    print("=" * 78); print("PHASE 3 SELF-TEST"); print("=" * 78)
    fails = []
    rng = np.random.default_rng(5)

    def chk(name, ok, detail=""):
        print(f"  [{'PASS' if ok else 'FAIL'}] {name:<50} {detail}")
        if not ok:
            fails.append(name)

    print(f"  optional libraries: " +
          ", ".join(f"{k}={'yes' if v else 'no'}" for k, v in HAVE.items()))
    print(f"  model families available: {', '.join(available_models())}")

    # TPE must concentrate on the good region of a known objective
    space = {"x": ("float", -5.0, 5.0), "y": ("float", -5.0, 5.0)}
    s = TPESearcher(space, seed=1, n_startup=10)
    hist = []
    for _ in range(70):
        p = s.ask()
        v = -((p["x"] - 2.0) ** 2 + (p["y"] + 1.0) ** 2)
        s.tell(p, v); hist.append(v)
    early, late = np.mean(hist[:20]), np.mean(hist[-20:])
    chk("TPE improves over random sampling", late > early + 1.0,
        f"first20 {early:.2f} -> last20 {late:.2f}")
    bx = s.X[int(np.argmax(s.y))]
    chk("TPE locates the optimum (2, -1)",
        abs(bx["x"] - 2) < 1.2 and abs(bx["y"] + 1) < 1.2,
        f"({bx['x']:.2f}, {bx['y']:.2f})")

    # purged folds
    m = 1500; t0 = np.arange(m); t1 = t0 + rng.integers(1, 30, m)
    folds = purged_kfold(t0, t1, 6, 0.01)
    chk("purged K-fold leaves zero train/test overlap", max_overlap(folds, t0, t1) == 0)

    # weighted AUC sanity
    y = rng.integers(0, 2, 2000)
    chk("AUC of a perfect score is 1.0", abs(wauc(y, y.astype(float)) - 1.0) < 1e-9)
    chk("AUC of an inverted score is 0.0", abs(wauc(y, 1.0 - y)) < 1e-9)

    # calibration error: a perfectly calibrated predictor must score ~0
    p = rng.uniform(0, 1, 20000); yy = (rng.uniform(0, 1, 20000) < p).astype(int)
    ece = expected_calibration_error(yy, p)
    chk("ECE ~ 0 for a calibrated predictor", ece < 0.02, f"{ece:.4f}")
    ece_bad = expected_calibration_error(yy, np.clip(p * 0.5, 0, 1))
    chk("ECE detects miscalibration", ece_bad > 0.10, f"{ece_bad:.4f}")

    # conformal coverage must hit its nominal level
    n = 6000
    yc = rng.integers(0, 2, n)
    pc = np.clip(0.5 + 0.28 * (yc - 0.5) * 2 + rng.normal(0, 0.16, n), 0.01, 0.99)
    _, info = mondrian_conformal(pc, yc, rng.integers(0, 3, n), 0.20)
    chk("conformal coverage >= nominal", info["empirical_coverage"] >= 0.80 - 0.03,
        f"{info['empirical_coverage']:.3f} vs 0.80")

    # PBO: pure noise must average ~0.5, a genuinely-best config ~0.
    # A SINGLE draw is far too noisy to assert on - with 6 folds CSCV yields only
    # C(6,3)=20 splits and individual estimates range 0.3-0.85. The claim that
    # holds is about the EXPECTATION, so the test averages over draws, and the
    # report prints n_splits so the precision of the estimate is visible.
    ns = [probability_of_backtest_overfitting(rng.normal(0, 1, (40, 12)))["pbo"]
          for _ in range(10)]
    chk("PBO averages ~0.5 over pure noise", 0.35 < float(np.mean(ns)) < 0.65,
        f"mean {np.mean(ns):.3f} of {len(ns)} draws (range {min(ns):.2f}-{max(ns):.2f})")
    rs = [probability_of_backtest_overfitting(
              rng.normal(0, 1, (40, 12)) + np.linspace(0, 3, 40)[:, None])["pbo"]
          for _ in range(5)]
    chk("PBO ~ 0 when one config is genuinely best", float(np.mean(rs)) < 0.15,
        f"mean {np.mean(rs):.3f}")

    # every model family must train and predict
    Xt = rng.normal(0, 1, (900, 12))
    yt = (Xt[:, 0] + 0.5 * Xt[:, 1] + rng.normal(0, 1, 900) > 0).astype(int)
    wt = np.ones(900)
    bad = []
    for fam in available_models():
        try:
            sp = SPACES[fam]
            se = TPESearcher(sp, seed=0)
            mdl = build_model(fam, se.ask(), 0)
            mdl.fit(Xt[:700], yt[:700], **({"est__sample_weight": wt[:700]}
                                           if isinstance(mdl, Pipeline)
                                           else {"sample_weight": wt[:700]}))
            a = wauc(yt[700:], mdl.predict_proba(Xt[700:])[:, 1])
            if not (a > 0.6):
                bad.append(f"{fam}:auc={a:.2f}")
        except Exception as ex:
            bad.append(f"{fam}:{type(ex).__name__}")
    chk("every model family trains and beats 0.6 AUC on a learnable task",
        not bad, str(bad) if bad else f"{len(available_models())} families")

    # forward realised volatility must recover a known sigma
    n = 6000; true_sig = 0.01
    rr = rng.normal(0, true_sig, n)
    fk = pd.DataFrame({"close": 100 * np.exp(np.cumsum(rr))})
    H = 96
    rv = forward_realized_vol(fk, np.arange(200, n - H - 5), H)
    exp = true_sig * math.sqrt(H)
    chk("forward realised vol recovers a known sigma*sqrt(h)",
        abs(np.nanmedian(rv) / exp - 1) < 0.08,
        f"median {np.nanmedian(rv):.5f} vs {exp:.5f}")
    tail = forward_realized_vol(fk, np.array([n - 3]), H)
    chk("forward realised vol is NaN where the window is truncated",
        bool(np.isnan(tail[0])))

    # a stratum specialist must actually TRAIN on its stratum, not merely be
    # selected on it. Inside the stratum the relationship is inverted, so a
    # globally-trained model must fail there and a stratum-scoped one must not.
    N = 3000
    Xs2 = rng.normal(0, 1, (N, 4))
    sm = np.zeros(N, dtype=bool); sm[: N // 3] = True
    lin = Xs2[:, 0] * np.where(sm, -1.0, 1.0)
    ys2 = (lin + rng.normal(0, 0.4, N) > 0).astype(int)
    ws2 = np.ones(N)
    fl = purged_kfold(np.arange(N), np.arange(N) + 1, 4, 0.0)
    prm = {"max_iter": 120, "lr": 0.1, "max_depth": 3, "min_leaf": 20,
           "l2": 1.0, "max_leaves": 15}
    pg, _ = oof_predict("hgb", prm, Xs2, ys2, ws2, fl, range(4), 0)
    ps, _ = oof_predict("hgb", prm, Xs2, ys2, ws2, fl, range(4), 0,
                        smask=sm, scope="stratum")
    ok_g = ~np.isnan(pg); ok_s = ~np.isnan(ps)
    a_g = wauc(ys2[sm & ok_g], pg[sm & ok_g])
    a_s = wauc(ys2[sm & ok_s], ps[sm & ok_s])
    chk("stratum-scoped training beats global on an inverted stratum",
        a_s > a_g + 0.15, f"stratum {a_s:.3f} vs global {a_g:.3f}")
    pw, _ = oof_predict("hgb", prm, Xs2, ys2, ws2, fl, range(4), 0,
                        smask=sm, scope="weighted", boost=20.0)
    ok_w = ~np.isnan(pw)
    chk("weighted scope also lifts the stratum",
        wauc(ys2[sm & ok_w], pw[sm & ok_w]) > a_g + 0.05,
        f"weighted {wauc(ys2[sm & ok_w], pw[sm & ok_w]):.3f}")

    # the volatility head must never lose to persistence
    nv = 4000
    fv = purged_kfold(np.arange(nv), np.arange(nv) + 1, 6, 0.0)
    ev = pd.DataFrame({"holding_bars": np.full(nv, 10)})
    lvl = np.cumsum(rng.normal(0, 0.05, nv)) + np.linspace(0, 2.0, nv)
    for label, predictable, lo, hi in (("noise", False, -0.02, 0.05),
                                       ("signal", True, 0.50, 1.01)):
        Xq = rng.normal(0, 1, (nv, 5))
        inn = (0.8 * Xq[:, 0] + rng.normal(0, 0.15, nv) if predictable
               else rng.normal(0, 0.30, nv))
        hh = fit_probabilistic_heads(Xq, rng.normal(0, 0.01, nv), ev, fv,
                                     np.ones(nv), cfg, np.exp(lvl + inn), np.exp(lvl))
        sk = hh["vol_skill_vs_persistence"]
        chk(f"vol head: {label} innovation -> skill in [{lo}, {hi}]", lo <= sk <= hi,
            f"skill {sk:+.4f}, shrinkage lambda {hh['vol_shrinkage']:.3f}")

    # the finalist must be selected on money, not on AUC
    nn = 3000
    yq = rng.integers(0, 2, nn)
    rq = np.where(yq == 1, 0.02, -0.02) + rng.normal(0, 0.03, nn)
    hi_auc = np.clip(0.5 + 0.10 * (yq - 0.5) * 2 + rng.normal(0, 0.05, nn), 0, 1)
    hi_auc[np.argsort(hi_auc)[-200:]] = 0.99          # top slice deliberately wrong
    rq[np.argsort(hi_auc)[-200:]] = -0.05
    lo_auc = np.clip(0.5 + 0.06 * (yq - 0.5) * 2 + rng.normal(0, 0.05, nn), 0, 1)
    tq = pd.Series(pd.date_range("2024-01-01", periods=nn, freq="h"))
    e_hi = economics(hi_auc, rq, tq, 26.0, 12.0, 6.0)
    e_lo = economics(lo_auc, rq, tq, 26.0, 12.0, 6.0)
    chk("economics() separates high-AUC-bad-money from low-AUC-good-money",
        wauc(yq, hi_auc) > wauc(yq, lo_auc) and e_hi["mean_net"] < e_lo["mean_net"],
        f"AUC {wauc(yq, hi_auc):.3f}/{wauc(yq, lo_auc):.3f} vs "
        f"net {e_hi['mean_net']*1e4:+.1f}/{e_lo['mean_net']*1e4:+.1f}bp")

    if HAVE["torch"]:
        try:
            for wdt, hd in ((33, 2), (50, 4), (96, 4), (37, 4)):
                mdl = build_deep("transformer", {"width": wdt, "heads": hd, "layers": 1,
                                                 "dropout": 0.1}, 6, 0)
                _ = mdl(torch.zeros(2, 8, 6))
            chk("transformer accepts any (width, heads) after snapping", True,
                "33/2, 50/4, 96/4, 37/4 all build")
        except Exception as ex:
            chk("transformer accepts any (width, heads) after snapping", False,
                f"{type(ex).__name__}: {ex}")
        try:
            Xs = rng.normal(0, 1, (400, 16, 6)).astype(np.float32)
            ys = (Xs[:, -1, 0] > 0).astype(float)
            ok_deep = []
            for nm in DEEP_FAMILIES:
                sp = DEEP_SPACES[nm]
                pr, _ = fit_predict_deep(nm, TPESearcher(sp, seed=0).ask(),
                                         Xs[:300], ys[:300], np.ones(300), Xs[300:], 8, 0)
                ok_deep.append(wauc(ys[300:], pr) > 0.6)
            chk("torch deep tier trains and learns", all(ok_deep), str(ok_deep))
        except Exception as ex:
            chk("torch deep tier trains and learns", False, f"{type(ex).__name__}: {ex}")
    else:
        print("  [SKIP] torch deep tier (torch not installed - sklearn MLP covers "
              "the non-linear tier)")

    print("=" * 78)
    print(f"  SELF-TEST: {'ALL PASS' if not fails else 'FAILURES: ' + ', '.join(fails)}")
    print("=" * 78)
    return 0 if not fails else 1


# ===========================================================================
# REPORT
# ===========================================================================

def write_report(report: dict, cfg: Config) -> None:
    L = []; A = L.append
    A("# Phase 3 - Model Zoo, Regime-Aware Tuning & Probabilistic Forecasts\n")
    A(f"**Run:** {report['run_timestamp']}  ")
    A(f"**Budget:** {report['config']['budget']} · **Runtime:** {report['runtime_seconds']:.0f}s  ")
    A(f"**Libraries:** " + ", ".join(f"{k}={'yes' if v else 'no'}" for k, v in HAVE.items()) + "\n")
    A(f"\n## Gate verdict: **{report['gate']['verdict']}**\n")
    A("| Gate | Value | Required | Result |")
    A("|---|---|---|---|")
    for g in report["gate"]["checks"]:
        A(f"| {g['name']} | {g['value']} | {g['required']} | {'PASS' if g['pass'] else 'FAIL'} |")

    A("\n## 1. Headline\n")
    A("| Book | Final model | OOF AUC | vs Phase 2 rules | ECE | Net/trade | Trades/wk | PF | PBO |")
    A("|---|---|---|---|---|---|---|---|---|")
    for b, r in report["books"].items():
        base = r["baseline"].get("implied_auc_equivalent", np.nan)
        ec = r["economics"]
        A(f"| {b} | {r['final_choice']} | **{r['final_auc']:.4f}** | "
          f"{base if base == base else '-'} | {r['ece_after']:.4f} | "
          f"{ec['mean_net']*1e4:+.1f} bp | {ec['trades_per_week']:.1f} | "
          f"{ec['profit_factor']:.2f} | {r['pbo'].get('pbo', float('nan'))} |")
    A("\n*Net/trade is after a flat "
      f"{report['config']['cost_bps']} bp round-trip cost assumption; Phase 5 replaces "
      "that with the actual per-bar broker spread from the MT5 export.*\n")

    A("\n## 2. Model leaderboard (purged out-of-fold)\n")
    for b, r in report["books"].items():
        A(f"\n**{b}**\n")
        A("| Model | AUC | Trades/wk | Net/trade (bp) | Hit rate | Profit factor | Trials |")
        A("|---|---|---|---|---|---|---|")
        for row in r["leaderboard"]:
            A(f"| {row['model']} | {row['auc']:.4f} | {row['trades_per_week']} | "
              f"{row['mean_net']*1e4:+.1f} | {row['hit_rate']:.3f} | "
              f"{row['profit_factor']:.2f} | {row['n_trials']} |")

    A("\n## 3. Regime / trend-bias router\n")
    A("*The hyperparameter search runs separately inside every stratum, and the "
      "training SCOPE (`global` / `stratum` / `weighted`) is itself searched, so a "
      "specialist can actually learn on its own regime rather than merely being "
      "selected on it. A specialist replaces the global model only where its promotion "
      "margin z = (specialist_auc - global_auc_on_the_same_stratum)/SE exceeds the "
      "threshold - both quantities measured on identical events.*\n")
    A("> **The routed AUC is optimistic by construction.** Specialists are chosen for "
      "beating the global model on their own cells, and the final champion/stack/routed "
      "pick is one more selection step on top. Purged CV controls leakage, not selection "
      "bias. The sealed vault in Phase 5 is the only unbiased read, and a routed number "
      "that decays by more than ~35% there should be treated as selection, not skill.\n")
    for b, r in report["books"].items():
        A(f"\n**{b}** - {r['router']['n_specialised_cells']} of {r['router']['n_cells']} "
          f"(regime x bias) cells use a specialist; fallback is "
          f"`{r['router']['fallback']['model']}`.\n")
        A("| Stratum | n | Specialist | Spec. AUC | Global AUC on cell | ±1 SE | Stratum PBO | Promoted |")
        A("|---|---|---|---|---|---|---|---|")
        for k, sp in r["specialists"].items():
            note = ("**YES**" if sp["promoted"]
                    else ("demoted (PBO)" if sp.get("demoted_by_pbo") else "no"))
            sp_pbo = sp.get("stratum_pbo", float("nan"))
            sp_pbo = round(sp_pbo, 3) if sp_pbo == sp_pbo else sp_pbo
            A(f"| {k} | {sp['n']:,} | {sp['model']} | {sp['auc']:.4f} | "
              f"{sp['global_auc_on_stratum']:.4f} | {sp['se']:.4f} | "
              f"{sp_pbo if sp_pbo == sp_pbo else '-'} | {note} |")
        A("\n*A specialist that cleared the 1-SE bar is still demoted if the search "
          "WITHIN its stratum has a PBO above "
          f"{report['config']['demote_stratum_pbo']} - winning once, by a procedure that "
          "wins at random, is not evidence.*")

    A("\n## 4. Probabilistic heads\n")
    A("*A high abstain rate is the model saying it does not know, which is correct "
      "behaviour at these AUCs - but Phase 4 therefore uses the conformal set as a "
      "position-SIZE input rather than a hard veto, or the trade-frequency mandate "
      "could never be met.*\n")
    A("| Book | **Skill vs persistence (H1)** | corr | R² model | R² persistence | Horizon | Pinball | q10-q90 cov | Conformal cov | Decisive | Abstain |")
    A("|---|---|---|---|---|---|---|---|---|---|---|")
    for b, r in report["books"].items():
        c = r["conformal"]; h = r["heads"]
        A(f"| {b} | **{h.get('vol_skill_vs_persistence', float('nan')):+.4f}** | "
          f"{h.get('vol_corr', float('nan')):+.3f} | {h['vol_r2']:+.4f} | "
          f"{h.get('vol_r2_persistence', float('nan')):+.4f} | "
          f"{h.get('vol_horizon_bars','-')} bars | {h['pinball']:.6f} | {h['q_coverage']:.3f} | "
          f"{c['empirical_coverage']:.3f} (nom {c['nominal']:.2f}) | "
          f"{c['decisive_rate']:.1%} | {c['abstain_rate_both']:.1%} |")
    A("")
    for b, r in report["books"].items():
        A(f"- **{b}** PBO = {r['pbo'].get('pbo')} estimated over "
          f"{r['pbo'].get('n_splits', 0)} CSCV splits from "
          f"{r['pbo'].get('n_configs', '?')} **global-stratum** configurations. "
          f"With 6 folds CSCV yields 20 splits, so treat this as coarse - "
          f"directionally meaningful, not precise. Per-stratum PBO: "
          + (", ".join(f"{k}={v['pbo']:.2f}" for k, v in r.get('pbo_by_stratum', {}).items())
             or "n/a"))
    A("\n**H1** is the load-bearing hypothesis: with an accurate σ forecast, sizing and "
      "barrier placement generate expectancy even on a coin-flip direction. The target is "
      "**forward realised volatility over a fixed horizon**, computed from the base-timeframe "
      "close series — genuinely unknown at t0. It is NOT log|barrier return|: for the ~86% of "
      "events that touch a barrier, that quantity equals `pt · σ_t · √h` by construction, so "
      "regressing it on features containing σ_t estimates is a tautology that reports an R² "
      "and proves nothing.\n\n"
      "The decision number is **skill vs persistence** = 1 − MSE(model)/MSE(persistence), "
      "where persistence is 'the next h bars will be as volatile as the last h bars'. "
      "Beating the unconditional mean is trivial; beating what is already on the screen is "
      "the actual claim. A pooled R² is also contaminated by drift in the volatility LEVEL "
      "between time-ordered folds and can go negative for a useful model, which is why it "
      "is reported but not gated.\n")

    A("\n## 5. Search accounting\n")
    A("| Book | Total trials logged | Families | Deep tier | Features kept |")
    A("|---|---|---|---|---|")
    for b, r in report["books"].items():
        A(f"| {b} | {r['total_trials']:,} | {len(r['families'])} | "
          f"{'yes' if r['deep_tier'] else 'no (torch absent)' if not r['torch_available'] else 'off'} | "
          f"{r['n_features_selected']} of {r['n_features_candidate']} |")
    A("\n*Trial counts feed the Deflated Sharpe Ratio in Phase 5. Every configuration "
      "evaluated is written to `tuning_trials_{book}.csv` - unlogged search is silent "
      "overfitting.*\n")

    A("\n## 6. Next step\n")
    if report["gate"]["verdict"] == "PASS":
        A("Forecasts are calibrated, conditionally routed and demonstrably better than "
          "the Phase 2 rule baseline. Proceed to **Phase 4 - Signal Fusion, Risk & Trade "
          "Construction** (`phase4_signal_risk.py`).")
    else:
        A("One or more gates failed. Read section 1 and 2 before proceeding - a model "
          "that does not beat the hand-written baseline should not be given capital.")
    (cfg.output_dir / "phase3_report.md").write_text("\n".join(L), encoding="utf-8")


# ===========================================================================
# MAIN
# ===========================================================================

def main() -> int:
    ap = argparse.ArgumentParser(description="Phase 3 - model zoo & regime-aware tuning")
    ap.add_argument("--phase1-dir", default="results_phase1")
    ap.add_argument("--phase2-dir", default="results_phase2")
    ap.add_argument("--output-dir", default="results_phase3")
    ap.add_argument("--budget", choices=list(BUDGETS), default="conservative",
                    help="conservative (default) keeps the search small so the "
                         "Deflated Sharpe means something - see the BUDGETS comment")
    ap.add_argument("--no-specialists", action="store_true",
                    help="skip stratum specialists entirely; roughly halves the "
                         "trial count and the DSR penalty with it")
    ap.add_argument("--books", nargs="*", default=["intraday", "medium", "swing"])
    ap.add_argument("--families", nargs="*", default=None,
                    help="Restrict the model families searched (e.g. logit lgbm xgb). "
                         "Fewer families = fewer logged trials = a lower Deflated "
                         "Sharpe hurdle in Phase 5. Decide this BEFORE seeing results.")
    ap.add_argument("--cost-bps", type=float, default=6.0)
    ap.add_argument("--tune-vol", action="store_true",
                    help="Also tune specialists per volatility tercile")
    ap.add_argument("--deep", action="store_true",
                    help="Enable the torch sequence tier (TCN / GRU-Attn / Transformer). "
                         "Off by default: on the live run it took 87%% of the wall clock "
                         "and ranked last. See BUDGETS.")
    ap.add_argument("--max-family-seconds", type=float, default=900.0,
                    help="Wall-clock cap per model family per stratum search")
    ap.add_argument("--selftest", action="store_true")
    args = ap.parse_args()

    cfg = Config(phase1_dir=Path(args.phase1_dir), phase2_dir=Path(args.phase2_dir),
                 output_dir=Path(args.output_dir), budget=args.budget,
                 books=tuple(args.books), cost_bps=args.cost_bps,
                 tune_vol_strata=args.tune_vol,
                 use_specialists=not args.no_specialists,
                 max_family_seconds=args.max_family_seconds)
    global FAMILY_FILTER
    FAMILY_FILTER = args.families
    if args.selftest:
        return run_selftest(cfg)

    setup_logging(cfg.output_dir)
    t_start = time.perf_counter()
    bud = dict(BUDGETS[cfg.budget])
    if args.deep:
        bud["deep"] = True
    LOG.info("=" * 78)
    LOG.info("PHASE 3 - MODEL ZOO, REGIME-AWARE TUNING & PROBABILISTIC FORECASTS")
    LOG.info("=" * 78)
    LOG.info(f"budget={cfg.budget} {bud}")
    LOG.info("optional libs: " + ", ".join(f"{k}={'yes' if v else 'no'}" for k, v in HAVE.items()))
    if not HAVE["torch"]:
        LOG.info("  torch not installed -> deep sequence tier disabled; the sklearn MLP "
                 "still covers the non-linear family. `pip install torch` to enable it.")

    books = {}
    for book in cfg.books:
        try:
            books[book] = run_book(book, cfg, bud)
        except FileNotFoundError as e:
            LOG.error(f"  {book}: {e}")
        except Exception as e:
            LOG.exception(f"  {book} failed: {e}")
    if not books:
        LOG.error("No book produced results. Run Phases 1 and 2 first.")
        return 1

    make_plots(books, cfg)

    checks = []

    def gate(name, value, required, ok):
        checks.append({"name": name, "value": value, "required": required, "pass": bool(ok)})

    for b, r in books.items():
        gate(f"{b}: purge overlap", r["purge_overlap"], "0", r["purge_overlap"] == 0)
        gate(f"{b}: OOF AUC", r["final_auc"], f">= {cfg.gate_min_auc}",
             r["final_auc"] >= cfg.gate_min_auc)
        base = r["baseline"].get("implied_auc_equivalent")
        if base:
            gate(f"{b}: lift over Phase 2 rules", round(r["final_auc"] - base, 4),
                 f">= {cfg.gate_min_lift_over_baseline}",
                 r["final_auc"] - base >= cfg.gate_min_lift_over_baseline)
        gate(f"{b}: calibration ECE", r["ece_after"], f"<= {cfg.gate_max_ece}",
             r["ece_after"] <= cfg.gate_max_ece)
        cov = r["conformal"]["empirical_coverage"]; nom = r["conformal"]["nominal"]
        gate(f"{b}: conformal coverage", round(cov, 4),
             f"within {cfg.gate_conformal_tol} of {nom}",
             abs(cov - nom) <= cfg.gate_conformal_tol)
        vs = r["heads"].get("vol_skill_vs_persistence", float("nan"))
        gate(f"{b}: vol skill vs persistence (H1)", round(vs, 4),
             f">= {cfg.gate_min_vol_skill}", np.isfinite(vs) and vs >= cfg.gate_min_vol_skill)
        p = r["pbo"].get("pbo", float("nan"))
        gate(f"{b}: PBO", p, f"< {cfg.gate_max_pbo}",
             (not np.isfinite(p)) or p < cfg.gate_max_pbo)
        gate(f"{b}: net expectancy/trade", f"{r['economics']['mean_net']*1e4:+.1f}bp",
             "> 0", r["economics"]["mean_net"] > 0)

    verdict = "PASS" if all(c["pass"] for c in checks) else "FAIL"
    report = {"phase": 3, "run_timestamp": datetime.now().isoformat(timespec="seconds"),
              "runtime_seconds": time.perf_counter() - t_start,
              "config": {k: (str(v) if isinstance(v, Path) else v)
                         for k, v in asdict(cfg).items()},
              "budget_settings": bud, "libraries": HAVE, "books": books,
              "gate": {"verdict": verdict, "checks": checks}}
    (cfg.output_dir / "phase3_report.json").write_text(
        json.dumps(report, indent=2, default=str), encoding="utf-8")
    write_report(report, cfg)

    print("\n" + "=" * 78); print("PHASE 3 ACCEPTANCE GATES"); print("=" * 78)
    for c in checks:
        print(f"  [{'PASS' if c['pass'] else 'FAIL'}]  {c['name']:<34} "
              f"{str(c['value']):>12}   (need {c['required']})")
    print("=" * 78); print(f"  GATE VERDICT: {verdict}"); print("=" * 78)
    for b, r in books.items():
        ec = r["economics"]
        print(f"  {b:<9} {r['final_choice']:<10} AUC {r['final_auc']:.4f} | "
              f"{ec['trades_per_week']:>5.1f} trades/wk | "
              f"net {ec['mean_net']*1e4:+.1f}bp/trade | PF {ec['profit_factor']:.2f} | "
              f"{r['router']['n_specialised_cells']}/{r['router']['n_cells']} cells specialised")
    print(f"\n  Outputs in: {cfg.output_dir.resolve()}")
    print(f"  Runtime: {report['runtime_seconds']:.0f}s")
    print("\n  Next: share results_phase3/phase3_report.md, then Phase 4.")
    return 0 if verdict == "PASS" else 2


if __name__ == "__main__":
    sys.exit(main())
