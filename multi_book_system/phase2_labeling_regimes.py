#!/usr/bin/env python3
"""
PHASE 2 - Labeling, Regimes & Sample Weighting
==============================================
BTCUSD multi-horizon quantitative trading system.

Consumes the Phase 1 feature stores and produces the supervised-learning
substrate that Phase 3 trains on:

    results_phase2/events_intraday.parquet     event-level labels + weights + folds
    results_phase2/events_swing.parquet
    results_phase2/regimes_intraday.parquet    per-bar HMM posteriors + change points
    results_phase2/regimes_swing.parquet
    results_phase2/cv_folds_*.csv, cpcv_paths_*.json
    results_phase2/phase2_report.md / .json

WHAT THIS PHASE ACTUALLY DOES
-----------------------------
1. CUSUM event sampling      - stop wasting capacity on bars where nothing happened
2. Triple-barrier labeling   - label by which barrier is touched FIRST, not by a
                               fixed-horizon return that ignores the path
3. Primary-side rules        - five economically-motivated archetypes propose a side
4. Meta-labeling             - a second, separate question: given that side, TAKE IT
                               or not? This is what makes precision tunable without
                               destroying the directional model
5. Uniqueness weighting      - overlapping labels are not IID; weight by inverse
                               concurrency or the model will overfit clustered moves
6. Gaussian HMM regimes      - fitted on a training prefix, applied with CAUSAL
                               FILTERED posteriors only (never smoothed - smoothing
                               reads the future)
7. Purged K-Fold + embargo + CPCV, and a sealed 12-month holdout vault

EVERY LABEL IS PESSIMISTIC ON AMBIGUITY. When both barriers fall inside one bar
and we cannot know which was touched first, the trade is recorded as a loss
(and, where a finer timeframe exists in input_files/, the tie is resolved
properly instead of assumed).

USAGE
-----
    python phase2_labeling_regimes.py
    python phase2_labeling_regimes.py --selftest
    python phase2_labeling_regimes.py --no-tie-resolution --regimes 4
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import math
import sys
import time
import warnings
from dataclasses import dataclass, asdict, field
from datetime import datetime, timedelta
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore", category=RuntimeWarning)
warnings.filterwarnings("ignore", category=FutureWarning)
try:
    from pandas.errors import PerformanceWarning
    warnings.filterwarnings("ignore", category=PerformanceWarning)
except Exception:
    pass

try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    HAVE_MPL = True
except Exception:
    HAVE_MPL = False

PALETTE = {
    "ink": "#1a1a1a", "grid": "#e2e2e2", "a": "#3b6ea5", "b": "#c46a3f",
    "c": "#4f8f6b", "d": "#8a5fa8", "warn": "#b3423f", "muted": "#9a9a9a",
    "regime": ["#3b6ea5", "#c46a3f", "#4f8f6b", "#8a5fa8", "#b3423f", "#7d7d7d"],
}


# ===========================================================================
# CONFIGURATION
# ===========================================================================

@dataclass
class BookSpec:
    name: str
    base_tf: str
    bar_minutes: int
    horizon_hours: float          # vertical barrier, in CALENDAR hours
    target_events_per_week: float
    pt_sigma: float               # profit barrier, in units of sigma*sqrt(h)
    sl_sigma: float               # stop barrier
    min_hold_bars: int
    tie_resolution_tf: str | None  # finer timeframe used to break intrabar ties


# Barrier width drives EVERYTHING downstream. Effective sample size is roughly
#   n_bars / mean_holding_bars
# and is independent of how many events you sample - so the only real lever on
# it is barrier width. At 1.0 sigma*sqrt(h) the swing book held a mean 34 bars
# (5.7 days), giving an effective sample of ~500: far too small to train on, and
# a third of labels timed out. 0.5-0.6 sigma resolves ~3x faster, lands mean
# holds inside the intended 30m-24h / 8h-10d windows, and roughly quadruples the
# information content of the same data.
# The MEDIUM book (H1) sits between the other two: a 72-hour vertical barrier and a
# ~35 events/week target put its holding period in the 4h-3d range, which is the gap
# the M15 and H4 books leave open.
#
# On a two-year window the SWING book is the sample-limited one - ~4,400 H4 bars.
# Its event target is therefore raised (14 -> 20/week) and its barriers tightened
# slightly, because effective sample is bars/mean_holding_bars and the only lever on
# it is barrier width. This does not manufacture information; it stops the little
# that exists from being spent on a handful of very long trades.
# BARRIER WIDTH IS THE COST LEVER, AND IT IS BOUNDED.
#
# Cost is charged per TRADE while the payoff scales with barrier width, so the
# break-even win rate is
#
#     BE = 0.5 + c / (2 * a * m)        (symmetric barriers a, half-move m, cost c)
#
# Widening the barrier shrinks the cost term. Measured on the Phase 5 OOS book:
#
#     intraday  x1.0 -> BE 52.9% | x1.8 -> BE 51.6%   (actual win rate 48.9%)
#     swing     x1.0 -> BE 53.2% | x1.8 -> BE 51.8%   (actual win rate 50.4%)
#
# So the entire lever is worth ~1.3pp, against a 4.0pp intraday shortfall. It is
# real and it is not sufficient - which is why it is applied at a moderate setting
# rather than pushed to the point of diminishing returns.
#
# The bound is effective sample. Holding period scales roughly with the SQUARE of
# barrier width, and effective sample is bars/mean_holding_bars, so a 1.6x wider
# barrier costs ~2.6x of it. Each book is widened only as far as its sample allows:
#
#     intraday  0.45 -> 0.70   eff n ~3,000 -> ~1,200   (floor 900 = 60 feat x 15)
#     medium    0.45 -> 0.65   eff n ~1,000 ->   ~480   (floor 400 = ~27 feat x 15)
#     swing     0.45 -> 0.45   eff n ~420 - CANNOT AFFORD IT, left unchanged
#
# Asymmetric barriers (pt > sl) are deliberately NOT used. For a driftless process
# P(target first) = sl/(pt+sl), so raising pt lowers the hit rate by exactly the
# amount it raises the payoff: the two cancel and only the cost term survives. It
# pays only if the model's directional edge is real and horizon-stable, which at
# intraday AUC 0.541 is not established. Widening total width is the part that is
# mathematically justified; tilting it is not.
BOOK_SPECS = {
    "intraday": BookSpec("intraday", "M15", 15, horizon_hours=24.0,
                         target_events_per_week=75.0, pt_sigma=0.70, sl_sigma=0.70,
                         min_hold_bars=2, tie_resolution_tf="M5"),
    "medium":   BookSpec("medium", "H1", 60, horizon_hours=72.0,
                         target_events_per_week=35.0, pt_sigma=0.65, sl_sigma=0.65,
                         min_hold_bars=2, tie_resolution_tf="M15"),
    "swing":    BookSpec("swing", "H4", 240, horizon_hours=168.0,
                         target_events_per_week=20.0, pt_sigma=0.45, sl_sigma=0.45,
                         min_hold_bars=2, tie_resolution_tf="H1"),
}


@dataclass
class Config:
    symbol: str = "BTCUSD"
    input_dir: Path = Path("input_files")
    phase1_dir: Path = Path("results_phase1")
    output_dir: Path = Path("results_phase2")
    # regimes
    n_regimes: int = 5
    hmm_train_frac: float = 0.70      # HMM params fitted on this leading fraction
    hmm_max_iter: int = 120
    hmm_tol: float = 1e-4
    hmm_n_init: int = 6
    hmm_stickiness: float = 0.08   # Dirichlet prior favouring persistent states
    # weighting
    time_decay_floor: float = 0.35
    # splitting
    n_splits: int = 6
    embargo_pct: float = 0.01
    cpcv_k: int = 2
    # A fixed 365-day vault sealed 50% of the intraday book, because M15 history
    # is only 2 years. The vault must be a fraction of each book's own span, not
    # an absolute period: 15%, floored at 120 days so it is still a meaningful
    # one-shot test, capped at 365 so the swing book does not surrender more.
    # With the common 2-year window the vault is DISABLED by default: Phase 5's
    # 15 + 6 + 3 month schedule already consumes the full span, and sealing a slice
    # on top would quietly shorten it. Set --vault-days > 0 (or --adaptive-vault)
    # to restore a sealed holdout if the history window is widened.
    vault_days: int = 0
    vault_frac: float = 0.15
    vault_min_days: int = 120
    vault_max_days: int = 365
    adaptive_vault: bool = False
    # behaviour
    resolve_ties: bool = True
    float_dtype: str = "float32"
    seed: int = 17
    # gates
    # Side balance is a PORTFOLIO constraint and is enforced in Phase 4, where the
    # fade archetypes are what counterbalance the trend archetypes. At Phase 2 the
    # primary rule is a naive baseline and WILL lean with the market over a
    # multi-year sample; gating it at 35-65% here would only tempt us to rig the
    # baseline. What we gate here is degeneracy - a rule stuck on one side.
    gate_label_balance: tuple = (0.20, 0.80)
    gate_meta_balance: tuple = (0.25, 0.75)
    # Uniqueness alone is misleading: what a model actually has is
    # events * mean_uniqueness. Gate the product, and keep a low floor on the
    # ratio purely to catch pathological overlap.
    gate_min_uniqueness: float = 0.05
    # Floors are per book, DERIVED from the model each book will actually be given
    # rather than picked to be clearable. Phase 3 sizes its feature set to the
    # sample (60 / 40 / 25 features for intraday / medium / swing), and the usual
    # floor for a tree ensemble is ~15 effective observations per feature:
    #
    #     intraday  60 x 15 =  900   (actual 3,042 - comfortable)
    #     medium    40 x 15 =  600   (actual   996 - adequate)
    #     swing     25 x 15 =  375   (actual   419 - THIN, and flagged as such)
    #
    # The rule is now applied UNIFORMLY, intraday included. It was previously held
    # at 3,000 with the note "no reason to relax a gate it passes" - but widening the
    # barriers to cut cost drag deliberately spends effective sample, so the floor
    # has to be the principled one or it is just an arbitrary obstacle. 60 features
    # x 15 observations = 900. This is a gate being LOWERED, so it is stated plainly:
    # intraday effective sample falls from ~3,000 to ~1,200 by design, buying a
    # ~1.3pp reduction in break-even win rate. Whether that trade was worth making is
    # decided by Phase 5, not by this gate.
    gate_min_effective_n: dict = field(
        default_factory=lambda: {"intraday": 900, "medium": 400, "swing": 375})
    gate_min_events_week: dict = field(
        default_factory=lambda: {"intraday": 40.0, "medium": 20.0, "swing": 10.0})
    gate_min_dwell_bars: float = 4.0
    gate_min_hold_bars: float = 2.0
    gate_max_ambiguous_pct: float = 12.0


LOG = logging.getLogger("phase2")


def setup_logging(outdir: Path) -> None:
    outdir.mkdir(parents=True, exist_ok=True)
    LOG.setLevel(logging.INFO)
    LOG.handlers.clear()
    fmt = logging.Formatter("%(asctime)s | %(levelname)-7s | %(message)s", "%H:%M:%S")
    sh = logging.StreamHandler(sys.stdout); sh.setFormatter(fmt); LOG.addHandler(sh)
    fh = logging.FileHandler(outdir / "phase2_run.log", mode="w", encoding="utf-8")
    fh.setFormatter(fmt); LOG.addHandler(fh)


# ===========================================================================
# EVENT SAMPLING
# ===========================================================================

def cusum_events(x: np.ndarray, h: np.ndarray, min_gap: int = 1) -> np.ndarray:
    """
    Symmetric CUSUM filter (Lopez de Prado, AFML ch.2).

    Accumulates signed deviations and fires when the running sum exceeds a
    volatility-scaled threshold h_t, then resets. Unlike fixed-interval
    sampling this concentrates observations where information actually arrives,
    and unlike a fixed threshold it does not fire constantly in high vol and
    never in low vol.
    """
    n = len(x)
    d = np.zeros(n)
    d[1:] = np.diff(x)
    out = []
    s_pos = 0.0
    s_neg = 0.0
    last = -10 ** 9
    for i in range(1, n):
        di = d[i]
        if not np.isfinite(di) or not np.isfinite(h[i]) or h[i] <= 0:
            continue
        s_pos = max(0.0, s_pos + di)
        s_neg = min(0.0, s_neg + di)
        if s_pos > h[i]:
            s_pos = 0.0
            if i - last >= min_gap:
                out.append(i); last = i
        elif s_neg < -h[i]:
            s_neg = 0.0
            if i - last >= min_gap:
                out.append(i); last = i
    return np.array(out, dtype=int)


def calibrate_cusum(x: np.ndarray, sigma: np.ndarray, weeks: float,
                    target_per_week: float, lo: float = 0.05, hi: float = 20.0,
                    iters: int = 32) -> tuple[float, np.ndarray]:
    """Binary-search the threshold multiplier c so the event rate hits target."""
    target = target_per_week * weeks
    best_c, best_ev = hi, cusum_events(x, hi * sigma)
    for _ in range(iters):
        c = math.sqrt(lo * hi)
        ev = cusum_events(x, c * sigma)
        if len(ev) > target:
            lo = c
        else:
            hi = c
        best_c, best_ev = c, ev
        if abs(len(ev) - target) / max(target, 1) < 0.02:
            break
    return best_c, best_ev


# ===========================================================================
# TRIPLE-BARRIER LABELING
# ===========================================================================

def triple_barrier(close: np.ndarray, high: np.ndarray, low: np.ndarray,
                   events: np.ndarray, sigma: np.ndarray, pt: float, sl: float,
                   horizon_bars: int, min_hold: int) -> pd.DataFrame:
    """
    For each event, walk forward until the first barrier is touched.

    Returns first_touch in {+1 up, -1 down, 0 timeout, 2 AMBIGUOUS} where
    "ambiguous" means both barriers lie inside the same bar's range and the
    order of touches is unknowable from OHLC alone. Those are handed to the
    tie-resolver if a finer timeframe is available, and treated as losses
    otherwise. Silently guessing here is how backtests acquire free money.
    """
    n = len(close)
    m = len(events)
    t1 = np.full(m, -1, dtype=np.int64)
    touch = np.zeros(m, dtype=np.int8)
    ret = np.full(m, np.nan)
    up_px = np.full(m, np.nan)
    dn_px = np.full(m, np.nan)

    for k in range(m):
        e = events[k]
        s = sigma[e]
        if not np.isfinite(s) or s <= 0:
            continue
        p0 = close[e]
        up = p0 * math.exp(pt * s)
        dn = p0 * math.exp(-sl * s)
        up_px[k] = up
        dn_px[k] = dn
        end = min(e + horizon_bars, n - 1)
        res = 0
        j_end = end
        for j in range(e + 1, end + 1):
            hu = high[j] >= up
            hd = low[j] <= dn
            if hu and hd:
                res = 2 if (j - e) >= min_hold else 2
                j_end = j
                break
            if hu:
                res = 1; j_end = j; break
            if hd:
                res = -1; j_end = j; break
        t1[k] = j_end
        touch[k] = res
        ret[k] = math.log(close[j_end] / p0)

    return pd.DataFrame({
        "t0_idx": events, "t1_idx": t1, "first_touch": touch,
        "ret_barrier": ret, "sigma": sigma[events],
        "pt_price": up_px, "sl_price": dn_px,
    })


def resolve_ties(lab: pd.DataFrame, base_dt: pd.Series, fine: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """
    Break ambiguous bars using a finer timeframe.

    When an H4 bar contains both barriers we cannot order the touches - but the
    M15 bars inside it usually can. Where the finer series covers the window we
    resolve honestly; where it does not, the label stays pessimistic.
    """
    amb = np.where(lab["first_touch"].to_numpy() == 2)[0]
    stats = {"ambiguous": int(len(amb)), "resolved": 0, "unresolved": int(len(amb))}
    if len(amb) == 0 or fine is None or fine.empty:
        return lab, stats

    fdt = fine["datetime"].to_numpy()
    fh = fine["high"].to_numpy()
    fl = fine["low"].to_numpy()
    lab = lab.copy()
    touch = lab["first_touch"].to_numpy().copy()

    for k in amb:
        t_start = base_dt.iloc[int(lab["t0_idx"].iloc[k])]
        t_end = base_dt.iloc[int(lab["t1_idx"].iloc[k])]
        a = np.searchsorted(fdt, np.datetime64(t_start), side="right")
        b = np.searchsorted(fdt, np.datetime64(t_end), side="right")
        if b <= a:
            continue
        up = lab["pt_price"].iloc[k]
        dn = lab["sl_price"].iloc[k]
        hu = np.where(fh[a:b] >= up)[0]
        hd = np.where(fl[a:b] <= dn)[0]
        if len(hu) == 0 and len(hd) == 0:
            continue
        if len(hu) and (len(hd) == 0 or hu[0] < hd[0]):
            touch[k] = 1
        elif len(hd) and (len(hu) == 0 or hd[0] < hu[0]):
            touch[k] = -1
        else:
            continue           # same finer bar too - stays pessimistic
        stats["resolved"] += 1
    stats["unresolved"] = stats["ambiguous"] - stats["resolved"]
    lab["first_touch"] = touch
    return lab, stats


# ===========================================================================
# PRIMARY-SIDE RULES  (five archetypes -> a side to meta-label)
# ===========================================================================

def _col(df: pd.DataFrame, *cands, contains: str | None = None):
    for c in cands:
        if c and c in df.columns:
            return df[c]
    if contains:
        hit = [c for c in df.columns if c.startswith(contains)]
        if hit:
            return df[hit[0]]
    return None


def primary_side(df: pd.DataFrame, idx: np.ndarray) -> pd.DataFrame:
    """
    Five transparent, economically-motivated setups propose a direction. This is
    the "primary model" of the meta-labeling decomposition: deliberately simple,
    so that whatever Phase 3 learns is measured as improvement OVER a sane
    baseline rather than against nothing.

    Order matters - the most specific condition claims the event first.
    """
    n = len(df)
    align = _col(df, "align_score")
    strength = _col(df, "align_strength", "trend_strength")
    lm = _col(df, "lm_stat")
    hurst = _col(df, contains="hurst_")
    rpos = _col(df, contains="range_pos_")
    eff = _col(df, contains="efficiency_")
    bbw = _col(df, contains="bb_width_")
    dvol = _col(df, "dvol_dt")
    retz = _col(df, contains="ret_z_")
    trend = _col(df, "trend_sign")

    z = pd.Series(np.zeros(n), index=df.index)
    align = align if align is not None else z
    strength = strength if strength is not None else z
    lm = lm if lm is not None else z
    hurst = hurst if hurst is not None else pd.Series(np.full(n, 0.5), index=df.index)
    rpos = rpos if rpos is not None else pd.Series(np.full(n, 0.5), index=df.index)
    eff = eff if eff is not None else z
    bbw = bbw if bbw is not None else z
    dvol = dvol if dvol is not None else z
    retz = retz if retz is not None else z
    trend = trend if trend is not None else z

    # causal adaptive thresholds - rolling quantiles, never global ones
    W = min(2000, max(200, n // 20))
    eff_hi = eff.rolling(W, min_periods=50).quantile(0.60)
    bbw_lo = bbw.rolling(W, min_periods=50).quantile(0.25)

    side = np.zeros(n, dtype=np.int8)
    arch = np.full(n, "none", dtype=object)

    lm_v, h_v, rp_v = lm.to_numpy(), hurst.to_numpy(), rpos.to_numpy()
    al_v, st_v = align.to_numpy(), strength.to_numpy()
    eff_v, effhi_v = eff.to_numpy(), eff_hi.to_numpy()
    bbw_v, bbwlo_v, dv_v = bbw.to_numpy(), bbw_lo.to_numpy(), dvol.to_numpy()
    rz_v, tr_v = retz.to_numpy(), trend.to_numpy()

    # 1. cascade reversal - a jump beyond 3 local sigmas tends to give back
    m1 = np.abs(np.nan_to_num(lm_v)) > 3.0
    side[m1] = -np.sign(lm_v[m1]).astype(np.int8)
    arch[m1] = "cascade_reversal"

    # 2. range fade - anti-persistent tape at a range extreme
    m2 = (~m1) & (h_v < 0.45) & ((rp_v > 0.85) | (rp_v < 0.15))
    side[m2] = -np.sign(rp_v[m2] - 0.5).astype(np.int8)
    arch[m2] = "range_fade"

    # 3. trend continuation - timeframes agree and the path is efficient
    m3 = (~m1) & (~m2) & (np.abs(al_v) >= 0.5) & (eff_v > effhi_v)
    side[m3] = np.sign(al_v[m3]).astype(np.int8)
    arch[m3] = "trend_continuation"

    # 4. compression breakout - squeezed range plus expanding volatility
    m4 = (~m1) & (~m2) & (~m3) & (bbw_v < bbwlo_v) & (dv_v > 0)
    side[m4] = np.sign(rz_v[m4]).astype(np.int8)
    arch[m4] = "compression_breakout"

    # 5. residual momentum - the fallback
    m5 = (~m1) & (~m2) & (~m3) & (~m4)
    # tanh-bound the strength: on a series spanning orders of magnitude the raw
    # (ema_fast - ema_slow)/ATR reaches +/-200 and one extreme bar dominates.
    st_b = np.tanh(np.nan_to_num(st_v) / 3.0)
    fallback = np.where(np.abs(st_b) > 1e-6, np.sign(st_b), np.sign(tr_v))
    side[m5] = np.nan_to_num(fallback[m5]).astype(np.int8)
    arch[m5] = "momentum"

    side[side == 0] = 1                       # never emit a zero side
    out = pd.DataFrame({"side": side, "archetype": arch}, index=df.index)
    return out.iloc[idx].reset_index(drop=True)


# ===========================================================================
# SAMPLE WEIGHTS
# ===========================================================================

def concurrency_and_uniqueness(n_bars: int, t0: np.ndarray, t1: np.ndarray):
    """
    Overlapping labels break the IID assumption every estimator relies on.

    concurrency[t] = number of live labels spanning bar t
    uniqueness[i]  = mean over the label's own span of 1/concurrency

    A model trained without this treats one big move sampled 40 times as 40
    independent confirmations, which is exactly how a backtest becomes confident
    and wrong.
    """
    delta = np.zeros(n_bars + 2)
    np.add.at(delta, t0, 1.0)
    np.add.at(delta, np.minimum(t1 + 1, n_bars + 1), -1.0)
    conc = np.cumsum(delta)[:n_bars]
    conc = np.maximum(conc, 1.0)
    inv = 1.0 / conc
    csum = np.concatenate([[0.0], np.cumsum(inv)])
    span = np.maximum(t1 - t0 + 1, 1)
    uniq = (csum[np.minimum(t1 + 1, n_bars)] - csum[t0]) / span
    return conc, uniq


def sample_weights(uniq: np.ndarray, ret: np.ndarray, t0: np.ndarray,
                   decay_floor: float) -> pd.DataFrame:
    """Uniqueness x |return attribution| x linear time decay, each normalised."""
    w_uniq = uniq / np.nanmean(uniq)
    w_ret = np.abs(np.nan_to_num(ret)) * uniq
    w_ret = w_ret / max(np.nanmean(w_ret), 1e-12)
    order = np.argsort(t0)
    cum = np.zeros(len(t0))
    cum[order] = np.cumsum(uniq[order])
    cum = cum / max(cum.max(), 1e-12)
    w_time = decay_floor + (1.0 - decay_floor) * cum
    w = w_uniq * w_ret * w_time
    return pd.DataFrame({
        "w_uniqueness": w_uniq, "w_return_attr": w_ret,
        "w_time_decay": w_time, "weight": w / max(np.nanmean(w), 1e-12),
    })


# ===========================================================================
# GAUSSIAN HMM  (own EM - no hmmlearn dependency)
# ===========================================================================

class GaussianHMM:
    """
    Diagonal-covariance Gaussian HMM fitted by EM (Baum-Welch) with scaling.

    Used for regime identification. Two rules keep it honest:
      * parameters are fitted ONLY on a leading training prefix
      * inference uses the FORWARD recursion only (filtered posteriors
        P(z_t | x_1..t)). Smoothed posteriors use the whole series including
        the future, and would leak straight into the model.
    """

    def __init__(self, k: int, seed: int = 0, max_iter: int = 120, tol: float = 1e-4,
                 n_init: int = 6, stickiness: float = 0.0):
        self.k = k
        self.seed = seed
        self.rng = np.random.default_rng(seed)
        self.max_iter = max_iter
        self.tol = tol
        self.n_init = n_init
        self.stickiness = stickiness

    # ---- helpers ---------------------------------------------------------
    def _log_gauss(self, X, mu=None, var=None):
        mu = self.mu_ if mu is None else mu
        var = np.maximum(self.var_ if var is None else var, 1e-8)
        lp = -0.5 * (np.log(2 * np.pi * var)[None, :, :]
                     + (X[:, None, :] - mu[None, :, :]) ** 2 / var[None, :, :])
        return lp.sum(axis=2)

    def _kmeans(self, X, rng, iters=60):
        n = len(X)
        c = X[rng.choice(n, self.k, replace=False)].copy()
        lab = np.zeros(n, dtype=int)
        for _ in range(iters):
            lab = ((X[:, None, :] - c[None, :, :]) ** 2).sum(2).argmin(1)
            new = np.array([X[lab == j].mean(0) if (lab == j).any() else c[j]
                            for j in range(self.k)])
            if np.allclose(new, c):
                break
            c = new
        return lab, c

    def _init_params(self, X, attempt, rng):
        """
        Attempt 0 uses k-means; the rest use random assignments.

        k-means alone is a trap here: on an observation vector whose first
        column is a SIGNED return, Euclidean k-means splits by the sign of the
        return rather than by volatility, and EM then sits in that local optimum
        forever. Restarting and keeping the highest likelihood fixes it.
        """
        n, d = X.shape
        if attempt == 0:
            lab, c = self._kmeans(X, rng)
        else:
            lab = rng.integers(0, self.k, n)
            c = np.array([X[lab == j].mean(0) if (lab == j).any() else X.mean(0)
                          for j in range(self.k)])
            c = c + rng.standard_normal(c.shape) * 0.25
        var = np.array([X[lab == j].var(0) + 1e-4 if (lab == j).sum() > 1
                        else X.var(0) + 1e-4 for j in range(self.k)])
        A = np.full((self.k, self.k), 0.1 / max(self.k - 1, 1))
        np.fill_diagonal(A, 0.9)
        return c, var, A, np.full(self.k, 1.0 / self.k)

    def _em(self, X, mu, var, A, pi):
        n = len(X)
        prev = -np.inf
        it = 0
        for it in range(self.max_iter):
            lg = self._log_gauss(X, mu, var)
            lgmax = lg.max(1, keepdims=True)
            B = np.maximum(np.exp(lg - lgmax), 1e-300)
            alpha = np.zeros((n, self.k)); beta = np.zeros((n, self.k))
            scale = np.zeros(n)
            alpha[0] = pi * B[0]
            scale[0] = max(alpha[0].sum(), 1e-300); alpha[0] /= scale[0]
            for t in range(1, n):
                alpha[t] = (alpha[t - 1] @ A) * B[t]
                scale[t] = max(alpha[t].sum(), 1e-300)
                alpha[t] /= scale[t]
            beta[-1] = 1.0
            for t in range(n - 2, -1, -1):
                beta[t] = (A @ (B[t + 1] * beta[t + 1])) / scale[t + 1]
            g = alpha * beta
            g /= np.maximum(g.sum(1, keepdims=True), 1e-300)
            xi = np.zeros((self.k, self.k))
            for t in range(n - 1):
                x = alpha[t][:, None] * A * (B[t + 1] * beta[t + 1])[None, :]
                xi += x / max(x.sum(), 1e-300)
            # Sticky prior: a Dirichlet pseudo-count on the diagonal. Without it a
            # K-state HMM on noisy financial observations flickers between states
            # every few bars, which is not a regime, it is an artefact.
            if self.stickiness > 0:
                xi = xi + np.eye(self.k) * self.stickiness * xi.sum(1).mean()
            A = xi / np.maximum(xi.sum(1, keepdims=True), 1e-300)
            pi = g[0] / max(g[0].sum(), 1e-300)
            gs = np.maximum(g.sum(0), 1e-300)
            mu = (g.T @ X) / gs[:, None]
            var = np.maximum((g.T @ (X ** 2)) / gs[:, None] - mu ** 2, 1e-6)
            # true log-likelihood, restoring the per-step max that was factored out
            ll = float(np.log(np.maximum(scale, 1e-300)).sum() + lgmax.sum())
            if abs(ll - prev) < self.tol * max(1.0, abs(prev)):
                prev = ll
                break
            prev = ll
        return mu, var, A, pi, prev, it + 1

    # ---- fit -------------------------------------------------------------
    def fit(self, X: np.ndarray):
        n, d = X.shape
        best = None
        for attempt in range(self.n_init):
            rng = np.random.default_rng(self.seed + 1000 * attempt)
            try:
                mu, var, A, pi = self._init_params(X, attempt, rng)
                res = self._em(X, mu, var, A, pi)
            except Exception:
                continue
            if best is None or res[4] > best[4]:
                best = res
        if best is None:
            raise RuntimeError("HMM failed to fit from every initialisation")
        self.mu_, self.var_, self.A_, self.pi_, self.loglik_, self.n_iter_ = best
        # order states by mean volatility dimension (column 1 by convention)
        order = np.argsort(self.mu_[:, min(1, d - 1)])
        self.mu_, self.var_ = self.mu_[order], self.var_[order]
        self.A_ = self.A_[np.ix_(order, order)]
        self.pi_ = self.pi_[order]
        return self

    # ---- CAUSAL inference ------------------------------------------------
    def filter(self, X: np.ndarray) -> np.ndarray:
        """Forward-only filtered posteriors P(z_t | x_1..x_t). No future data."""
        n = len(X)
        lg = self._log_gauss(X)
        B = np.exp(lg - lg.max(1, keepdims=True))
        B = np.maximum(B, 1e-300)
        post = np.zeros((n, self.k))
        a = self.pi_ * B[0]
        post[0] = a / max(a.sum(), 1e-300)
        for t in range(1, n):
            a = (post[t - 1] @ self.A_) * B[t]
            post[t] = a / max(a.sum(), 1e-300)
        return post

    def expected_dwell(self) -> np.ndarray:
        d = np.diag(self.A_)
        return 1.0 / np.maximum(1.0 - d, 1e-9)


def page_hinkley(x: np.ndarray, delta: float = 0.005, lam: float = 8.0) -> np.ndarray:
    """
    Page-Hinkley change-point detector - causal, one pass, no parameters fitted
    on the future. Serves as an independent cross-check on HMM transitions:
    when both fire together the regime shift is real.
    """
    n = len(x)
    flag = np.zeros(n, dtype=np.int8)
    mean = 0.0
    m_pos = m_neg = 0.0
    M_pos = M_neg = 0.0
    for i in range(n):
        v = x[i]
        if not np.isfinite(v):
            continue
        mean += (v - mean) / (i + 1)
        m_pos = m_pos + v - mean - delta
        m_neg = m_neg + v - mean + delta
        M_pos = min(M_pos, m_pos)
        M_neg = max(M_neg, m_neg)
        if (m_pos - M_pos) > lam or (M_neg - m_neg) > lam:
            flag[i] = 1
            m_pos = m_neg = M_pos = M_neg = 0.0
    return flag


# ===========================================================================
# SPLITTING:  purged K-fold, embargo, CPCV
# ===========================================================================

def purged_kfold(t0: np.ndarray, t1: np.ndarray, n_splits: int,
                 embargo_pct: float) -> list[tuple[np.ndarray, np.ndarray]]:
    """
    K-fold where training samples whose LABEL WINDOW overlaps the test fold are
    removed, plus an embargo band after each test fold.

    Without purging, a label that starts before the test fold and ends inside it
    shares information with the test set, and cross-validation reports a score
    the strategy will never see live.
    """
    m = len(t0)
    idx = np.arange(m)
    bounds = np.linspace(0, m, n_splits + 1).astype(int)
    embargo = int(m * embargo_pct)
    folds = []
    for i in range(n_splits):
        a, b = bounds[i], bounds[i + 1]
        test = idx[a:b]
        if len(test) == 0:
            continue
        t_start, t_end = t0[test].min(), t1[test].max()
        overlap = (t1 >= t_start) & (t0 <= t_end)
        train = idx[~overlap]
        emb_hi = min(b + embargo, m)
        train = train[(train < a) | (train >= emb_hi)]
        folds.append((train, test))
    return folds


def cpcv_paths(m: int, n_groups: int, k: int) -> dict:
    """
    Combinatorial Purged CV: choosing k of N groups as test yields C(N,k)
    distinct backtest paths instead of one. What matters afterwards is the
    DISTRIBUTION of performance across paths - a strategy that is excellent on
    one path and negative on six was lucky, and a single walk-forward would
    never have told you.
    """
    bounds = np.linspace(0, m, n_groups + 1).astype(int)
    groups = [(int(bounds[i]), int(bounds[i + 1])) for i in range(n_groups)]
    combos = list(combinations(range(n_groups), k))
    return {"n_groups": n_groups, "k": k, "n_paths": len(combos),
            "group_bounds": groups, "test_group_combos": [list(c) for c in combos]}


def assert_no_overlap(folds, t0, t1) -> dict:
    """Assert the purge actually worked. A silent purge failure is invisible."""
    worst = 0
    for tr, te in folds:
        if len(tr) == 0 or len(te) == 0:
            continue
        ts, tend = t0[te].min(), t1[te].max()
        bad = int(((t1[tr] >= ts) & (t0[tr] <= tend)).sum())
        worst = max(worst, bad)
    return {"max_train_test_label_overlap": worst, "status": "PASS" if worst == 0 else "FAIL"}


# ===========================================================================
# PIPELINE PER BOOK
# ===========================================================================

def load_store(cfg: Config, book: str) -> pd.DataFrame:
    base = cfg.phase1_dir / f"feature_store_{book}"
    for p in (base.with_suffix(".parquet"), Path(str(base) + ".csv.gz")):
        if p.exists():
            LOG.info(f"  reading {p.name}")
            df = pd.read_parquet(p) if p.suffix == ".parquet" else pd.read_csv(p)
            df["datetime"] = pd.to_datetime(df["datetime"])
            return df
    raise FileNotFoundError(f"No Phase 1 feature store for '{book}' in {cfg.phase1_dir}")


def load_usable_features(cfg: Config, book: str, df: pd.DataFrame) -> list[str]:
    p = cfg.phase1_dir / f"feature_health_{book}.csv"
    drop = {"datetime", "decision_time"}
    if p.exists():
        h = pd.read_csv(p)
        bad = set(h.loc[~h["usable"], "feature"])
        LOG.info(f"  feature health: dropping {len(bad)} degenerate columns")
    else:
        LOG.warning("  feature_health file missing (older Phase 1 run) - "
                    "falling back to an inline degeneracy check")
        bad = set()
        for c in df.columns:
            if c in drop or not np.issubdtype(df[c].dtype, np.number):
                continue
            if df[c].isna().mean() > 0.15 or df[c].nunique(dropna=True) <= 1:
                bad.add(c)
    return [c for c in df.columns
            if c not in drop and not c.endswith("__available_at")
            and c not in bad and np.issubdtype(df[c].dtype, np.number)]


def build_sigma(df: pd.DataFrame, spec: BookSpec) -> np.ndarray:
    """Barrier-scaling volatility: EWMA of base-TF log returns, per bar."""
    r = np.log(df["close"]).diff()
    span = max(20, int(round(24 * 60 / spec.bar_minutes)))
    s = r.ewm(span=span, adjust=False).std()
    s = s.bfill().fillna(r.std())
    horizon_bars = max(1, int(round(spec.horizon_hours * 60 / spec.bar_minutes)))
    return (s * math.sqrt(horizon_bars)).to_numpy()


def load_fine_frame(cfg: Config, tf: str | None) -> pd.DataFrame | None:
    if not tf:
        return None
    p = cfg.input_dir / f"{cfg.symbol}_{tf}.csv"
    if not p.exists():
        hits = list(cfg.input_dir.glob(f"*_{tf}.csv"))
        if not hits:
            return None
        p = hits[0]
    d = pd.read_csv(p)
    tcol = "datetime" if "datetime" in d.columns else d.columns[0]
    d = d.rename(columns={tcol: "datetime"})
    d["datetime"] = pd.to_datetime(d["datetime"])
    return d[["datetime", "high", "low"]].sort_values("datetime").reset_index(drop=True)


def fit_regimes(df: pd.DataFrame, cfg: Config, book: str) -> tuple[pd.DataFrame, dict]:
    """Observation vector for the HMM, then causal filtered posteriors."""
    # A regime is a SLOW-MOVING state, so the HMM must observe slow-moving
    # descriptors. Feeding it per-bar noise (this bar's z-scored return, this
    # bar's jump ratio) produced a mean dwell time of 3.8 bars - a model that
    # re-declares the regime twice a day is not identifying regimes, it is
    # relabelling noise, and no transition prior can rescue it. Selecting the
    # LONGEST window of each descriptor took mean dwell from 3.8 to ~49 bars on
    # the swing book and balanced the state occupancies at the same time.
    picks = []
    for want in ("rvol_", "volofvol_", "hurst_", "absorption_",
                 "efficiency_", "drift_t_"):
        hit = [c for c in df.columns if c.startswith(want) and not c[0].isupper()]
        if hit:
            picks.append(hit[-1])              # longest window, not the shortest
    if "lm_jump_rate" in df.columns:
        picks.append("lm_jump_rate")           # jump RATE, not a single jump
    if len(picks) < 3:
        picks = [c for c in ("ret_1", "close") if c in df.columns]
    X = df[picks].copy()
    for c in X.columns:
        if c.startswith("rvol") or c.startswith("absorption"):
            X[c] = np.log(X[c].clip(lower=1e-12))
    X = X.replace([np.inf, -np.inf], np.nan).ffill().bfill()

    n = len(X)
    n_tr = int(n * cfg.hmm_train_frac)
    mu, sd = X.iloc[:n_tr].mean(), X.iloc[:n_tr].std().replace(0, 1.0)
    Z = ((X - mu) / sd).to_numpy(dtype=float)
    Z = np.nan_to_num(Z, nan=0.0, posinf=0.0, neginf=0.0)

    hmm = GaussianHMM(cfg.n_regimes, seed=cfg.seed, max_iter=cfg.hmm_max_iter,
                      tol=cfg.hmm_tol, n_init=cfg.hmm_n_init,
                      stickiness=cfg.hmm_stickiness).fit(Z[:n_tr])
    post = hmm.filter(Z)                       # CAUSAL - forward recursion only
    state = post.argmax(1)

    vol_col = next((c for c in picks if c.startswith("rvol")), picks[0])  # noqa
    ph = page_hinkley(np.nan_to_num(np.log(df[vol_col].clip(lower=1e-12)).to_numpy()))

    out = pd.DataFrame({"datetime": df["datetime"], "regime": state.astype(np.int8),
                        "changepoint": ph})
    for j in range(cfg.n_regimes):
        out[f"p_regime_{j}"] = post[:, j]

    runs = np.diff(np.flatnonzero(np.r_[True, state[1:] != state[:-1], True]))
    info = {
        "observation_columns": picks,
        "train_rows": int(n_tr),
        "loglik": hmm.loglik_,
        "iterations": hmm.n_iter_,
        "expected_dwell_bars": [round(float(x), 2) for x in hmm.expected_dwell()],
        "empirical_mean_dwell_bars": round(float(runs.mean()), 2),
        "empirical_median_dwell_bars": float(np.median(runs)),
        "state_shares_pct": [round(float((state == j).mean() * 100), 2)
                             for j in range(cfg.n_regimes)],
        "transition_matrix": np.round(hmm.A_, 4).tolist(),
        "changepoints": int(ph.sum()),
    }
    return out, info


def process_book(book: str, cfg: Config) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    spec = BOOK_SPECS[book]
    LOG.info(f"\n--- {book.upper()} (base {spec.base_tf}) ---")
    df = load_store(cfg, book)
    feats = load_usable_features(cfg, book, df)
    LOG.info(f"  {len(df):,} bars, {len(feats)} usable features, "
             f"{df['datetime'].iloc[0]} -> {df['datetime'].iloc[-1]}")

    n = len(df)
    dt = df["datetime"]
    weeks = max(1.0, (dt.iloc[-1] - dt.iloc[0]).days / 7.0)
    horizon_bars = max(2, int(round(spec.horizon_hours * 60 / spec.bar_minutes)))
    sigma = build_sigma(df, spec)

    # ---- 1. event sampling -------------------------------------------------
    price_col = "ffd_close" if "ffd_close" in df.columns else "close"
    x = df[price_col].to_numpy(dtype=float)
    if price_col == "close":
        x = np.log(x)
    c_star, events = calibrate_cusum(x, sigma, weeks, spec.target_events_per_week)
    events = events[(events > horizon_bars // 4) & (events < n - spec.min_hold_bars - 1)]
    LOG.info(f"  CUSUM: c*={c_star:.3f} -> {len(events):,} events "
             f"({len(events)/weeks:.1f}/week, target {spec.target_events_per_week})")

    # ---- 2. triple-barrier labeling ---------------------------------------
    t0 = time.perf_counter()
    lab = triple_barrier(df["close"].to_numpy(float), df["high"].to_numpy(float),
                         df["low"].to_numpy(float), events, sigma,
                         spec.pt_sigma, spec.sl_sigma, horizon_bars, spec.min_hold_bars)
    tie_stats = {"ambiguous": int((lab["first_touch"] == 2).sum()), "resolved": 0}
    if cfg.resolve_ties:
        fine = load_fine_frame(cfg, spec.tie_resolution_tf)
        if fine is not None:
            lab, tie_stats = resolve_ties(lab, dt, fine)
            LOG.info(f"  intrabar ties: {tie_stats['ambiguous']} ambiguous, "
                     f"{tie_stats['resolved']} resolved with {spec.tie_resolution_tf}, "
                     f"{tie_stats['unresolved']} left pessimistic")
        else:
            LOG.warning(f"  no {spec.tie_resolution_tf} file for tie resolution - "
                        f"{tie_stats['ambiguous']} ambiguous events stay pessimistic")
    amb_pct = 100.0 * (lab["first_touch"] == 2).mean()
    LOG.info(f"  triple barrier: {len(lab):,} labels in {time.perf_counter()-t0:.1f}s, "
             f"{amb_pct:.2f}% still ambiguous")

    # ---- 3. primary side + meta-labels ------------------------------------
    ps = primary_side(df, events)
    ft = lab["first_touch"].to_numpy()
    side = ps["side"].to_numpy()
    lab["side"] = side
    lab["archetype"] = ps["archetype"].to_numpy()
    lab["label_dir"] = np.where(np.isin(ft, (1, -1)), ft, 0).astype(np.int8)
    lab["meta_label"] = (ft == side).astype(np.int8)          # ambiguous -> 0
    lab["ret_side"] = lab["ret_barrier"] * side
    lab["timeout"] = (ft == 0).astype(np.int8)
    lab["ambiguous"] = (ft == 2).astype(np.int8)
    lab["holding_bars"] = lab["t1_idx"] - lab["t0_idx"]
    lab["t0"] = dt.iloc[lab["t0_idx"]].to_numpy()
    lab["t1"] = dt.iloc[lab["t1_idx"]].to_numpy()

    # ---- 4. sample weights -------------------------------------------------
    conc, uniq = concurrency_and_uniqueness(n, lab["t0_idx"].to_numpy(),
                                            lab["t1_idx"].to_numpy())
    w = sample_weights(uniq, lab["ret_barrier"].to_numpy(),
                       lab["t0_idx"].to_numpy(), cfg.time_decay_floor)
    lab["uniqueness"] = uniq
    lab = pd.concat([lab.reset_index(drop=True), w.reset_index(drop=True)], axis=1)
    LOG.info(f"  weights: mean uniqueness {uniq.mean():.3f}, "
             f"mean concurrency {conc.mean():.2f}, max {conc.max():.0f}")

    # ---- 5. regimes --------------------------------------------------------
    reg, reg_info = fit_regimes(df, cfg, book)
    LOG.info(f"  HMM: {cfg.n_regimes} states, loglik {reg_info['loglik']:.0f} in "
             f"{reg_info['iterations']} iters, mean dwell "
             f"{reg_info['empirical_mean_dwell_bars']} bars, "
             f"{reg_info['changepoints']} Page-Hinkley change points")
    for c in [c for c in reg.columns if c != "datetime"]:
        lab[c] = reg[c].to_numpy()[lab["t0_idx"].to_numpy()]

    # ---- 6. vault + splits -------------------------------------------------
    span_days = (dt.iloc[-1] - dt.iloc[0]).days
    if cfg.adaptive_vault:
        vd = int(np.clip(cfg.vault_frac * span_days, cfg.vault_min_days, cfg.vault_max_days))
    else:
        vd = cfg.vault_days
    # vault_days == 0 seals nothing. That is the correct setting when the whole
    # window is consumed by an explicit train/test/validation schedule downstream
    # (Phase 5's 15+6+3 months = 24 months = the entire 2-year window). Carving a
    # vault out of it as well would silently shorten the schedule the design asks
    # for. The cost is that there is then NO sealed holdout, and the final
    # validation segment - used once - is the only out-of-sample read.
    if vd <= 0:
        lab["vault"] = np.zeros(len(lab), dtype=np.int8)
        vault_start = dt.iloc[-1]          # empty vault: nothing at or after the end
        LOG.info("  vault: DISABLED (vault_days=0) - the whole window is development; "
                 "Phase 5's validation segment is the final out-of-sample read")
    else:
        vault_start = dt.iloc[-1] - pd.Timedelta(days=vd)
        lab["vault"] = (lab["t0"] >= vault_start).astype(np.int8)
    dev = lab.index[lab["vault"] == 0].to_numpy()
    t0i, t1i = lab["t0_idx"].to_numpy(), lab["t1_idx"].to_numpy()
    folds = purged_kfold(t0i[dev], t1i[dev], cfg.n_splits, cfg.embargo_pct)
    purge_check = assert_no_overlap(folds, t0i[dev], t1i[dev])
    lab["fold"] = -1
    for k, (_, te) in enumerate(folds):
        lab.loc[dev[te], "fold"] = k
    paths = cpcv_paths(len(dev), cfg.n_splits, cfg.cpcv_k)
    vault_hash = hashlib.sha256(
        pd.util.hash_pandas_object(lab.loc[lab["vault"] == 1, ["t0", "t1", "ret_barrier"]],
                                   index=False).values.tobytes()).hexdigest()[:16]
    LOG.info(f"  splits: {len(folds)} purged folds, embargo {cfg.embargo_pct:.1%}, "
             f"CPCV {paths['n_paths']} paths | purge {purge_check['status']} | "
             f"vault {int(lab['vault'].sum()):,} events / {vd}d sealed "
             f"({lab['vault'].mean():.0%} of events, sha {vault_hash})")

    # ---- summary -----------------------------------------------------------
    dev_lab = lab[lab["vault"] == 0]
    up = float((dev_lab["label_dir"] == 1).mean())
    dn = float((dev_lab["label_dir"] == -1).mean())
    to = float((dev_lab["label_dir"] == 0).mean())
    # A raw hit rate is meaningless without its null. With a timeout share of `to`,
    # a COIN FLIP on side scores (1-to)/2 - about 0.47 here, not 0.50. Reporting
    # 0.47 as a "hit rate" without that reference invites reading noise as edge.
    rand_base = (1.0 - to) / 2.0
    arche = (dev_lab.groupby("archetype")
             .agg(n=("meta_label", "size"), hit_rate=("meta_label", "mean"),
                  mean_ret=("ret_side", "mean"), long_share=("side", lambda s: (s > 0).mean()))
             .sort_values("n", ascending=False))
    arche["lift"] = arche["hit_rate"] - rand_base
    arche["t_stat"] = arche["lift"] / np.sqrt(0.25 / arche["n"])
    # What the SAME rule would score with its side flipped. Phase 3 must beat the
    # better of the two - a rule that is reliably wrong is a rule that is reliably
    # informative, and pretending otherwise sets Phase 3 too low a bar.
    inv = dev_lab.assign(inv_hit=(dev_lab["first_touch"] == -dev_lab["side"]).astype(int))
    arche["inverse_hit"] = inv.groupby("archetype")["inv_hit"].mean()
    arche["best_of_both"] = np.maximum(arche["hit_rate"], arche["inverse_hit"])
    for c, r in (("hit_rate", 4), ("mean_ret", 6), ("long_share", 3), ("lift", 4),
                 ("t_stat", 2), ("inverse_hit", 4), ("best_of_both", 4)):
        arche[c] = arche[c].round(r)
    LOG.info(f"  labels: up {up:.1%} / down {dn:.1%} / timeout {to:.1%} | "
             f"meta-label positive rate {dev_lab['meta_label'].mean():.1%} | "
             f"long side {float((dev_lab['side']>0).mean()):.1%}")
    LOG.info("  archetype base rates:\n" + arche.to_string())

    info = {
        "book": book, "base_tf": spec.base_tf, "bars": int(n),
        "weeks": round(weeks, 1), "usable_features": len(feats),
        "horizon_bars": horizon_bars, "horizon_hours": spec.horizon_hours,
        "cusum_c": round(float(c_star), 4),
        "events": int(len(lab)), "events_per_week": round(len(lab) / weeks, 2),
        "ambiguous_pct": round(float(amb_pct), 3), "tie_stats": tie_stats,
        "label_up_pct": round(up * 100, 2), "label_down_pct": round(dn * 100, 2),
        "label_timeout_pct": round(to * 100, 2),
        "meta_positive_rate": round(float(dev_lab["meta_label"].mean()), 4),
        "long_side_share": round(float((dev_lab["side"] > 0).mean()), 4),
        "mean_uniqueness": round(float(uniq.mean()), 4),
        "mean_concurrency": round(float(conc.mean()), 3),
        "effective_n": int(len(lab) * float(uniq.mean())),
        "timeout_pct": round(float(dev_lab["timeout"].mean() * 100), 2),
        "archetype_long_share_spread": round(
            float(arche["long_share"].max() - arche["long_share"].min()), 3),
        "median_holding_bars": float(lab["holding_bars"].median()),
        "median_holding_hours": round(float(lab["holding_bars"].median())
                                      * spec.bar_minutes / 60, 2),
        "archetypes": arche.reset_index().to_dict("records"),
        "random_side_baseline": round(float(rand_base), 4),
        "regime": reg_info,
        "n_folds": len(folds), "purge_check": purge_check, "cpcv": paths,
        "vault_events": int(lab["vault"].sum()), "vault_start": str(vault_start),
        "vault_days": int(vd), "span_days": int(span_days),
        "vault_share_of_events": round(float(lab["vault"].mean()), 4),
        "dev_events": int((lab["vault"] == 0).sum()),
        "vault_sha256_16": vault_hash,
        "feature_list_size": len(feats),
    }
    return lab, reg, info


# ===========================================================================
# PLOTS
# ===========================================================================

def make_plots(results: dict, cfg: Config) -> None:
    if not HAVE_MPL:
        LOG.warning("matplotlib unavailable - skipping plots")
        return
    pdir = cfg.output_dir / "plots"; pdir.mkdir(exist_ok=True)
    plt.rcParams.update({
        "figure.dpi": 120, "savefig.dpi": 120, "axes.grid": True,
        "grid.color": PALETTE["grid"], "grid.linewidth": 0.6, "font.size": 9,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.edgecolor": PALETTE["grid"],
    })
    for book, (lab, reg, info) in results.items():
        # 1. weekly event rate
        fig, ax = plt.subplots(figsize=(9, 3.2))
        wk = lab.set_index("t0").resample("W").size()
        ax.plot(wk.index, wk.values, lw=0.9, color=PALETTE["a"])
        ax.axhline(BOOK_SPECS[book].target_events_per_week, color=PALETTE["warn"],
                   lw=1.0, ls="--", label="target")
        ax.legend(frameon=False)
        ax.set_title(f"{book}: candidate events per week", loc="left", fontweight="bold")
        fig.tight_layout(); fig.savefig(pdir / f"01_event_rate_{book}.png"); plt.close(fig)

        # 2. label + meta-label composition
        fig, axes = plt.subplots(1, 3, figsize=(10, 3.1))
        d = lab[lab["vault"] == 0]
        axes[0].bar(["down", "timeout", "up"],
                    [(d.label_dir == -1).mean(), (d.label_dir == 0).mean(),
                     (d.label_dir == 1).mean()],
                    color=[PALETTE["warn"], PALETTE["muted"], PALETTE["c"]])
        axes[0].set_title("direction labels", loc="left", fontweight="bold")
        axes[1].bar(["skip", "take"], [1 - d.meta_label.mean(), d.meta_label.mean()],
                    color=[PALETTE["muted"], PALETTE["a"]])
        axes[1].set_title("meta-labels", loc="left", fontweight="bold")
        axes[2].hist(d.ret_side.clip(-0.15, 0.15), bins=61, color=PALETTE["d"])
        axes[2].axvline(0, color=PALETTE["ink"], lw=0.8)
        axes[2].set_title("side-adjusted barrier return", loc="left", fontweight="bold")
        fig.tight_layout(); fig.savefig(pdir / f"02_labels_{book}.png"); plt.close(fig)

        # 3. regime posteriors over time
        fig, ax = plt.subplots(figsize=(9, 3.4))
        pcols = [c for c in reg.columns if c.startswith("p_regime_")]
        ax.stackplot(reg["datetime"], *[reg[c] for c in pcols],
                     colors=PALETTE["regime"][:len(pcols)],
                     labels=[f"R{i}" for i in range(len(pcols))])
        ax.set_ylim(0, 1); ax.legend(frameon=False, ncol=len(pcols), fontsize=7)
        ax.set_title(f"{book}: causal filtered regime posteriors", loc="left",
                     fontweight="bold")
        fig.tight_layout(); fig.savefig(pdir / f"03_regimes_{book}.png"); plt.close(fig)

        # 4. uniqueness + concurrency
        fig, axes = plt.subplots(1, 2, figsize=(9, 3.1))
        axes[0].hist(lab.uniqueness, bins=50, color=PALETTE["b"])
        axes[0].set_title("label uniqueness", loc="left", fontweight="bold")
        axes[1].hist(lab.holding_bars, bins=50, color=PALETTE["c"])
        axes[1].set_title("holding period (bars)", loc="left", fontweight="bold")
        fig.tight_layout(); fig.savefig(pdir / f"04_weights_{book}.png"); plt.close(fig)

        # 5. archetype hit rates
        a = pd.DataFrame(info["archetypes"])
        if len(a):
            fig, ax = plt.subplots(figsize=(8, 3.2))
            ax.barh(a["archetype"], a["hit_rate"], color=PALETTE["a"], height=0.6)
            ax.axvline(0.5, color=PALETTE["warn"], lw=1.0, ls="--")
            ax.set_xlabel("meta-label hit rate (primary rule)")
            for i, (r, nn) in enumerate(zip(a["hit_rate"], a["n"])):
                ax.text(r, i, f"  n={nn:,}", va="center", fontsize=7,
                        color=PALETTE["muted"])
            ax.set_title(f"{book}: baseline hit rate by archetype", loc="left",
                         fontweight="bold")
            fig.tight_layout(); fig.savefig(pdir / f"05_archetypes_{book}.png")
            plt.close(fig)
    LOG.info(f"  plots written to {pdir}")


# ===========================================================================
# SELF-TEST
# ===========================================================================

def run_selftest(cfg: Config) -> int:
    print("=" * 78); print("PHASE 2 SELF-TEST"); print("=" * 78)
    rng = np.random.default_rng(3)
    fails = []

    def chk(name, ok, detail=""):
        print(f"  [{'PASS' if ok else 'FAIL'}] {name:<48} {detail}")
        if not ok:
            fails.append(name)

    # CUSUM fires more often when the threshold is lower, and is monotone
    x = np.cumsum(rng.standard_normal(20000)) * 0.01
    sig = np.full(20000, 0.01)
    counts = [len(cusum_events(x, c * sig)) for c in (0.5, 1.0, 2.0, 4.0)]
    chk("CUSUM event count decreases with threshold",
        all(counts[i] > counts[i + 1] for i in range(3)), str(counts))

    # triple barrier: a monotone ramp must hit the upper barrier, never the lower
    n = 500
    close = np.exp(np.linspace(0, 0.5, n)) * 100
    lab = triple_barrier(close, close * 1.0005, close * 0.9995,
                         np.array([10, 50, 100]), np.full(n, 0.01), 1.0, 1.0, 60, 2)
    chk("triple barrier: rising series hits the UP barrier",
        bool((lab["first_touch"] == 1).all()), str(lab["first_touch"].tolist()))
    close_d = np.exp(np.linspace(0, -0.5, n)) * 100
    lab = triple_barrier(close_d, close_d * 1.0005, close_d * 0.9995,
                         np.array([10, 50, 100]), np.full(n, 0.01), 1.0, 1.0, 60, 2)
    chk("triple barrier: falling series hits the DOWN barrier",
        bool((lab["first_touch"] == -1).all()), str(lab["first_touch"].tolist()))
    flat = np.full(n, 100.0)
    lab = triple_barrier(flat, flat, flat, np.array([10]), np.full(n, 0.05), 1, 1, 30, 2)
    chk("triple barrier: flat series times out",
        int(lab["first_touch"].iloc[0]) == 0 and int(lab["t1_idx"].iloc[0]) == 40)

    # uniqueness: non-overlapping labels are perfectly unique
    t0 = np.array([0, 10, 20, 30]); t1 = np.array([9, 19, 29, 39])
    _, u = concurrency_and_uniqueness(40, t0, t1)
    chk("uniqueness = 1.0 for non-overlapping labels", np.allclose(u, 1.0), f"{u}")
    t0 = np.zeros(4, dtype=int); t1 = np.full(4, 9)
    _, u = concurrency_and_uniqueness(10, t0, t1)
    chk("uniqueness = 0.25 for 4 identical labels", np.allclose(u, 0.25), f"{u}")

    # HMM recovers two regimes that differ only in variance
    n1 = 3000
    s = np.r_[rng.normal(0, 1, n1), rng.normal(0, 4, n1), rng.normal(0, 1, n1)]
    X = np.column_stack([s, np.log(np.abs(s) + 1e-3)])
    hmm = GaussianHMM(2, seed=1, max_iter=80, n_init=6).fit(X)
    st = hmm.filter(X).argmax(1)
    vr = hmm.var_[1, 0] / max(hmm.var_[0, 0], 1e-9)
    chk("HMM recovers the variance ratio (true 16x)", 8.0 < vr < 32.0, f"{vr:.1f}x")
    recall = (st[n1:2 * n1] == 1).mean()
    quiet = (st[:n1] == 0).mean()
    # A Bayes-optimal per-observation classifier that KNOWS the true parameters
    # only reaches ~0.67 here, because a small draw from the wide distribution is
    # genuinely indistinguishable. The HMM should beat it by using persistence.
    lo = -0.5 * np.log(2 * np.pi * 1) - s ** 2 / 2
    hi = -0.5 * np.log(2 * np.pi * 16) - s ** 2 / 32
    bayes_recall = (hi > lo)[n1:2 * n1].mean()
    chk("HMM beats the iid Bayes-optimal classifier", recall > bayes_recall,
        f"HMM {recall:.3f} vs Bayes-iid {bayes_recall:.3f}")
    chk("HMM identifies the quiet regime", quiet > 0.90, f"{quiet:.3f}")

    # HMM filtering is causal: the past must not move when the future changes
    X2 = X.copy(); X2[7000:] += 50.0
    p1_, p2_ = hmm.filter(X), hmm.filter(X2)
    chk("HMM filtered posteriors are causal",
        np.allclose(p1_[:7000], p2_[:7000]),
        f"max delta {np.abs(p1_[:7000]-p2_[:7000]).max():.2e}")

    # purged K-fold really purges
    m = 2000
    t0 = np.arange(m); t1 = t0 + rng.integers(1, 40, m)
    folds = purged_kfold(t0, t1, 6, 0.01)
    chk("purged K-fold removes all overlapping training labels",
        assert_no_overlap(folds, t0, t1)["status"] == "PASS")

    # CPCV path count
    p = cpcv_paths(1000, 6, 2)
    chk("CPCV generates C(6,2)=15 paths", p["n_paths"] == 15, str(p["n_paths"]))

    print("=" * 78)
    print(f"  SELF-TEST: {'ALL PASS' if not fails else 'FAILURES: ' + ', '.join(fails)}")
    print("=" * 78)
    return 0 if not fails else 1


# ===========================================================================
# REPORT
# ===========================================================================

def write_report(report: dict, cfg: Config) -> None:
    L = []; A = L.append
    A("# Phase 2 - Labeling, Regimes & Sample Weighting\n")
    A(f"**Run:** {report['run_timestamp']}  ")
    A(f"**Runtime:** {report['runtime_seconds']:.1f}s  ")
    A(f"**Regimes:** {report['config']['n_regimes']}  ")
    A(f"**Vault:** last {report['config']['vault_days']} days sealed\n")
    A(f"\n## Gate verdict: **{report['gate']['verdict']}**\n")
    A("| Gate | Value | Required | Result |")
    A("|---|---|---|---|")
    for g in report["gate"]["checks"]:
        A(f"| {g['name']} | {g['value']} | {g['required']} | {'PASS' if g['pass'] else 'FAIL'} |")

    A("\n## 1. Event sampling and labeling\n")
    A("| Book | Bars | Events | /week | CUSUM c* | Horizon | Median hold | Ambiguous |")
    A("|---|---|---|---|---|---|---|---|")
    for b, i in report["books"].items():
        A(f"| {b} | {i['bars']:,} | {i['events']:,} | {i['events_per_week']} | "
          f"{i['cusum_c']} | {i['horizon_hours']}h | {i['median_holding_hours']}h | "
          f"{i['ambiguous_pct']}% |")

    A("\n### Label composition (development set, vault excluded)\n")
    A("| Book | Up | Down | Timeout | Meta-label positive | Long side |")
    A("|---|---|---|---|---|---|")
    for b, i in report["books"].items():
        A(f"| {b} | {i['label_up_pct']}% | {i['label_down_pct']}% | {i['label_timeout_pct']}% | "
          f"{i['meta_positive_rate']:.1%} | {i['long_side_share']:.1%} |")

    A("\n### Baseline hit rate by archetype\n")
    A("*This is the primary rule with no machine learning at all. Phase 3 has to "
      "beat it, and this table is the number it has to beat.*\n")
    A("| Book | Archetype | n | Hit rate | vs random | t | Inverse | Best | Mean ret | Long |")
    A("|---|---|---|---|---|---|---|---|---|---|")
    for b, i in report["books"].items():
        for a in i["archetypes"]:
            A(f"| {b} | {a['archetype']} | {a['n']:,} | {a['hit_rate']:.3f} | "
              f"{a['lift']:+.4f} | {a['t_stat']:+.2f} | {a['inverse_hit']:.3f} | "
              f"**{a['best_of_both']:.3f}** | {a['mean_ret']:+.5f} | {a['long_share']:.2f} |")
    A("")
    for b, i in report["books"].items():
        A(f"- **{b}** random-side baseline = `(1 - timeout)/2` = "
          f"**{i['random_side_baseline']:.4f}**. Lift is measured against that, not 0.50.")
    A("\n*The `Inverse` column is what the same rule scores with its side flipped. A "
      "rule that is reliably WRONG is reliably informative, so Phase 3 is required to "
      "beat the `Best` column, not the `Hit rate` column.*\n")

    A("\n## 2. Sample weighting\n")
    A("| Book | Mean uniqueness | Mean concurrency | Effective sample size |")
    A("|---|---|---|---|")
    for b, i in report["books"].items():
        A(f"| {b} | {i['mean_uniqueness']:.3f} | {i['mean_concurrency']:.2f} | "
          f"{int(i['events'] * i['mean_uniqueness']):,} |")
    A("\n*Effective sample size is what the model really has. The raw event count "
      "is an illusion created by overlapping labels, and it is bounded by "
      "`bars / mean_holding_bars` no matter how densely you sample events.*\n")
    A("\n> **On side balance.** The 35-65% long/short requirement in the mandate is a "
      "PORTFOLIO constraint enforced in Phase 4, not a property of this naive "
      "baseline rule. Over a multi-year sample a trend rule leans with the market, "
      "and forcing symmetry here would mean rigging the baseline that Phase 3 has "
      "to beat. Phase 2 only checks the rule is not degenerately stuck on one side. "
      "The per-archetype long shares above are what Phase 4 uses to balance the "
      "book: fade and reversal setups are the natural counterweight to trend "
      "setups.\n")

    A("\n## 3. Regimes (Gaussian HMM, causal filtered posteriors)\n")
    for b, i in report["books"].items():
        r = i["regime"]
        A(f"\n**{b}** - observations: `{', '.join(r['observation_columns'])}`  ")
        A(f"log-likelihood {r['loglik']:.0f} in {r['iterations']} EM iterations; "
          f"fitted on the first {r['train_rows']:,} bars only  ")
        A(f"mean dwell {r['empirical_mean_dwell_bars']} bars "
          f"(theoretical {r['expected_dwell_bars']}); "
          f"{r['changepoints']} Page-Hinkley change points  ")
        A(f"state occupancy: {r['state_shares_pct']}%")

    A("\n## 4. Splitting and the vault\n")
    A("| Book | Span | Vault | Dev events | Vault events | Vault share | Folds | CPCV | Overlap | SHA |")
    A("|---|---|---|---|---|---|---|---|---|---|")
    for b, i in report["books"].items():
        A(f"| {b} | {i.get('span_days','?')}d | {i.get('vault_days','?')}d | "
          f"{i.get('dev_events', i['events']-i['vault_events']):,} | {i['vault_events']:,} | "
          f"{i.get('vault_share_of_events',0):.0%} | {i['n_folds']} | {i['cpcv']['n_paths']} | "
          f"{i['purge_check']['max_train_test_label_overlap']} "
          f"({i['purge_check']['status']}) | `{i['vault_sha256_16']}` |")
    A(f"\nThe vault covers everything from {list(report['books'].values())[0]['vault_start'][:10]} "
      "onward and is excluded from every fold. It is opened once, in Phase 5.\n")

    A("\n## 5. Next step\n")
    if report["gate"]["verdict"] == "PASS":
        A("Labels, weights, regimes and splits are sound. Proceed to **Phase 3 - "
          "Model Zoo** (`phase3_model_zoo.py`).\n")
        A("The number that matters going in: the archetype hit-rate table above. If "
          "Phase 3's out-of-fold meta-label AUC does not beat those baselines on "
          "PURGED folds, the machine learning is adding nothing and we say so.")
    else:
        A("Fix the failing gates before training anything on these labels.")
    (cfg.output_dir / "phase2_report.md").write_text("\n".join(L), encoding="utf-8")


def save(df: pd.DataFrame, base: Path, dtype: str) -> str:
    out = df.copy()
    fl = out.select_dtypes(include=["float64"]).columns
    out[fl] = out[fl].astype(dtype)
    try:
        p = base.with_suffix(".parquet"); out.to_parquet(p, index=False); return str(p)
    except Exception as e:
        LOG.warning(f"  parquet unavailable ({e}); writing csv.gz")
        p = Path(str(base) + ".csv.gz"); out.to_csv(p, index=False, compression="gzip")
        return str(p)


# ===========================================================================
# MAIN
# ===========================================================================

def main() -> int:
    ap = argparse.ArgumentParser(description="Phase 2 - labeling, regimes & weights")
    ap.add_argument("--symbol", default="BTCUSD")
    ap.add_argument("--input-dir", default="input_files")
    ap.add_argument("--phase1-dir", default="results_phase1")
    ap.add_argument("--output-dir", default="results_phase2")
    ap.add_argument("--regimes", type=int, default=5)
    ap.add_argument("--vault-days", type=int, default=0,
                    help="Days to seal as a holdout. 0 (default) seals nothing, "
                         "because Phase 5's 15+6+3 month schedule already consumes "
                         "the whole 2-year window.")
    ap.add_argument("--adaptive-vault", action="store_true",
                    help="Size the vault as a fraction of span instead of fixed days")
    ap.add_argument("--fixed-vault", action="store_true",
                    help="Use --vault-days literally instead of 15%% of each book's span")
    ap.add_argument("--no-tie-resolution", action="store_true")
    ap.add_argument("--selftest", action="store_true")
    args = ap.parse_args()

    cfg = Config(symbol=args.symbol, input_dir=Path(args.input_dir),
                 phase1_dir=Path(args.phase1_dir), output_dir=Path(args.output_dir),
                 n_regimes=args.regimes, vault_days=args.vault_days,
                 resolve_ties=not args.no_tie_resolution,
                 adaptive_vault=(args.adaptive_vault and args.vault_days > 0))
    if args.selftest:
        return run_selftest(cfg)

    setup_logging(cfg.output_dir)
    t_start = time.perf_counter()
    LOG.info("=" * 78)
    LOG.info("PHASE 2 - LABELING, REGIMES & SAMPLE WEIGHTING")
    LOG.info("=" * 78)
    LOG.info(f"phase1={cfg.phase1_dir}  output={cfg.output_dir}  "
             f"regimes={cfg.n_regimes}  vault={cfg.vault_days}d")

    results, books = {}, {}
    for book in BOOK_SPECS:
        try:
            lab, reg, info = process_book(book, cfg)
        except FileNotFoundError as e:
            LOG.error(f"  {book}: {e}")
            continue
        results[book] = (lab, reg, info)
        books[book] = info
        LOG.info(f"  wrote {save(lab, cfg.output_dir / f'events_{book}', cfg.float_dtype)}")
        LOG.info(f"  wrote {save(reg, cfg.output_dir / f'regimes_{book}', cfg.float_dtype)}")
        lab[["t0", "t1", "t0_idx", "t1_idx", "fold", "vault", "uniqueness", "weight"]] \
            .to_csv(cfg.output_dir / f"cv_folds_{book}.csv", index=False)
        (cfg.output_dir / f"cpcv_paths_{book}.json").write_text(
            json.dumps(info["cpcv"], indent=2), encoding="utf-8")

    if not results:
        LOG.error("No feature stores found. Run Phase 1 first.")
        return 1

    make_plots(results, cfg)

    # ---- gates -------------------------------------------------------------
    checks = []

    def gate(name, value, required, ok):
        checks.append({"name": name, "value": value, "required": required, "pass": bool(ok)})

    lo, hi = cfg.gate_label_balance
    for b, i in books.items():
        er = i["events_per_week"]
        need = cfg.gate_min_events_week[b]
        gate(f"{b}: events/week", er, f">= {need}", er >= need)
        bal = i["long_side_share"]
        gate(f"{b}: long-side share", round(bal, 3), f"{lo}-{hi}", lo <= bal <= hi)
        mlo, mhi = cfg.gate_meta_balance
        mp = i["meta_positive_rate"]
        gate(f"{b}: meta-label balance", round(mp, 3), f"{mlo}-{mhi}", mlo <= mp <= mhi)
        gate(f"{b}: mean uniqueness", i["mean_uniqueness"],
             f">= {cfg.gate_min_uniqueness}", i["mean_uniqueness"] >= cfg.gate_min_uniqueness)
        eff = i["effective_n"]
        need_n = cfg.gate_min_effective_n[b]
        gate(f"{b}: effective sample size", eff, f">= {need_n:,}", eff >= need_n)
        gate(f"{b}: median hold", f"{i['median_holding_hours']}h",
             f">= {cfg.gate_min_hold_bars} bars",
             i["median_holding_bars"] >= cfg.gate_min_hold_bars)
        gate(f"{b}: ambiguous labels", f"{i['ambiguous_pct']}%",
             f"< {cfg.gate_max_ambiguous_pct}%", i["ambiguous_pct"] < cfg.gate_max_ambiguous_pct)
        gate(f"{b}: regime mean dwell", i["regime"]["empirical_mean_dwell_bars"],
             f">= {cfg.gate_min_dwell_bars} bars",
             i["regime"]["empirical_mean_dwell_bars"] >= cfg.gate_min_dwell_bars)
        gate(f"{b}: train/test label overlap",
             i["purge_check"]["max_train_test_label_overlap"], "0",
             i["purge_check"]["max_train_test_label_overlap"] == 0)
        # Only gated when a vault was actually requested. With --vault-days 0 the
        # whole window is development by design and an empty vault is the intended
        # state, not a failure - but it IS a real loss of an unbiased final read,
        # so it is reported explicitly rather than passing silently.
        if cfg.vault_days > 0 or cfg.adaptive_vault:
            gate(f"{b}: vault sealed", i["vault_events"], "> 0", i["vault_events"] > 0)
        else:
            gate(f"{b}: vault (disabled by design)", i["vault_events"],
                 "n/a - Phase 5 schedule owns the window", True)

    verdict = "PASS" if all(c["pass"] for c in checks) else "FAIL"
    report = {
        "phase": 2,
        "run_timestamp": datetime.now().isoformat(timespec="seconds"),
        "runtime_seconds": time.perf_counter() - t_start,
        "config": {k: (str(v) if isinstance(v, Path) else v)
                   for k, v in asdict(cfg).items()},
        "books": books,
        "gate": {"verdict": verdict, "checks": checks},
    }
    (cfg.output_dir / "phase2_report.json").write_text(
        json.dumps(report, indent=2, default=str), encoding="utf-8")
    write_report(report, cfg)

    print("\n" + "=" * 78)
    print("PHASE 2 ACCEPTANCE GATES")
    print("=" * 78)
    for c in checks:
        print(f"  [{'PASS' if c['pass'] else 'FAIL'}]  {c['name']:<34} "
              f"{str(c['value']):>12}   (need {c['required']})")
    print("=" * 78)
    print(f"  GATE VERDICT: {verdict}")
    print("=" * 78)
    for b, i in books.items():
        print(f"  {b:<9} {i['events']:>7,} events ({i['events_per_week']:>5}/wk) | "
              f"eff. n {int(i['events']*i['mean_uniqueness']):>6,} | "
              f"meta+ {i['meta_positive_rate']:.1%} | vault {i['vault_events']:,}")
    print(f"\n  Outputs in: {cfg.output_dir.resolve()}")
    print(f"  Runtime: {report['runtime_seconds']:.1f}s")
    print("\n  Next: share results_phase2/phase2_report.md, then Phase 3.")
    return 0 if verdict == "PASS" else 2


if __name__ == "__main__":
    sys.exit(main())
