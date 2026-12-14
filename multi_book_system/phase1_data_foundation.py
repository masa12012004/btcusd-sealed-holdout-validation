#!/usr/bin/env python3
"""
PHASE 1 - Data Foundation & Feature Foundry
===========================================
BTCUSD multi-horizon quantitative trading system.

Reads the seven MT5 CSV exports in ./input_files/ and produces two rigorously
clean, strictly leak-free, richly featurised panels:

    results_phase1/feature_store_intraday.parquet   (M15 base + H1/H4/D1/W1 context)
    results_phase1/feature_store_swing.parquet      (H4  base + D1/W1 context)

plus a full data-quality dossier, feature catalog, stationarity report, leakage
audit and diagnostic plots.

THE ANTI-LEAKAGE CONTRACT
-------------------------
An MT5 bar stamped t OPENS at t and CLOSES at t + delta. Nothing about that bar
is knowable before t + delta. So:

  * every row carries  available_at = t + delta_tf
  * the base grid carries  decision_time = t + delta_base
  * higher timeframes are merged with a backward as-of join on
        available_at(HTF) <= decision_time(base)
  * every rolling filter is CAUSAL. Centred smoothers are banned. Polynomial
    derivatives use an endpoint-evaluated causal Savitzky-Golay.

An automated audit asserts the inequality on every merged column and the run
FAILS if it is ever violated.

USAGE
-----
    pip install numpy pandas pyarrow scipy matplotlib
    python phase1_data_foundation.py
    python phase1_data_foundation.py --symbol BTCUSD --broker-utc-offset 2
    python phase1_data_foundation.py --fast          # skip the heaviest features

Author: quant pipeline, Phase 1 of 5.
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
from datetime import datetime, timedelta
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

# ---- optional dependencies, all degrade gracefully -------------------------
try:
    from scipy.cluster.hierarchy import linkage, fcluster
    from scipy.spatial.distance import squareform
    HAVE_SCIPY = True
except Exception:
    HAVE_SCIPY = False

try:
    from statsmodels.tsa.stattools import adfuller as _sm_adfuller
    HAVE_SM = True
except Exception:
    HAVE_SM = False

try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    HAVE_MPL = True
except Exception:
    HAVE_MPL = False


# ===========================================================================
# CONFIGURATION
# ===========================================================================

TF_DELTA = {
    "M1":  timedelta(minutes=1),
    "M5":  timedelta(minutes=5),
    "M15": timedelta(minutes=15),
    "H1":  timedelta(hours=1),
    "H4":  timedelta(hours=4),
    "D1":  timedelta(days=1),
    "W1":  timedelta(days=7),
}

TF_ORDER = ["M1", "M5", "M15", "H1", "H4", "D1", "W1"]

# Rolling windows per timeframe, chosen to span comparable wall-clock horizons.
WINDOWS = {
    "M1":  [30, 120, 480],
    "M5":  [24, 96, 288],
    "M15": [8, 24, 96, 384],        # 2h, 6h, 24h, 4d
    "H1":  [6, 24, 72, 168],        # 6h, 1d, 3d, 1w
    "H4":  [6, 30, 90, 180],        # 1d, 5d, 15d, 30d
    "D1":  [5, 20, 60, 120],        # 1w, 1m, 3m, 6m
    "W1":  [4, 13, 26, 52],         # 1m, 1q, 6m, 1y
}

# NOTE on M5/M1: they are exported for only ~1 year and ~2.5 months respectively,
# against a 2-year M15 grid. Merging them by default would make a large fraction
# of the panel NaN and would quietly bias any model toward the recent period, so
# micro timeframes are OFF by default and enabled with --use-micro. Their real
# home is Phase 4 execution modelling, where only recent data matters anyway.
# Three books over a COMMON, recent history window (see --history-years).
#
# Why a common window matters. The first build ran swing on eight years of H4 and
# intraday on two years of M15. Phase 5 then showed swing decaying from +353% in
# sample to -17% out of sample: it had been trained on 2018-2022 and asked to trade
# 2022-2026, which is a different market. Restricting every book to the same recent
# span removes that mismatch. It costs sample size - and on H4 that cost is severe,
# see the note below - but a smaller sample of the regime you will actually trade is
# worth more than a large sample of one you will not.
#
# D1 is CONTEXT, never a base. Two years of D1 is ~730 bars, which after event
# sampling leaves a couple of hundred labels; a book cannot be built on that. It
# still earns its place as higher-timeframe context for the swing book.
BOOKS = {
    "intraday": {"base": "M15", "context": ["H1", "H4", "D1", "W1"], "micro": []},
    "medium":   {"base": "H1",  "context": ["H4", "D1", "W1"],       "micro": []},
    "swing":    {"base": "H4",  "context": ["D1", "W1"],             "micro": []},
}
MICRO_TFS = ["M5", "M1"]

# Weight of each timeframe in the cross-timeframe alignment score.
ALIGNMENT_WEIGHTS = {"M15": 0.10, "H1": 0.15, "H4": 0.25, "D1": 0.30, "W1": 0.20}

# Columns kept from a CONTEXT timeframe (regex-free prefix match). Keeps the
# merged panel to a workable width instead of 200 columns per timeframe.
CONTEXT_KEEP_PREFIXES = (
    "close", "atr_", "ret_1", "ret_5", "ret_z_", "trend_sign", "trend_strength",
    "yz_vol_", "rvol_", "volofvol_", "vol_ts_", "jump_ratio_", "lm_stat",
    "lm_jump_rate", "hurst_", "vr_", "halflife_", "skew_", "kurt_", "drift_t_",
    "perm_ent_", "efficiency_", "roll_spread_", "kyle_lambda_", "amihud_",
    "mfi_imb_", "vpin_", "absorption_", "spec_ent_", "kalman_slope",
    "kalman_innov_z", "kalman_level_dev", "sg_vel_", "curvature_", "dvol_dt",
    "pctrank_", "range_pos_", "ffd_close", "bb_z_", "bb_width_", "spread_z_",
    "vol_z_", "spread_rel_", "tail_asym_",
)

# Feature family tagging for the catalog.
FAMILY_RULES = [
    (("rv_", "bv_", "jump_", "lm_", "park_", "gk_", "rs_", "yz_", "volofvol",
      "vol_ts_", "leverage_corr", "hurst_", "vr_", "halflife_", "amihud_"), "stochastic_process"),
    (("sg_", "curvature_", "dvol_dt", "d2vol_dt2", "ffd_"), "calculus"),
    (("absorption_", "spec_ent_", "eig_", "kalman_"), "linear_algebra"),
    (("skew_", "kurt_", "drift_t_", "perm_ent_", "shannon_ent_", "ljungbox_",
      "pctrank_", "tail_asym_", "ret_z_", "zscore_", "quantile_"), "statistics"),
    (("roll_spread_", "kyle_", "vpin_", "mfi_", "spread_", "vol_z_", "efficiency_",
      "volume", "real_volume"), "microstructure"),
    (("hour_", "dow_", "session_", "week_", "month_", "is_"), "temporal"),
    (("align_", "dist_", "range_pos_", "concord_"), "mtf_alignment"),
    (("ema_", "atr_", "bb_", "trend_", "ret_", "close", "open", "high", "low"), "price_basic"),
]

PALETTE = {
    "ink": "#1a1a1a", "grid": "#e2e2e2", "a": "#3b6ea5", "b": "#c46a3f",
    "c": "#4f8f6b", "d": "#8a5fa8", "warn": "#b3423f", "muted": "#9a9a9a",
}


@dataclass
class Config:
    symbol: str = "BTCUSD"
    input_dir: Path = Path("input_files")
    output_dir: Path = Path("results_phase1")
    broker_utc_offset: float = 0.0       # hours to SUBTRACT to reach UTC
    hampel_k: float = 8.0                # MAD multiples for bad-tick flagging
    resample_tol: float = 0.001          # 0.1% cross-TF consistency tolerance
    ffd_threshold: float = 1e-4
    fast: bool = False
    use_micro: bool = False              # merge M5/M1 micro block into intraday
    float_dtype: str = "float32"
    # Common history window. Every timeframe is truncated to the SAME recent span so
    # the three books are trained and tested on one market regime rather than three
    # different ones. 0 disables truncation and uses whatever each export contains.
    # Warm-up bars are kept before the cut and dropped after features are computed,
    # so a 2-year window does not begin with 384 bars of NaN.
    history_years: float = 2.0
    warmup_bars: int = 400               # kept before the cut, dropped after features
    # acceptance gates
    gate_min_rows_intraday: int = 50_000
    gate_min_rows_medium: int = 12_000
    gate_min_rows_swing: int = 3_000
    gate_max_nan_pct: float = 2.0
    gate_min_features: int = 150
    gate_min_stationary_pct: float = 60.0
    gate_max_fwd_corr: float = 0.30


# ===========================================================================
# LOGGING
# ===========================================================================

LOG = logging.getLogger("phase1")


def setup_logging(outdir: Path) -> None:
    outdir.mkdir(parents=True, exist_ok=True)
    LOG.setLevel(logging.INFO)
    LOG.handlers.clear()
    fmt = logging.Formatter("%(asctime)s | %(levelname)-7s | %(message)s", "%H:%M:%S")
    sh = logging.StreamHandler(sys.stdout)
    sh.setFormatter(fmt)
    LOG.addHandler(sh)
    fh = logging.FileHandler(outdir / "phase1_run.log", mode="w", encoding="utf-8")
    fh.setFormatter(fmt)
    LOG.addHandler(fh)


class Timer:
    def __init__(self, label: str):
        self.label = label

    def __enter__(self):
        self.t0 = time.perf_counter()
        return self

    def __exit__(self, *a):
        LOG.info(f"    ({self.label} took {time.perf_counter()-self.t0:.1f}s)")


# ===========================================================================
# MATHEMATICAL PRIMITIVES  (all strictly causal)
# ===========================================================================

def causal_savgol_coeffs(window: int, polyorder: int, deriv: int) -> np.ndarray:
    """
    Savitzky-Golay coefficients evaluated at the RIGHT ENDPOINT of the window.

    Standard scipy savgol_filter evaluates the fitted polynomial at the CENTRE
    of the window, which uses future data. Here we fit p(t) over
    t = -(w-1)...0 and return d!*a_d, i.e. the d-th derivative at t=0, the most
    recent bar. Strictly causal.
    """
    t = np.arange(-(window - 1), 1, dtype=float)
    V = np.vander(t, polyorder + 1, increasing=True)      # [1, t, t^2, ...]
    pinv = np.linalg.pinv(V)                              # (p+1, w)
    return math.factorial(deriv) * pinv[deriv]


def causal_filter(y: np.ndarray, coeffs: np.ndarray) -> np.ndarray:
    """Apply FIR coefficients causally: out[i] = sum_j coeffs[j]*y[i-w+1+j]."""
    w = len(coeffs)
    n = len(y)
    yf = np.nan_to_num(y, nan=0.0)
    out = np.convolve(yf, coeffs[::-1])[:n]
    out[: w - 1] = np.nan
    bad = ~np.isfinite(y)
    if bad.any():                      # poison any window containing a NaN
        poisoned = pd.Series(bad.astype(float)).rolling(w).sum().to_numpy() > 0
        out[poisoned] = np.nan
    return out


def ffd_weights(d: float, thres: float = 1e-4, max_len: int = 4000) -> np.ndarray:
    """Fixed-width-window fractional differencing weights (Lopez de Prado)."""
    w = [1.0]
    k = 1
    while k < max_len:
        w_ = -w[-1] * (d - k + 1) / k
        if abs(w_) < thres:
            break
        w.append(w_)
        k += 1
    return np.array(w[::-1])           # oldest -> newest


def frac_diff_ffd(series: pd.Series, d: float, thres: float = 1e-4) -> pd.Series:
    # ffd_weights already returns oldest -> newest, which is exactly the order
    # causal_filter expects. Do NOT reverse again.
    w = ffd_weights(d, thres)
    out = causal_filter(series.to_numpy(dtype=float), w)
    return pd.Series(out, index=series.index)


def adf_test(x: np.ndarray, maxlag: int = 4) -> tuple[float, float, bool]:
    """
    Augmented Dickey-Fuller with constant. Returns (tstat, pvalue, stationary@5%).
    Uses statsmodels when available; otherwise a self-contained OLS implementation
    with MacKinnon-style critical-value interpolation.
    """
    x = np.asarray(x, dtype=float)
    x = x[np.isfinite(x)]
    if len(x) < 60 or np.std(x) == 0:
        return (np.nan, np.nan, False)
    if len(x) > 20000:                                   # subsample for speed
        x = x[-20000:]
    if HAVE_SM:
        try:
            r = _sm_adfuller(x, maxlag=maxlag, regression="c", autolag=None)
            return (float(r[0]), float(r[1]), bool(r[1] < 0.05))
        except Exception:
            pass
    dy = np.diff(x)
    n = len(dy) - maxlag
    if n < 40:
        return (np.nan, np.nan, False)
    Y = dy[maxlag:]
    cols = [np.ones(n), x[maxlag:-1]]
    for i in range(1, maxlag + 1):
        cols.append(dy[maxlag - i: -i] if i > 0 else dy[maxlag:])
    X = np.column_stack(cols[: 2 + maxlag])
    try:
        beta, *_ = np.linalg.lstsq(X, Y, rcond=None)
        resid = Y - X @ beta
        s2 = resid @ resid / (len(Y) - X.shape[1])
        XtX_inv = np.linalg.pinv(X.T @ X)
        se = math.sqrt(max(s2 * XtX_inv[1, 1], 1e-300))
        t = beta[1] / se
    except Exception:
        return (np.nan, np.nan, False)
    # critical values, constant-only regression, large sample
    crit = {0.01: -3.43, 0.05: -2.86, 0.10: -2.57}
    if t <= crit[0.01]:
        p = 0.005
    elif t <= crit[0.05]:
        p = np.interp(t, [crit[0.01], crit[0.05]], [0.01, 0.05])
    elif t <= crit[0.10]:
        p = np.interp(t, [crit[0.05], crit[0.10]], [0.05, 0.10])
    else:
        p = min(0.99, 0.10 + (t - crit[0.10]) * 0.25)
    return (float(t), float(p), bool(t < crit[0.05]))


def robust_zscore(x: pd.Series, window: int) -> pd.Series:
    """
    Rolling z-score that survives a constant window.

    Naive (x-mu)/sigma returns NaN whenever sigma == 0. Broker spread in
    particular sits on a single integer value for long stretches, which nuked
    up to 73% of the spread_z_* columns. A constant window means the deviation
    from the mean is exactly zero, so 0.0 is the correct value, not NaN.
    """
    mu = x.rolling(window).mean()
    sd = x.rolling(window).std()
    z = (x - mu) / sd.replace(0, np.nan)
    z = z.where(sd.notna() & (sd > 0), 0.0)
    return z.where(mu.notna(), np.nan)


def robust_rel(x: pd.Series, window: int) -> pd.Series:
    """Value relative to its rolling median - scale-free and immune to sigma=0."""
    med = x.rolling(window).median()
    return x / med.replace(0, np.nan)


def find_min_ffd_order(series: pd.Series, thres: float = 1e-4) -> tuple[float, float]:
    """Smallest d in [0,1] making the series ADF-stationary -> maximum memory kept."""
    s = series.dropna()
    if len(s) < 200:
        return (1.0, np.nan)
    for d in np.arange(0.0, 1.01, 0.05):
        ff = frac_diff_ffd(s, float(d), thres).dropna()
        if len(ff) < 100:
            continue
        t, p, ok = adf_test(ff.to_numpy())
        if ok:
            return (float(round(d, 2)), float(t))
    return (1.0, np.nan)


def rolling_hurst(logret: pd.Series, window: int, scales=None) -> pd.Series:
    """
    Hurst exponent by the aggregated-variance method:
        Var( sum of k consecutive returns ) ~ k^(2H)
    so a regression of log(std_k) on log(k) has slope H. Fully vectorised via
    rolling sums, so it costs ~5 rolling std passes instead of an apply().
        H > 0.5 -> persistent / trending      H < 0.5 -> mean-reverting

    Scales are derived FROM the window (geometric ladder up to window/4). A
    fixed ladder silently produced an all-NaN column for every window below
    ~130 bars, which is most of them.
    """
    if scales is None:
        # The largest scale is capped so the rolling std at that scale still
        # averages >= ~12 aggregated blocks. Pushing it to window/4 measurably
        # biases H downward - the self-test catches that against fractional
        # Gaussian noise of known H. The floor of 4 is what rescues the short
        # windows that previously produced an all-NaN column.
        top = int(np.clip(window // 12, 4, 32))
        scales = sorted({int(round(x)) for x in np.geomspace(2, top, 5)})
    scales = [int(x) for x in scales if 2 <= x <= max(2, window // 3)]
    scales = sorted(set(scales))
    if len(scales) < 3 or window < 12:
        return pd.Series(np.nan, index=logret.index)
    logs, logk = [], []
    for k in scales:
        agg = logret.rolling(k).sum()
        sd = agg.rolling(window).std()
        logs.append(np.log(sd.replace(0, np.nan)))
        logk.append(math.log(k))
    L = np.column_stack([s.to_numpy() for s in logs])     # (n, n_scales)
    x = np.array(logk)
    xc = x - x.mean()
    denom = (xc ** 2).sum()
    Lc = L - np.nanmean(L, axis=1, keepdims=True)
    slope = (Lc * xc).sum(axis=1) / denom
    slope[~np.isfinite(L).all(axis=1)] = np.nan
    return pd.Series(slope, index=logret.index)


def rolling_permutation_entropy(x: pd.Series, window: int, order: int = 3) -> pd.Series:
    """
    Bandt-Pompe permutation entropy of order 3, normalised to [0,1].
    Low  -> structured, potentially exploitable.
    High -> indistinguishable from noise.
    Implemented as 6 rolling means over one-hot ordinal patterns (fast).
    """
    a = x.shift(2)
    b = x.shift(1)
    c = x
    ab = (a < b).astype(int)
    bc = (b < c).astype(int)
    ac = (a < c).astype(int)
    pat = ab * 4 + bc * 2 + ac                    # 8 codes, 6 of them reachable
    valid = a.notna() & b.notna() & c.notna()
    H = pd.Series(0.0, index=x.index)
    tot = pd.Series(0.0, index=x.index)
    probs = []
    for code in range(8):
        p = ((pat == code) & valid).astype(float).rolling(window).mean()
        probs.append(p)
        tot = tot + p
    for p in probs:
        pn = (p / tot).replace(0, np.nan)
        H = H.add(-(pn * np.log(pn)).fillna(0.0), fill_value=0.0)
    H = H / math.log(6.0)
    fully_valid = valid.astype(float).rolling(window).min() > 0
    H[~fully_valid.fillna(False)] = np.nan
    return H


def rolling_shannon_entropy(r: pd.Series, window: int, bins: int = 8) -> pd.Series:
    """Shannon entropy of returns binned by rolling quantile position."""
    z = (r - r.rolling(window).mean()) / r.rolling(window).std()
    edges = np.array([-2.0, -1.2, -0.7, -0.3, 0.0, 0.3, 0.7, 1.2, 2.0])
    codes = np.digitize(z.to_numpy(), edges)
    cs = pd.Series(codes, index=r.index)
    tot = pd.Series(0.0, index=r.index)
    ps = []
    for k in range(len(edges) + 1):
        p = (cs == k).astype(float).rolling(window).mean()
        ps.append(p)
        tot = tot + p
    H = pd.Series(0.0, index=r.index)
    for p in ps:
        pn = (p / tot).replace(0, np.nan)
        H = H.add(-(pn * np.log(pn)).fillna(0.0), fill_value=0.0)
    H[z.isna()] = np.nan
    return H / math.log(len(edges) + 1)


def kalman_level_slope(y: np.ndarray, q_level: float = 1e-5,
                       q_slope: float = 1e-7, r_obs: float = 1e-3):
    """
    Local-linear-trend Kalman filter.
        state  x = [level, slope],  F = [[1,1],[0,1]],  H = [1,0]
    Returns (level, slope, innovation, innovation_z). One forward pass, causal:
    the estimate at t uses observations up to and including t.
    """
    n = len(y)
    level = np.full(n, np.nan)
    slope = np.full(n, np.nan)
    innov = np.full(n, np.nan)
    innov_z = np.full(n, np.nan)
    finite = np.isfinite(y)
    if finite.sum() < 10:
        return level, slope, innov, innov_z
    i0 = int(np.argmax(finite))
    x = np.array([y[i0], 0.0])
    P = np.eye(2) * 1.0
    F = np.array([[1.0, 1.0], [0.0, 1.0]])
    Q = np.diag([q_level, q_slope])
    H = np.array([1.0, 0.0])
    for i in range(i0, n):
        x = F @ x
        P = F @ P @ F.T + Q
        if finite[i]:
            v = y[i] - H @ x
            S = H @ P @ H + r_obs
            K = (P @ H) / S
            x = x + K * v
            P = P - np.outer(K, H @ P)
            innov[i] = v
            innov_z[i] = v / math.sqrt(max(S, 1e-300))
        level[i] = x[0]
        slope[i] = x[1]
    return level, slope, innov, innov_z


def rolling_eigen_features(ret: pd.Series, window: int,
                           horizons=(1, 2, 4, 8, 16, 32)):
    """
    Rolling PCA of the multi-horizon return matrix.
      absorption ratio = (l1+l2)/sum(l)  -- systemic fragility, rises before
                                            drawdowns (Kritzman et al.)
      spectral entropy = entropy of normalised eigenvalues -- effective number
                                            of independent modes driving price
    Vectorised: rolling second moments -> batched symmetric eigendecomposition.
    """
    cols = [ret.rolling(h).sum() for h in horizons]
    X = pd.concat(cols, axis=1)
    X.columns = [f"h{h}" for h in horizons]
    m = len(horizons)
    n = len(X)
    means = X.rolling(window).mean()
    cov = np.full((n, m, m), np.nan)
    for i in range(m):
        for j in range(i, m):
            c = (X.iloc[:, i] * X.iloc[:, j]).rolling(window).mean() - means.iloc[:, i] * means.iloc[:, j]
            v = c.to_numpy()
            cov[:, i, j] = v
            cov[:, j, i] = v
    ok = np.isfinite(cov).all(axis=(1, 2))
    absorption = np.full(n, np.nan)
    spec_ent = np.full(n, np.nan)
    eig1 = np.full(n, np.nan)
    if ok.any():
        ev = np.linalg.eigvalsh(cov[ok])
        ev = np.clip(ev, 1e-300, None)
        ev_sorted = np.sort(ev, axis=1)[:, ::-1]
        tot = ev_sorted.sum(axis=1)
        absorption[ok] = ev_sorted[:, :2].sum(axis=1) / tot
        p = ev_sorted / tot[:, None]
        spec_ent[ok] = -(p * np.log(p)).sum(axis=1) / math.log(m)
        eig1[ok] = ev_sorted[:, 0]
    idx = ret.index
    return (pd.Series(absorption, index=idx),
            pd.Series(spec_ent, index=idx),
            pd.Series(eig1, index=idx))


def rolling_ljung_box(r: pd.Series, window: int, lags: int = 5) -> pd.Series:
    """Ljung-Box Q statistic from rolling autocorrelations. Serial dependence."""
    n = window
    q = pd.Series(0.0, index=r.index)
    for k in range(1, lags + 1):
        rho = r.rolling(window).corr(r.shift(k))
        q = q + (rho ** 2) / (n - k)
    return q * n * (n + 2)


# ===========================================================================
# INGESTION, CLEANING, VALIDATION
# ===========================================================================

def load_timeframe(cfg: Config, tf: str) -> pd.DataFrame | None:
    path = cfg.input_dir / f"{cfg.symbol}_{tf}.csv"
    if not path.exists():
        alt = list(cfg.input_dir.glob(f"*_{tf}.csv"))
        if not alt:
            LOG.warning(f"  {tf}: file not found ({path.name}) - skipping")
            return None
        path = alt[0]
    df = pd.read_csv(path)
    lower = {c.lower(): c for c in df.columns}
    tcol = lower.get("datetime") or lower.get("time") or df.columns[0]
    df = df.rename(columns={tcol: "datetime"})
    df["datetime"] = pd.to_datetime(df["datetime"], errors="coerce")
    for c in ("open", "high", "low", "close"):
        if c not in df.columns:
            raise ValueError(f"{path.name}: missing required column '{c}'")
        df[c] = pd.to_numeric(df[c], errors="coerce")
    if "volume" not in df.columns:
        df["volume"] = np.nan
    if "spread" not in df.columns:
        df["spread"] = np.nan
    if "real_volume" not in df.columns:
        df["real_volume"] = 0.0
    for c in ("volume", "spread", "real_volume"):
        df[c] = pd.to_numeric(df[c], errors="coerce")
    df = df[["datetime", "open", "high", "low", "close", "volume", "spread", "real_volume"]]
    if cfg.broker_utc_offset:
        df["datetime"] = df["datetime"] - pd.Timedelta(hours=cfg.broker_utc_offset)
    return df


def clean_timeframe(df: pd.DataFrame, tf: str, cfg: Config) -> tuple[pd.DataFrame, dict]:
    rep: dict = {"timeframe": tf, "rows_raw": int(len(df))}

    df = df.dropna(subset=["datetime"])
    rep["dropped_bad_timestamp"] = rep["rows_raw"] - len(df)

    dup = int(df["datetime"].duplicated().sum())
    df = df.drop_duplicates(subset="datetime", keep="last")
    rep["duplicate_timestamps"] = dup

    df = df.sort_values("datetime").reset_index(drop=True)

    # --- OHLC coherence -----------------------------------------------------
    hi = df[["open", "high", "low", "close"]].max(axis=1)
    lo = df[["open", "high", "low", "close"]].min(axis=1)
    viol_h = int((df["high"] < hi - 1e-12).sum())
    viol_l = int((df["low"] > lo + 1e-12).sum())
    df["high"] = hi
    df["low"] = lo
    rep["ohlc_high_violations"] = viol_h
    rep["ohlc_low_violations"] = viol_l

    nonpos = int((df[["open", "high", "low", "close"]] <= 0).any(axis=1).sum())
    df = df[(df[["open", "high", "low", "close"]] > 0).all(axis=1)].reset_index(drop=True)
    rep["nonpositive_price_rows_dropped"] = nonpos

    # --- gap census ---------------------------------------------------------
    delta = TF_DELTA[tf]
    gaps = df["datetime"].diff().dropna()
    expected = pd.Timedelta(delta)
    n_gap = int((gaps > expected * 1.5).sum())
    missing_bars = int(((gaps / expected) - 1).clip(lower=0).sum())
    rep["gap_events"] = n_gap
    rep["missing_bars_estimate"] = missing_bars
    rep["largest_gap_hours"] = float(gaps.max().total_seconds() / 3600) if len(gaps) else 0.0
    rep["coverage_pct"] = float(
        100.0 * len(df) / max(1, len(df) + missing_bars)
    )

    # --- bad-tick flagging (Hampel on log returns). FLAG, never delete. -----
    lr = np.log(df["close"]).diff()
    med = lr.rolling(101, min_periods=30).median()
    mad = (lr - med).abs().rolling(101, min_periods=30).median() * 1.4826
    z = (lr - med) / mad.replace(0, np.nan)
    df["flag_outlier"] = (z.abs() > cfg.hampel_k).fillna(False).astype(np.int8)
    rep["outlier_bars_flagged"] = int(df["flag_outlier"].sum())
    rep["outlier_pct"] = float(100.0 * df["flag_outlier"].mean())

    zero_vol = int((df["volume"].fillna(0) <= 0).sum())
    rep["zero_volume_bars"] = zero_vol

    rep["rows_clean"] = int(len(df))
    rep["first_bar"] = str(df["datetime"].iloc[0]) if len(df) else None
    rep["last_bar"] = str(df["datetime"].iloc[-1]) if len(df) else None
    rep["span_days"] = float((df["datetime"].iloc[-1] - df["datetime"].iloc[0]).days) if len(df) else 0.0
    return df, rep


def cross_tf_consistency(frames: dict[str, pd.DataFrame], cfg: Config) -> list[dict]:
    """
    Resample the lower timeframe up to the higher one and compare against the
    broker's own bars. Large disagreement means corrupt or stitched history.
    """
    checks = [("M15", "H1", "1h"), ("H1", "H4", "4h"), ("H4", "D1", "1D")]
    out = []
    for lo_tf, hi_tf, rule in checks:
        if lo_tf not in frames or hi_tf not in frames:
            continue
        lo = frames[lo_tf].set_index("datetime")
        agg = lo.resample(rule, label="left", closed="left").agg(
            {"open": "first", "high": "max", "low": "min", "close": "last"}
        ).dropna()
        hi = frames[hi_tf].set_index("datetime")[["open", "high", "low", "close"]]
        j = agg.join(hi, how="inner", lsuffix="_rs", rsuffix="_bk")
        if len(j) < 50:
            out.append({"check": f"{lo_tf}->{hi_tf}", "n": int(len(j)), "status": "insufficient overlap"})
            continue
        errs = {}
        for c in ("open", "high", "low", "close"):
            e = ((j[f"{c}_rs"] - j[f"{c}_bk"]).abs() / j[f"{c}_bk"]).replace([np.inf, -np.inf], np.nan)
            errs[c] = float(e.median())
        worst = max(errs.values())
        out.append({
            "check": f"{lo_tf}->{hi_tf}", "n": int(len(j)),
            "median_rel_error": {k: round(v, 8) for k, v in errs.items()},
            "worst_median_rel_error": round(worst, 8),
            "status": "OK" if worst < cfg.resample_tol else "MISMATCH",
        })
    return out


# ===========================================================================
# FEATURE FOUNDRY
# ===========================================================================

def compute_features(df: pd.DataFrame, tf: str, cfg: Config,
                     level: str = "full") -> pd.DataFrame:
    """
    Compute the full feature block for one timeframe. Every statistic uses only
    information available at that bar's CLOSE. Availability stamping happens in
    the merge step.
    """
    w_list = WINDOWS[tf]
    if cfg.fast:
        w_list = w_list[:3]
    if level == "micro":
        w_list = w_list[:2]

    o, h, l, c = df["open"], df["high"], df["low"], df["close"]
    v = df["volume"].fillna(0.0)
    spr = df["spread"]
    f = pd.DataFrame(index=df.index)
    f["datetime"] = df["datetime"]
    f["close"] = c
    if level == "full":
        f["open"] = o
        f["high"] = h
        f["low"] = l
        f["volume"] = v
        f["flag_outlier"] = df.get("flag_outlier", 0)

    logc = np.log(c)
    r = logc.diff()
    f["ret_1"] = r
    for k in (2, 3, 5, 10, 20):
        f[f"ret_{k}"] = logc.diff(k)

    # ---------------- (a) stochastic-process estimators --------------------
    log_hl = np.log(h / l)
    log_co = np.log(c / o)
    log_ho = np.log(h / o)
    log_lo = np.log(l / o)
    log_hc = np.log(h / c)
    log_lc = np.log(l / c)

    park = (log_hl ** 2) / (4 * math.log(2))
    gk = 0.5 * log_hl ** 2 - (2 * math.log(2) - 1) * log_co ** 2
    rs = log_ho * log_hc + log_lo * log_lc

    for w in w_list:
        f[f"rv_{w}"] = (r ** 2).rolling(w).sum()
        # bipower variation: robust to jumps -> integrated variance only
        bv = (math.pi / 2) * (r.abs() * r.abs().shift(1)).rolling(w).sum()
        f[f"bv_{w}"] = bv
        rv = f[f"rv_{w}"]
        f[f"jump_ratio_{w}"] = ((rv - bv) / rv.replace(0, np.nan)).clip(lower=0)
        f[f"park_vol_{w}"] = np.sqrt(park.rolling(w).mean())
        f[f"gk_vol_{w}"] = np.sqrt(gk.rolling(w).mean().clip(lower=0))
        f[f"rs_vol_{w}"] = np.sqrt(rs.rolling(w).mean().clip(lower=0))
        # Yang-Zhang: overnight + open-to-close + Rogers-Satchell
        oc = np.log(o / c.shift(1))
        sig_o = oc.rolling(w).var()
        sig_c = log_co.rolling(w).var()
        k_yz = 0.34 / (1.34 + (w + 1) / max(w - 1, 1))
        f[f"yz_vol_{w}"] = np.sqrt((sig_o + k_yz * sig_c + (1 - k_yz) * rs.rolling(w).mean()).clip(lower=0))
        f[f"rvol_{w}"] = r.rolling(w).std()
        f[f"atr_{w}"] = pd.concat([h - l, (h - c.shift(1)).abs(), (l - c.shift(1)).abs()],
                                  axis=1).max(axis=1).rolling(w).mean()
        f[f"volofvol_{w}"] = np.log(f[f"rvol_{w}"].replace(0, np.nan)).rolling(w).std()
        f[f"amihud_{w}"] = (r.abs() / v.replace(0, np.nan)).rolling(w).mean()

    # volatility term structure and its gradient (calculus on vol)
    if len(w_list) >= 2:
        for i in range(len(w_list) - 1):
            a, b = w_list[i], w_list[i + 1]
            f[f"vol_ts_{a}_{b}"] = f[f"rvol_{a}"] / f[f"rvol_{b}"].replace(0, np.nan)
    long_w = w_list[-1]
    f["dvol_dt"] = f[f"rvol_{w_list[min(1, len(w_list)-1)]}"].diff()
    f["d2vol_dt2"] = f["dvol_dt"].diff()
    f["leverage_corr"] = r.rolling(long_w).corr(f[f"rvol_{w_list[0]}"].diff())

    # Lee-Mykland jump statistic: return standardised by local bipower vol
    lw = w_list[min(1, len(w_list) - 1)]
    sig_local = np.sqrt((math.pi / 2) * (r.abs() * r.abs().shift(1)).rolling(lw).mean())
    f["lm_stat"] = r / sig_local.replace(0, np.nan)
    f["lm_jump_flag"] = (f["lm_stat"].abs() > 4.0).astype(np.int8)
    f["lm_jump_rate"] = f["lm_jump_flag"].rolling(long_w).mean()

    # memory / mean-reversion structure
    if level == "full" and not cfg.fast:
        for w in w_list[1:]:
            f[f"hurst_{w}"] = rolling_hurst(r, w)
    else:
        f[f"hurst_{w_list[-1]}"] = rolling_hurst(r, w_list[-1])

    for w in w_list[1:]:
        for q in (2, 5):
            if w > q * 6:
                vr = (r.rolling(q).sum().rolling(w).var() /
                      (q * r.rolling(w).var()).replace(0, np.nan))
                f[f"vr_{q}_{w}"] = vr
        # Ornstein-Uhlenbeck half-life from a rolling AR(1) on log price
        y = logc.shift(1)
        dy = logc.diff()
        cov = dy.rolling(w).cov(y)
        var = y.rolling(w).var()
        beta = cov / var.replace(0, np.nan)
        with np.errstate(all="ignore"):
            hl = -math.log(2) / np.log1p(beta.clip(upper=-1e-6))
        f[f"halflife_{w}"] = pd.Series(hl, index=f.index).clip(0, 10 * w)

    # ---------------- (b) calculus / path geometry -------------------------
    ylog = logc.to_numpy(dtype=float)
    for w in w_list[:3]:
        if w < 5:
            continue
        po = min(3, w - 2)
        c1 = causal_savgol_coeffs(w, po, 1)
        c2 = causal_savgol_coeffs(w, po, 2)
        vel = causal_filter(ylog, c1)
        acc = causal_filter(ylog, c2)
        f[f"sg_vel_{w}"] = vel
        f[f"sg_acc_{w}"] = acc
        f[f"curvature_{w}"] = acc / np.power(1.0 + vel ** 2, 1.5)
    if len(w_list) >= 2 and w_list[1] >= 7:
        c3 = causal_savgol_coeffs(w_list[1], min(3, w_list[1] - 2), 3)
        f[f"sg_jerk_{w_list[1]}"] = causal_filter(ylog, c3)

    # fractional differentiation of log price -> stationary WITH memory
    if level == "full":
        d_star, _ = find_min_ffd_order(logc.iloc[::max(1, len(logc) // 6000)],
                                       cfg.ffd_threshold)
        f["ffd_close"] = frac_diff_ffd(logc, d_star, cfg.ffd_threshold)
        f.attrs["ffd_d"] = d_star

    # ---------------- (c) linear algebra / state space ---------------------
    if level == "full":
        lvl, slp, inv, invz = kalman_level_slope(ylog)
        f["kalman_level_dev"] = ylog - lvl
        f["kalman_slope"] = slp
        f["kalman_innov"] = inv
        f["kalman_innov_z"] = invz
        if not cfg.fast:
            ab, se, e1 = rolling_eigen_features(r, w_list[-1])
            f[f"absorption_{w_list[-1]}"] = ab
            f[f"spec_ent_{w_list[-1]}"] = se
            f[f"eig1_{w_list[-1]}"] = e1

    # ---------------- (d) statistics & probability -------------------------
    for w in w_list:
        mu = r.rolling(w).mean()
        sd = r.rolling(w).std()
        f[f"ret_z_{w}"] = robust_zscore(r, w)
        f[f"skew_{w}"] = r.rolling(w).skew()
        f[f"kurt_{w}"] = r.rolling(w).kurt()
        f[f"drift_t_{w}"] = mu * math.sqrt(w) / sd.replace(0, np.nan)
        f[f"pctrank_{w}"] = c.rolling(w).rank(pct=True)
        hi_w = h.rolling(w).max()
        lo_w = l.rolling(w).min()
        f[f"range_pos_{w}"] = (c - lo_w) / (hi_w - lo_w).replace(0, np.nan)
        f[f"dist_hi_{w}"] = (hi_w - c) / f[f"atr_{w}"].replace(0, np.nan)
        f[f"dist_lo_{w}"] = (c - lo_w) / f[f"atr_{w}"].replace(0, np.nan)
        q95 = r.rolling(w).quantile(0.95)
        q05 = r.rolling(w).quantile(0.05)
        f[f"tail_asym_{w}"] = (q95 + q05) / (q95 - q05).replace(0, np.nan)

    for w in w_list[1:]:
        f[f"perm_ent_{w}"] = rolling_permutation_entropy(r, w)
        if level == "full" and not cfg.fast:
            f[f"shannon_ent_{w}"] = rolling_shannon_entropy(r, w)
            f[f"ljungbox_{w}"] = rolling_ljung_box(r, w)

    # ---------------- (e) microstructure & liquidity -----------------------
    dp = c.diff()
    for w in w_list[1:]:
        cv = dp.rolling(w).cov(dp.shift(1))
        f[f"roll_spread_{w}"] = 2 * np.sqrt((-cv).clip(lower=0)) / c
        sv = np.sign(r).fillna(0) * v
        f[f"kyle_lambda_{w}"] = (r.abs().rolling(w).cov(sv.abs()) /
                                 sv.abs().rolling(w).var().replace(0, np.nan))
        f[f"efficiency_{w}"] = ((c - c.shift(w)).abs() /
                                dp.abs().rolling(w).sum().replace(0, np.nan))
        f[f"vol_z_{w}"] = robust_zscore(v, w)
        if spr.notna().any():
            f[f"spread_z_{w}"] = robust_zscore(spr, w)
            f[f"spread_rel_{w}"] = robust_rel(spr, w)
    # money-flow imbalance: where in the bar's range the close sits, x volume
    mfi = (((c - l) - (h - c)) / (h - l).replace(0, np.nan)) * v
    f["mfi_raw"] = mfi
    for w in w_list[1:]:
        f[f"mfi_imb_{w}"] = mfi.rolling(w).sum() / v.rolling(w).sum().replace(0, np.nan)
        # VPIN-style toxicity: share of volume in bars that closed directionally
        buy = ((c > o).astype(float) * v).rolling(w).sum()
        sell = ((c < o).astype(float) * v).rolling(w).sum()
        f[f"vpin_{w}"] = (buy - sell).abs() / (buy + sell).replace(0, np.nan)

    # ---------------- trend scaffolding used by the alignment tensor -------
    ef, es = w_list[0], w_list[-1]
    ema_f = c.ewm(span=ef, adjust=False).mean()
    ema_s = c.ewm(span=es, adjust=False).mean()
    f["ema_fast"] = ema_f
    f["ema_slow"] = ema_s
    f["trend_sign"] = np.sign(ema_f - ema_s)
    f["trend_strength"] = (ema_f - ema_s) / f[f"atr_{w_list[-1]}"].replace(0, np.nan)
    bbw = w_list[min(1, len(w_list) - 1)]
    bmu = c.rolling(bbw).mean()
    bsd = c.rolling(bbw).std()
    f[f"bb_z_{bbw}"] = robust_zscore(c, bbw)
    f[f"bb_width_{bbw}"] = (2 * bsd) / bmu.replace(0, np.nan)

    # ---------------- (f) temporal & session structure ---------------------
    if level == "full":
        dt = df["datetime"]
        hr = dt.dt.hour + dt.dt.minute / 60.0
        dw = dt.dt.dayofweek
        f["hour_sin"] = np.sin(2 * math.pi * hr / 24)
        f["hour_cos"] = np.cos(2 * math.pi * hr / 24)
        f["dow_sin"] = np.sin(2 * math.pi * dw / 7)
        f["dow_cos"] = np.cos(2 * math.pi * dw / 7)
        f["session_asia"] = ((hr >= 0) & (hr < 8)).astype(np.int8)
        f["session_eu"] = ((hr >= 7) & (hr < 16)).astype(np.int8)
        f["session_us"] = ((hr >= 13) & (hr < 22)).astype(np.int8)
        f["session_overlap_eu_us"] = ((hr >= 13) & (hr < 16)).astype(np.int8)
        f["is_weekend"] = (dw >= 5).astype(np.int8)
        f["week_progress"] = (dw * 24 + hr) / (7 * 24)
        f["is_month_end"] = (dt.dt.day >= 28).astype(np.int8)
        f["is_quarter_end"] = ((dt.dt.month % 3 == 0) & (dt.dt.day >= 28)).astype(np.int8)

    f = f.replace([np.inf, -np.inf], np.nan).copy()   # defragment
    return f


# ===========================================================================
# MULTI-TIMEFRAME ASSEMBLY  (the leak-free merge)
# ===========================================================================

def select_context_columns(f: pd.DataFrame) -> list[str]:
    keep = []
    for col in f.columns:
        if col == "datetime":
            continue
        if any(col.startswith(p) for p in CONTEXT_KEEP_PREFIXES):
            keep.append(col)
    return keep


def build_book(book: str, spec: dict, feats: dict[str, pd.DataFrame],
               cfg: Config) -> tuple[pd.DataFrame, dict]:
    base_tf = spec["base"]
    base = feats[base_tf].copy()
    base["decision_time"] = base["datetime"] + TF_DELTA[base_tf]
    base = base.sort_values("decision_time").reset_index(drop=True)

    audit = {"book": book, "base_tf": base_tf, "merges": []}
    out = base

    for tf in spec["context"] + spec["micro"]:
        if tf not in feats:
            LOG.warning(f"  {book}: context timeframe {tf} unavailable - skipped")
            continue
        ctx = feats[tf].copy()
        ctx["available_at"] = ctx["datetime"] + TF_DELTA[tf]
        cols = select_context_columns(ctx)
        ctx = ctx[["available_at"] + cols].rename(columns={c: f"{tf}_{c}" for c in cols})
        ctx = ctx.sort_values("available_at").reset_index(drop=True)
        stamp = f"{tf}__available_at"
        ctx = ctx.rename(columns={"available_at": stamp})
        out = pd.merge_asof(
            out, ctx,
            left_on="decision_time", right_on=stamp,
            direction="backward", allow_exact_matches=True,
        )
        # ---- LEAKAGE ASSERTION -------------------------------------------
        both = out[stamp].notna()
        violations = int((out.loc[both, stamp] > out.loc[both, "decision_time"]).sum())
        lag = (out.loc[both, "decision_time"] - out.loc[both, stamp])
        audit["merges"].append({
            "context_tf": tf,
            "columns_merged": len(cols),
            "rows_with_context": int(both.sum()),
            "coverage_pct": round(100.0 * both.mean(), 3),
            "violations": violations,
            "min_lag_seconds": float(lag.min().total_seconds()) if both.any() else None,
            "median_lag_seconds": float(lag.median().total_seconds()) if both.any() else None,
            "status": "PASS" if violations == 0 else "FAIL",
        })
        if violations:
            raise AssertionError(
                f"LEAKAGE: {violations} rows where {tf} data would not yet have existed."
            )
        out[f"has_{tf}"] = both.astype(np.int8)

    out = add_alignment_tensor(out, base_tf, spec, cfg)
    return out, audit


def add_alignment_tensor(df: pd.DataFrame, base_tf: str, spec: dict,
                         cfg: Config) -> pd.DataFrame:
    """
    Cross-timeframe alignment features. This is where hypothesis H4 lives:
    the same setup should have a materially different payoff distribution
    depending on whether the higher timeframes agree with it.
    """
    tfs = [base_tf] + spec["context"]
    score = pd.Series(0.0, index=df.index)
    wsum = 0.0
    signs = {}
    for tf in tfs:
        col = "trend_sign" if tf == base_tf else f"{tf}_trend_sign"
        if col not in df.columns:
            continue
        w = ALIGNMENT_WEIGHTS.get(tf, 0.1)
        s = df[col].fillna(0.0)
        signs[tf] = s
        score = score + w * s
        wsum += w
    if wsum > 0:
        df["align_score"] = score / wsum
    else:
        df["align_score"] = np.nan

    if len(signs) >= 2:
        M = pd.concat(signs.values(), axis=1)
        df["align_unanimity"] = (M.abs().sum(axis=1) > 0) & (M.sum(axis=1).abs() == M.abs().sum(axis=1))
        df["align_unanimity"] = df["align_unanimity"].astype(np.int8)
        df["align_dispersion"] = M.std(axis=1)

    # strength-weighted alignment (sign AND conviction)
    strengths = []
    for tf in tfs:
        col = "trend_strength" if tf == base_tf else f"{tf}_trend_strength"
        if col in df.columns:
            strengths.append(df[col].clip(-5, 5) * ALIGNMENT_WEIGHTS.get(tf, 0.1))
    if strengths:
        df["align_strength"] = pd.concat(strengths, axis=1).sum(axis=1)

    # normalised distance of price to each higher-timeframe anchor
    base_atr_col = next((c for c in df.columns if c.startswith("atr_")), None)
    for tf in spec["context"]:
        ccol, acol = f"{tf}_close", None
        for cand in df.columns:
            if cand.startswith(f"{tf}_atr_"):
                acol = cand
                break
        if ccol in df.columns and acol:
            df[f"dist_{tf}_close_atr"] = (df["close"] - df[ccol]) / df[acol].replace(0, np.nan)
        rp = [c for c in df.columns if c.startswith(f"{tf}_range_pos_")]
        if rp:
            df[f"concord_range_{tf}"] = df[rp[0]]

    # volatility-regime concordance: is short-horizon vol hot vs the higher TF?
    base_vol = next((c for c in df.columns if c.startswith("rvol_")), None)
    for tf in spec["context"]:
        hv = next((c for c in df.columns if c.startswith(f"{tf}_rvol_")), None)
        if base_vol and hv:
            df[f"concord_vol_{tf}"] = df[base_vol] / df[hv].replace(0, np.nan)

    if base_atr_col:
        df["atr_pct"] = df[base_atr_col] / df["close"]
    return df


# ===========================================================================
# QUALITY CONTROL
# ===========================================================================

def classify_family(name: str) -> str:
    for prefixes, fam in FAMILY_RULES:
        if any(name.startswith(p) for p in prefixes):
            return fam
    for tf in TF_ORDER:
        if name.startswith(f"{tf}_"):
            return "context_" + classify_family(name[len(tf) + 1:])
    return "other"


def build_feature_catalog(df: pd.DataFrame, book: str, cfg: Config) -> pd.DataFrame:
    skip = {"datetime", "decision_time"}
    rows = []
    num = df.select_dtypes(include=[np.number])
    for col in df.columns:
        if col in skip or col.endswith("__available_at"):
            continue
        s = df[col]
        if not np.issubdtype(s.dtype, np.number):
            continue
        v = s.to_numpy(dtype=float)
        finite = v[np.isfinite(v)]
        adf_t, adf_p, stat = (np.nan, np.nan, False)
        if len(finite) > 300:
            step = max(1, len(finite) // 8000)
            adf_t, adf_p, stat = adf_test(finite[::step])
        rows.append({
            "book": book,
            "feature": col,
            "family": classify_family(col),
            "timeframe": next((tf for tf in TF_ORDER if col.startswith(f"{tf}_")), "base"),
            "nan_pct": round(100.0 * float(s.isna().mean()), 3),
            "n_unique": int(s.nunique(dropna=True)),
            "mean": float(np.nanmean(v)) if len(finite) else np.nan,
            "std": float(np.nanstd(v)) if len(finite) else np.nan,
            "min": float(np.nanmin(v)) if len(finite) else np.nan,
            "max": float(np.nanmax(v)) if len(finite) else np.nan,
            "adf_stat": round(adf_t, 4) if np.isfinite(adf_t) else np.nan,
            "adf_pvalue": round(adf_p, 5) if np.isfinite(adf_p) else np.nan,
            "stationary_5pct": bool(stat),
        })
    return pd.DataFrame(rows)


def forward_leakage_probe(df: pd.DataFrame, cfg: Config) -> pd.DataFrame:
    """
    Correlate every feature with the NEXT bar's return. Real single-feature
    predictive correlation in this market is 0.02-0.08. Anything above ~0.30 is
    a bug, not a discovery. This probe exists to catch leakage, not to find edge.
    """
    fwd = np.log(df["close"]).diff().shift(-1)
    rows = []
    for col in df.columns:
        if col in ("datetime", "decision_time") or col.endswith("__available_at"):
            continue
        s = df[col]
        if not np.issubdtype(s.dtype, np.number) or s.nunique(dropna=True) < 3:
            continue
        cval = s.corr(fwd)
        if np.isfinite(cval):
            rows.append({"feature": col, "corr_next_return": round(float(cval), 5),
                         "abs_corr": abs(float(cval))})
    out = pd.DataFrame(rows).sort_values("abs_corr", ascending=False)
    return out



def _chunked_std(frame: pd.DataFrame, chunk: int = 64) -> pd.Series:
    """
    Column standard deviations without materialising a float64 copy of the frame.

    pandas computes std over a whole DataFrame at once, which allocates at least one
    float64 array the size of the frame plus a squared-deviation temporary. Doing it
    a slice of columns at a time bounds peak memory at `chunk` columns instead of all
    of them, which is the difference between 344 MiB and about 30 MiB here.
    """
    out = {}
    cols = list(frame.columns)
    for i in range(0, len(cols), chunk):
        block = frame[cols[i:i + chunk]].to_numpy(dtype=np.float32, copy=False)
        with np.errstate(invalid="ignore"):
            sd = np.nanstd(block, axis=0)
        for c, v in zip(cols[i:i + chunk], sd):
            out[c] = float(v) if np.isfinite(v) else np.nan
        del block
    return pd.Series(out, dtype=float)


def correlation_clusters(df: pd.DataFrame, max_features: int = 1200,
                         threshold: float = 0.85) -> pd.DataFrame:
    """
    Hierarchically cluster features by |correlation|. Phase 3 selects at most one
    representative per cluster, which is how the substitution effect among ~650
    heavily overlapping features is controlled.
    """
    num = df.select_dtypes(include=[np.number])
    if num.shape[1] > max_features:
        num = num.iloc[:, :max_features]
    # Take the correlation window FIRST, then look for constant columns inside it.
    #
    # This used to call num.std() across every row before slicing. pandas promotes a
    # float32 frame to float64 for nanvar and materialises (avg - values)**2 as a
    # full temporary, so on the intraday store that single line asked for a
    # (649, 69412) float64 array - 344 MiB, on top of the frame itself - and it
    # killed the whole retrain cycle with an ArrayMemoryError on a machine that was
    # also running the MT5 terminal.
    #
    # It was wasted work as well as expensive: only the last 20,000 rows are used
    # below, so variance over the full history never fed anything. Checking variance
    # inside the correlation window is also the more correct test - a column that is
    # constant THERE is exactly the one that produces NaN correlations.
    sub = num.tail(20000).copy()
    sd = _chunked_std(sub)
    sub = sub.loc[:, (sd > 0).fillna(False)]
    corr = sub.corr().fillna(0.0)
    if HAVE_SCIPY and corr.shape[0] > 2:
        # Sanitise hard. The previous version swallowed the exception and
        # silently returned "every feature is its own cluster", which looks
        # like a result and is not one.
        d = np.asarray(1.0 - corr.abs().to_numpy(dtype=np.float64), dtype=np.float64)
        d = np.nan_to_num(d, nan=1.0, posinf=1.0, neginf=0.0)
        d = np.clip(d, 0.0, 1.0)
        d = np.ascontiguousarray((d + d.T) / 2.0)
        np.fill_diagonal(d, 0.0)
        try:
            cond = squareform(d, checks=False)
            if not np.isfinite(cond).all():
                raise ValueError("non-finite condensed distance matrix")
            Z = linkage(cond, method="average")
            labels = fcluster(Z, t=1.0 - threshold, criterion="distance")
        except Exception as e:
            LOG.warning(f"  hierarchical clustering failed ({type(e).__name__}: {e}); "
                        f"falling back to greedy threshold clustering")
            labels = _greedy_clusters(corr, threshold)
    else:
        labels = _greedy_clusters(corr, threshold)
    return pd.DataFrame({"feature": corr.columns, "cluster": labels}).sort_values("cluster")


def _greedy_clusters(corr: pd.DataFrame, threshold: float) -> np.ndarray:
    C = corr.abs().to_numpy()
    n = C.shape[0]
    labels = np.zeros(n, dtype=int)
    reps: list[int] = []
    for i in range(n):
        hit = next((k for k, j in enumerate(reps) if C[i, j] > threshold), None)
        if hit is None:
            reps.append(i)
            hit = len(reps) - 1
        labels[i] = hit + 1
    return labels


def feature_health(cat: pd.DataFrame, df: pd.DataFrame) -> pd.DataFrame:
    """
    Flag features Phase 2/3 must not use:
      all_nan          - the column never produced a value (a bug, gated on)
      high_nan         - >15% missing after warm-up
      zero_variance    - constant, carries no information
      near_constant    - >99.5% of rows share one value
    Emitted as a file so downstream phases drop them deterministically rather
    than each re-deriving its own opinion.
    """
    rows = []
    for _, rec in cat.iterrows():
        col = rec["feature"]
        s = df[col]
        n = len(s)
        vc_top = float(s.value_counts(dropna=True).iloc[0] / n) if s.notna().any() else 1.0
        flags = []
        if rec["nan_pct"] >= 99.9:
            flags.append("all_nan")
        elif rec["nan_pct"] > 15:
            flags.append("high_nan")
        if rec["n_unique"] <= 1:
            flags.append("zero_variance")
        elif vc_top > 0.995:
            flags.append("near_constant")
        rows.append({"feature": col, "family": rec["family"],
                     "nan_pct": rec["nan_pct"], "n_unique": rec["n_unique"],
                     "top_value_share": round(vc_top, 5),
                     "flags": ";".join(flags), "usable": not bool(flags)})
    return pd.DataFrame(rows)


def bar_calendar_profile(frames: dict[str, pd.DataFrame]) -> dict:
    """
    How many bars the broker actually prints per weekday / hour.

    Coverage of 87% on D1 is not corruption, it is the broker's calendar - but
    Phase 2 has to know its exact shape, because 'trades per week' and the
    vertical barrier are both defined in calendar time while the data is
    indexed in bar time.
    """
    prof = {}
    for tf, df in frames.items():
        dt = df["datetime"]
        dow = dt.dt.dayofweek.value_counts().sort_index()
        names = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
        per_dow = {names[i]: int(dow.get(i, 0)) for i in range(7)}
        weeks = max(1, (dt.iloc[-1] - dt.iloc[0]).days / 7)
        prof[tf] = {
            "bars_per_weekday": per_dow,
            "bars_per_week_mean": round(len(df) / weeks, 2),
            "weekday_share_pct": {k: round(100 * v / max(1, len(df)), 2)
                                  for k, v in per_dow.items()},
            "distinct_hours": int(dt.dt.hour.nunique()),
            "median_bar_spacing_min": float(dt.diff().median().total_seconds() / 60),
        }
    return prof


# ===========================================================================
# PLOTS
# ===========================================================================

def make_plots(frames: dict[str, pd.DataFrame], stores: dict[str, pd.DataFrame],
               outdir: Path) -> None:
    if not HAVE_MPL:
        LOG.warning("matplotlib not available - skipping plots")
        return
    pdir = outdir / "plots"
    pdir.mkdir(exist_ok=True)
    plt.rcParams.update({
        "figure.dpi": 120, "savefig.dpi": 120, "axes.grid": True,
        "grid.color": PALETTE["grid"], "grid.linewidth": 0.6,
        "axes.edgecolor": PALETTE["grid"], "axes.labelcolor": PALETTE["ink"],
        "text.color": PALETTE["ink"], "xtick.color": PALETTE["ink"],
        "ytick.color": PALETTE["ink"], "font.size": 9,
        "axes.spines.top": False, "axes.spines.right": False,
    })

    # 1. data coverage timeline
    fig, ax = plt.subplots(figsize=(9, 3.6))
    tfs = [t for t in TF_ORDER if t in frames]
    for i, tf in enumerate(tfs):
        d = frames[tf]["datetime"]
        ax.hlines(i, d.iloc[0], d.iloc[-1], lw=7, color=PALETTE["a"], alpha=0.85)
        ax.text(d.iloc[-1], i, f"  {len(d):,} bars", va="center", fontsize=8,
                color=PALETTE["muted"])
    ax.set_yticks(range(len(tfs)))
    ax.set_yticklabels(tfs)
    ax.set_title("Data coverage by timeframe", loc="left", fontweight="bold")
    fig.tight_layout()
    fig.savefig(pdir / "01_coverage.png")
    plt.close(fig)

    # 2. realised volatility term structure
    fig, ax = plt.subplots(figsize=(9, 3.6))
    for tf, col in (("D1", PALETTE["a"]), ("H4", PALETTE["b"]), ("H1", PALETTE["c"])):
        if tf not in frames:
            continue
        d = frames[tf]
        r = np.log(d["close"]).diff()
        ann = math.sqrt(365 * 24 * 3600 / TF_DELTA[tf].total_seconds())
        ax.plot(d["datetime"], r.rolling(30).std() * ann * 100, lw=0.9, color=col, label=tf)
    ax.set_ylabel("annualised vol %")
    ax.legend(frameon=False)
    ax.set_title("Realised volatility term structure", loc="left", fontweight="bold")
    fig.tight_layout()
    fig.savefig(pdir / "02_vol_term_structure.png")
    plt.close(fig)

    # 3. return distribution vs normal
    if "D1" in frames:
        r = np.log(frames["D1"]["close"]).diff().dropna()
        fig, axes = plt.subplots(1, 2, figsize=(9, 3.4))
        axes[0].hist(r, bins=120, color=PALETTE["a"], alpha=0.85, density=True)
        xs = np.linspace(r.min(), r.max(), 300)
        axes[0].plot(xs, np.exp(-0.5 * ((xs - r.mean()) / r.std()) ** 2) /
                     (r.std() * math.sqrt(2 * math.pi)), color=PALETTE["warn"], lw=1.2,
                     label="normal")
        axes[0].legend(frameon=False)
        axes[0].set_title("D1 log returns vs normal", loc="left", fontweight="bold")
        q = np.linspace(0.001, 0.999, 400)
        emp = np.quantile(r, q)
        try:
            from scipy.stats import norm
            theo = norm.ppf(q) * r.std() + r.mean()
        except Exception:
            theo = np.sqrt(2) * np.vectorize(lambda p: math.erf(0))(q) * r.std()
        axes[1].plot(theo, emp, ".", ms=2, color=PALETTE["d"])
        lim = [min(theo.min(), emp.min()), max(theo.max(), emp.max())]
        axes[1].plot(lim, lim, color=PALETTE["muted"], lw=0.8)
        axes[1].set_title("QQ plot (fat tails expected)", loc="left", fontweight="bold")
        fig.tight_layout()
        fig.savefig(pdir / "03_return_distribution.png")
        plt.close(fig)

    # 4. NaN profile of each feature store
    for book, df in stores.items():
        nan = df.isna().mean().sort_values(ascending=False).head(40) * 100
        if nan.empty:
            continue
        fig, ax = plt.subplots(figsize=(8, max(3, 0.22 * len(nan))))
        ax.barh(nan.index[::-1], nan.values[::-1], color=PALETTE["b"], height=0.7)
        ax.set_xlabel("% NaN")
        ax.set_title(f"{book}: 40 highest-NaN columns", loc="left", fontweight="bold")
        fig.tight_layout()
        fig.savefig(pdir / f"04_nan_profile_{book}.png")
        plt.close(fig)

    # 5. alignment score distribution
    for book, df in stores.items():
        if "align_score" not in df.columns:
            continue
        fig, ax = plt.subplots(figsize=(7, 3.2))
        ax.hist(df["align_score"].dropna(), bins=41, color=PALETTE["c"], alpha=0.9)
        ax.set_xlabel("cross-timeframe alignment score")
        ax.set_title(f"{book}: alignment tensor distribution", loc="left", fontweight="bold")
        fig.tight_layout()
        fig.savefig(pdir / f"05_alignment_{book}.png")
        plt.close(fig)

    LOG.info(f"  plots written to {pdir}")


# ===========================================================================
# OUTPUT
# ===========================================================================

def save_store(df: pd.DataFrame, path_base: Path, dtype: str) -> str:
    out = df.copy()
    fl = out.select_dtypes(include=["float64"]).columns
    out[fl] = out[fl].astype(dtype)
    try:
        p = path_base.with_suffix(".parquet")
        out.to_parquet(p, index=False)
        return str(p)
    except Exception as e:
        LOG.warning(f"  parquet unavailable ({e}); falling back to csv.gz")
        p = Path(str(path_base) + ".csv.gz")
        out.to_csv(p, index=False, compression="gzip")
        return str(p)


def write_markdown_report(report: dict, outdir: Path) -> None:
    L = []
    A = L.append
    A("# Phase 1 - Data Foundation & Feature Foundry\n")
    A(f"**Run:** {report['run_timestamp']}  ")
    A(f"**Symbol:** {report['symbol']}  ")
    A(f"**Broker->UTC offset applied:** {report['broker_utc_offset']} h  ")
    A(f"**Runtime:** {report['runtime_seconds']:.1f} s\n")

    A(f"\n## Gate verdict: **{report['gate']['verdict']}**\n")
    A("| Gate | Value | Required | Result |")
    A("|---|---|---|---|")
    for g in report["gate"]["checks"]:
        A(f"| {g['name']} | {g['value']} | {g['required']} | {'PASS' if g['pass'] else 'FAIL'} |")

    A("\n## 1. Raw data ingestion\n")
    A("| TF | Rows raw | Rows clean | Dups | OHLC fixes | Gaps | Coverage % | Outliers % | First | Last |")
    A("|---|---|---|---|---|---|---|---|---|---|")
    for r in report["timeframes"]:
        A(f"| {r['timeframe']} | {r['rows_raw']:,} | {r['rows_clean']:,} | "
          f"{r['duplicate_timestamps']} | {r['ohlc_high_violations']+r['ohlc_low_violations']} | "
          f"{r['gap_events']} | {r['coverage_pct']:.2f} | {r['outlier_pct']:.3f} | "
          f"{str(r['first_bar'])[:16]} | {str(r['last_bar'])[:16]} |")

    A("\n## 2. Cross-timeframe consistency\n")
    A("| Check | n | Worst median rel. error | Status |")
    A("|---|---|---|---|")
    for c in report["cross_tf_consistency"]:
        A(f"| {c['check']} | {c.get('n','-')} | {c.get('worst_median_rel_error','-')} | {c.get('status')} |")

    A("\n## 3. Leakage audit (availability contract)\n")
    A("| Book | Context TF | Cols | Coverage % | Min lag (s) | Violations | Status |")
    A("|---|---|---|---|---|---|---|")
    for a in report["leakage_audit"]:
        for m in a["merges"]:
            A(f"| {a['book']} | {m['context_tf']} | {m['columns_merged']} | "
              f"{m['coverage_pct']} | {m['min_lag_seconds']} | {m['violations']} | {m['status']} |")
    A("\n*Min lag must be >= 0: a higher-timeframe bar becomes visible exactly "
      "when it closes, never before. A negative lag would be leakage.*\n")

    A("\n## 4. Feature stores\n")
    A("| Book | Rows | Features | Post-warmup NaN % | Span |")
    A("|---|---|---|---|---|")
    for b, s in report["stores"].items():
        A(f"| {b} | {s['rows']:,} | {s['n_features']} | {s['nan_pct_post_warmup']:.2f} | "
          f"{str(s['first'])[:16]} -> {str(s['last'])[:16]} |")

    A("\n### Feature health\n")
    A("| Book | Usable | Degenerate | All-NaN | High-NaN (>15%) | Corr. clusters |")
    A("|---|---|---|---|---|---|")
    for b, s in report["stores"].items():
        A(f"| {b} | {s['n_usable']} | {s['n_degenerate']} | {s['n_all_nan']} | "
          f"{s['n_high_nan']} | {s['n_correlation_clusters']} of {s['n_features_clustered']} |")

    A("\n### Broker bar calendar\n")
    A("| TF | Bars/week | Mon | Tue | Wed | Thu | Fri | Sat | Sun |")
    A("|---|---|---|---|---|---|---|---|---|")
    for tf, pr in report.get("bar_calendar_profile", {}).items():
        sh = pr["weekday_share_pct"]
        A(f"| {tf} | {pr['bars_per_week_mean']} | " +
          " | ".join(f"{sh[d]:.1f}%" for d in ["Mon","Tue","Wed","Thu","Fri","Sat","Sun"]) + " |")

    A("\n### Feature families\n")
    A("| Family | Count |")
    A("|---|---|")
    for k, v in report["family_counts"].items():
        A(f"| {k} | {v} |")

    A("\n## 5. Stationarity\n")
    for b, s in report["stores"].items():
        A(f"- **{b}**: {s['stationary_pct']:.1f}% of features ADF-stationary at 5%; "
          f"chosen FFD order d* = {s.get('ffd_d','n/a')}")

    A("\n## 6. Forward-return leakage probe\n")
    A("Highest |correlation| between any feature and the NEXT bar return. "
      "Values above 0.30 indicate a bug, not an edge.\n")
    A("| Feature | corr(next return) |")
    A("|---|---|")
    for b, s in report["stores"].items():
        for row in s["top_forward_corr"][:8]:
            A(f"| {b}: {row['feature']} | {row['corr_next_return']} |")

    A("\n## 7. Next step\n")
    if report["gate"]["verdict"] == "PASS":
        A("Foundation is sound. Proceed to **Phase 2 - Labeling, Regimes & "
          "Sample Weighting** (`phase2_labeling_regimes.py`).")
    else:
        A("One or more gates failed. Review the failing rows above before "
          "building Phase 2 on this foundation.")
    (outdir / "data_quality_report.md").write_text("\n".join(L), encoding="utf-8")


# ===========================================================================
# SELF-TEST  (run with --selftest; proves the causality claim on your machine)
# ===========================================================================

def run_selftest(cfg: Config) -> int:
    """
    Validates the primitives that the whole pipeline rests on:
      1. causal Savitzky-Golay reproduces exact analytic derivatives
      2. FFD reduces to identity at d=0 and to diff() at d=1
      3. ADF classifies a random walk / white noise correctly
      4. the Hurst estimator recovers the true H of fractional Gaussian noise
      5. END-TO-END: perturbing the future leaves every past feature bit-identical
    """
    rng = np.random.default_rng(11)
    fails = []
    print("=" * 78)
    print("PHASE 1 SELF-TEST")
    print("=" * 78)

    # 1. causal Savitzky-Golay
    t = np.arange(300.0)
    y = 3.0 + 0.7 * t + 0.02 * t ** 2
    d1 = causal_filter(y, causal_savgol_coeffs(9, 2, 1))
    d2 = causal_filter(y, causal_savgol_coeffs(9, 2, 2))
    e1 = float(np.nanmax(np.abs(d1[20:] - (0.7 + 0.04 * t[20:]))))
    e2 = float(np.nanmax(np.abs(d2[20:] - 0.04)))
    for nm, e in (("causal SG 1st derivative", e1), ("causal SG 2nd derivative", e2)):
        ok = e < 1e-6
        print(f"  [{'PASS' if ok else 'FAIL'}] {nm:<42} max err {e:.2e}")
        if not ok:
            fails.append(nm)

    # 2. fractional differentiation
    s = pd.Series(np.log(100 + np.cumsum(rng.standard_normal(5000)) * 0.01))
    e0 = float(np.nanmax(np.abs(frac_diff_ffd(s, 0.0) - s)))
    e1d = float(np.nanmax(np.abs((frac_diff_ffd(s, 1.0) - s.diff()).dropna())))
    for nm, e in (("FFD d=0 is the identity", e0), ("FFD d=1 equals diff()", e1d)):
        ok = e < 1e-9
        print(f"  [{'PASS' if ok else 'FAIL'}] {nm:<42} max err {e:.2e}")
        if not ok:
            fails.append(nm)

    # 3. ADF
    rw = np.cumsum(rng.standard_normal(20000))
    wn = rng.standard_normal(20000)
    for nm, arr, want in (("ADF: random walk is NON-stationary", rw, False),
                          ("ADF: white noise IS stationary", wn, True)):
        tstat, _, stat = adf_test(arr)
        ok = (stat == want)
        print(f"  [{'PASS' if ok else 'FAIL'}] {nm:<42} t={tstat:.2f}")
        if not ok:
            fails.append(nm)

    # 4. Hurst vs fractional Gaussian noise of known H
    def fgn(n, H, rg):
        k = np.arange(2 * n)
        g = 0.5 * (np.abs(k + 1) ** (2 * H) - 2 * np.abs(k) ** (2 * H) + np.abs(k - 1) ** (2 * H))
        circ = np.r_[g[:n + 1], g[1:n][::-1]]
        lam = np.fft.fft(circ).real.clip(0)
        z = rg.standard_normal(len(lam)) + 1j * rg.standard_normal(len(lam))
        return np.fft.fft(np.sqrt(lam / len(lam)) * z).real[:n]

    worst_h = 0.0
    for Ht in (0.3, 0.4, 0.5, 0.6, 0.7):
        est = float(rolling_hurst(pd.Series(fgn(40000, Ht, rng)), 1024).median())
        worst_h = max(worst_h, abs(est - Ht))
        print(f"         Hurst  true={Ht:.1f}  estimated={est:.3f}  error={est-Ht:+.3f}")
    ok = worst_h < 0.06
    print(f"  [{'PASS' if ok else 'FAIL'}] {'Hurst estimator accuracy':<42} worst err {worst_h:.3f}")
    if not ok:
        fails.append("Hurst accuracy")

    # 5. END-TO-END CAUSALITY -- the one that actually matters
    src = None
    for tf in ("H4", "H1", "D1"):
        p = cfg.input_dir / f"{cfg.symbol}_{tf}.csv"
        if p.exists():
            src, src_tf = p, tf
            break
    if src is None:
        print("  [SKIP] end-to-end causality test (no input CSVs found)")
    else:
        df = pd.read_csv(src)
        df["datetime"] = pd.to_datetime(df["datetime"])
        df = df.tail(20000).reset_index(drop=True)
        cut = len(df) - 500
        a = compute_features(df.copy(), src_tf, cfg)
        pert = df.copy()
        for c in ("open", "high", "low", "close"):
            pert.loc[cut:, c] = pert.loc[cut:, c] * 1.35
        if "volume" in pert:
            pert.loc[cut:, "volume"] = pert.loc[cut:, "volume"] * 9
        b = compute_features(pert, src_tf, cfg)
        cols = [c for c in a.columns
                if c != "datetime" and np.issubdtype(a[c].dtype, np.number)]
        A = a.loc[:cut - 1, cols].to_numpy(float)
        B = b.loc[:cut - 1, cols].to_numpy(float)
        d = np.abs(A - B)
        d[~np.isfinite(A) & ~np.isfinite(B)] = 0.0
        mism = np.isfinite(A) != np.isfinite(B)
        bad = [cols[j] for j in range(len(cols))
               if (np.nanmax(d[:, j]) if np.isfinite(d[:, j]).any() else 0) > 1e-9
               or mism[:, j].any()]
        ok = not bad
        print(f"  [{'PASS' if ok else 'FAIL'}] "
              f"{'END-TO-END: past is blind to the future':<42} "
              f"{len(cols)} features, {cut} past rows")
        if bad:
            print(f"         contaminated: {bad[:15]}")
            fails.append("end-to-end causality")

    print("=" * 78)
    print(f"  SELF-TEST: {'ALL PASS' if not fails else 'FAILURES: ' + ', '.join(fails)}")
    print("=" * 78)
    return 0 if not fails else 1


# ===========================================================================
# MAIN
# ===========================================================================

def main() -> int:
    ap = argparse.ArgumentParser(description="Phase 1 - data foundation & feature foundry")
    ap.add_argument("--symbol", default="BTCUSD")
    ap.add_argument("--input-dir", default="input_files")
    ap.add_argument("--output-dir", default="results_phase1")
    ap.add_argument("--broker-utc-offset", type=float, default=0.0,
                    help="Hours to subtract from broker timestamps to reach UTC")
    ap.add_argument("--fast", action="store_true", help="Skip the heaviest features")
    ap.add_argument("--use-micro", action="store_true",
                    help="Also merge an M5/M1 microstructure block into the intraday "
                         "store (large NaN region on older data - see notes)")
    ap.add_argument("--history-years", type=float, default=2.0,
                    help="Truncate EVERY timeframe to this many recent years so all "
                         "books share one market regime (0 = use the full export)")
    ap.add_argument("--selftest", action="store_true",
                    help="Validate the math primitives and prove no feature sees "
                         "the future, then exit")
    args = ap.parse_args()

    cfg = Config(
        symbol=args.symbol,
        input_dir=Path(args.input_dir),
        output_dir=Path(args.output_dir),
        broker_utc_offset=args.broker_utc_offset,
        fast=args.fast,
        use_micro=args.use_micro,
        history_years=args.history_years,
    )
    if cfg.use_micro:
        BOOKS["intraday"]["micro"] = list(MICRO_TFS)
    if args.selftest:
        return run_selftest(cfg)
    setup_logging(cfg.output_dir)
    t_start = time.perf_counter()

    LOG.info("=" * 78)
    LOG.info("PHASE 1 - DATA FOUNDATION & FEATURE FOUNDRY")
    LOG.info("=" * 78)
    LOG.info(f"symbol={cfg.symbol}  input={cfg.input_dir}  output={cfg.output_dir}"
             f"  fast={cfg.fast}")
    if not HAVE_SM:
        LOG.info("statsmodels not installed - using built-in ADF implementation")
    if not HAVE_SCIPY:
        LOG.info("scipy not installed - using greedy correlation clustering")

    # ---- 1. ingest & clean -------------------------------------------------
    LOG.info("\n[1/7] Ingesting and cleaning raw MT5 exports")
    frames: dict[str, pd.DataFrame] = {}
    tf_reports = []
    for tf in TF_ORDER:
        raw = load_timeframe(cfg, tf)
        if raw is None or raw.empty:
            continue
        clean, rep = clean_timeframe(raw, tf, cfg)
        frames[tf] = clean
        tf_reports.append(rep)
        LOG.info(f"  {tf:<4} {rep['rows_clean']:>8,} bars | coverage {rep['coverage_pct']:6.2f}% "
                 f"| gaps {rep['gap_events']:>4} | outliers {rep['outlier_pct']:.3f}% "
                 f"| {str(rep['first_bar'])[:10]} -> {str(rep['last_bar'])[:10]}")
    if not frames:
        LOG.error("No input files found. Run fetch_btcusd_mt5.py first.")
        return 1

    # ---- 1b. truncate every timeframe to ONE common recent window ----------
    # Features are computed on bars BEFORE the cut too (warm-up), then those rows
    # are dropped, so the window opens with fully-formed features instead of a few
    # hundred NaNs. The cut is anchored on the LAST bar common to all timeframes so
    # the books line up on both ends.
    if cfg.history_years and cfg.history_years > 0:
        last_common = min(f["datetime"].max() for f in frames.values())
        cut = last_common - pd.Timedelta(days=int(round(365.25 * cfg.history_years)))
        cfg._history_cut = cut
        LOG.info(f"\n[1b/7] Common history window: last {cfg.history_years:g} years "
                 f"({str(cut)[:10]} -> {str(last_common)[:10]})")
        for tf in list(frames):
            f = frames[tf]
            keep = f["datetime"] >= cut
            n_in = int(keep.sum())
            if n_in < 50:
                LOG.warning(f"  {tf:<4} only {n_in} bars inside the window - "
                            f"kept as CONTEXT only, not usable as a base")
            # keep warm-up bars before the cut; they are dropped after features
            first_idx = max(0, int(np.argmax(keep.to_numpy())) - cfg.warmup_bars)
            frames[tf] = f.iloc[first_idx:].reset_index(drop=True)
            LOG.info(f"  {tf:<4} {n_in:>7,} bars in window "
                     f"(+{int(keep.sum() == 0 and 0 or (len(frames[tf]) - n_in)):,} warm-up)")
    else:
        cfg._history_cut = None
        LOG.info("\n[1b/7] History truncation disabled (--history-years 0)")

    calendar = bar_calendar_profile(frames)
    for tf, pr in calendar.items():
        share = pr["weekday_share_pct"]
        thin = [k for k, v in share.items() if v < 10.0]
        if thin:
            LOG.info(f"  {tf:<4} broker calendar: thin/absent weekdays {thin} "
                     f"({pr['bars_per_week_mean']} bars/week)")

    # ---- 2. cross-timeframe consistency ------------------------------------
    LOG.info("\n[2/7] Cross-timeframe consistency audit")
    consistency = cross_tf_consistency(frames, cfg)
    for c in consistency:
        LOG.info(f"  {c['check']:<10} n={c.get('n',0):>7,}  "
                 f"worst_err={c.get('worst_median_rel_error','n/a')}  -> {c.get('status')}")

    # ---- 3. feature foundry ------------------------------------------------
    LOG.info("\n[3/7] Feature foundry")
    needed = set()
    for spec in BOOKS.values():
        needed |= {spec["base"]}
        needed |= set(spec["context"])
        needed |= set(spec["micro"])
    feats: dict[str, pd.DataFrame] = {}
    ffd_orders = {}
    for tf in TF_ORDER:
        if tf not in frames or tf not in needed:
            continue
        is_micro = tf in MICRO_TFS
        with Timer(f"{tf} features"):
            f = compute_features(frames[tf], tf, cfg, level="micro" if is_micro else "full")
        feats[tf] = f
        if "ffd_d" in f.attrs:
            ffd_orders[tf] = f.attrs["ffd_d"]
        LOG.info(f"  {tf:<4} -> {f.shape[1]-1:>4} features on {len(f):,} bars"
                 f"{'  [micro]' if is_micro else ''}")

    # ---- 4. leak-free multi-timeframe assembly -----------------------------
    LOG.info("\n[4/7] Multi-timeframe assembly (leak-free as-of merge)")
    stores: dict[str, pd.DataFrame] = {}
    audits = []
    for book, spec in BOOKS.items():
        if spec["base"] not in feats:
            LOG.warning(f"  {book}: base timeframe {spec['base']} missing - skipped")
            continue
        with Timer(f"{book} assembly"):
            df, audit = build_book(book, spec, feats, cfg)
        # drop the warm-up rows now that every rolling feature is fully formed
        cut = getattr(cfg, "_history_cut", None)
        if cut is not None and "datetime" in df.columns:
            n0 = len(df)
            df = df[df["datetime"] >= cut].reset_index(drop=True)
            if n0 != len(df):
                LOG.info(f"  {book:<9} dropped {n0-len(df):,} warm-up rows "
                         f"-> {len(df):,} rows from {str(cut)[:10]}")
        audits.append(audit)
        for m in audit["merges"]:
            LOG.info(f"  {book:<9} <- {m['context_tf']:<4} {m['columns_merged']:>3} cols | "
                     f"cov {m['coverage_pct']:6.2f}% | min lag {m['min_lag_seconds']}s | "
                     f"{m['status']}")
        # drop warm-up region: keep from the first row where <20% of columns are NaN
        nan_share = df.isna().mean(axis=1)
        ready = np.where(nan_share.to_numpy() < 0.20)[0]
        if len(ready):
            df = df.iloc[ready[0]:].reset_index(drop=True)
        stores[book] = df
        LOG.info(f"  {book:<9} store: {len(df):,} rows x {df.shape[1]} columns")

    # ---- 5. quality control ------------------------------------------------
    LOG.info("\n[5/7] Quality control")
    store_reports = {}
    family_counts: dict[str, int] = {}
    for book, df in stores.items():
        with Timer(f"{book} QC"):
            cat = build_feature_catalog(df, book, cfg)
            probe = forward_leakage_probe(df, cfg)
            clusters = correlation_clusters(df)
        health = feature_health(cat, df)
        health.to_csv(cfg.output_dir / f"feature_health_{book}.csv", index=False)
        cat.to_csv(cfg.output_dir / f"feature_catalog_{book}.csv", index=False)
        cat[["feature", "family", "adf_stat", "adf_pvalue", "stationary_5pct"]].to_csv(
            cfg.output_dir / f"stationarity_report_{book}.csv", index=False)
        probe.to_csv(cfg.output_dir / f"forward_corr_probe_{book}.csv", index=False)
        clusters.to_csv(cfg.output_dir / f"correlation_clusters_{book}.csv", index=False)

        for fam, n in cat["family"].value_counts().items():
            family_counts[fam] = family_counts.get(fam, 0) + int(n)

        n_feat = int(len(cat))
        nan_pct = float(df.select_dtypes(include=[np.number]).isna().mean().mean() * 100)
        stat_pct = float(100.0 * cat["stationary_5pct"].mean())
        top = probe.head(15)[["feature", "corr_next_return"]].to_dict("records")
        store_reports[book] = {
            "rows": int(len(df)),
            "n_features": n_feat,
            "n_columns": int(df.shape[1]),
            "nan_pct_post_warmup": round(nan_pct, 3),
            "stationary_pct": round(stat_pct, 2),
            "max_abs_forward_corr": round(float(probe["abs_corr"].max()), 5) if len(probe) else 0.0,
            "top_forward_corr": top,
            "n_correlation_clusters": int(clusters["cluster"].nunique()),
            "n_features_clustered": int(len(clusters)),
            "n_all_nan": int((health["flags"].str.contains("all_nan")).sum()),
            "n_high_nan": int((health["flags"].str.contains("high_nan")).sum()),
            "n_degenerate": int((~health["usable"]).sum()),
            "n_usable": int(health["usable"].sum()),
            "first": str(df["datetime"].iloc[0]),
            "last": str(df["datetime"].iloc[-1]),
            "ffd_d": ffd_orders.get(BOOKS[book]["base"]),
        }
        LOG.info(f"  {book:<9} {n_feat} features ({store_reports[book]['n_usable']} usable, "
                 f"{store_reports[book]['n_degenerate']} degenerate) | NaN {nan_pct:.2f}% | "
                 f"stationary {stat_pct:.1f}% | "
                 f"{clusters['cluster'].nunique()} clusters from {len(clusters)} | "
                 f"max |corr(next ret)| {store_reports[book]['max_abs_forward_corr']}")

    # ---- 6. persist --------------------------------------------------------
    LOG.info("\n[6/7] Writing outputs")
    for book, df in stores.items():
        p = save_store(df, cfg.output_dir / f"feature_store_{book}", cfg.float_dtype)
        LOG.info(f"  {p}")
    make_plots(frames, stores, cfg.output_dir)

    # ---- 7. gates ----------------------------------------------------------
    LOG.info("\n[7/7] Acceptance gates")
    checks = []

    def gate(name, value, required, ok):
        checks.append({"name": name, "value": value, "required": required, "pass": bool(ok)})

    all_viol = sum(m["violations"] for a in audits for m in a["merges"])
    gate("Leakage audit violations", all_viol, "0", all_viol == 0)

    min_lags = [m["min_lag_seconds"] for a in audits for m in a["merges"]
                if m["min_lag_seconds"] is not None]
    # An HTF bar that closes at the SAME instant as the base bar is legitimately
    # known at that instant, so lag == 0 is correct. Negative lag is leakage.
    gate("Min HTF availability lag (s)", min(min_lags) if min_lags else "n/a",
         ">= 0", bool(min_lags) and min(min_lags) >= 0)

    worst_cons = max([c.get("worst_median_rel_error", 0) or 0 for c in consistency], default=0)
    gate("Cross-TF median rel. error", round(worst_cons, 6), f"< {cfg.resample_tol}",
         worst_cons < cfg.resample_tol)

    # One gate block per book. The row floors differ because the bases do: two years
    # is ~70k M15 bars, ~17k H1 bars and only ~4.4k H4 bars. Holding H4 to the old
    # 15,000-row bar would be demanding eight years of history back, which is the
    # very thing this window exists to avoid.
    row_floors = {"intraday": cfg.gate_min_rows_intraday,
                  "medium": cfg.gate_min_rows_medium,
                  "swing": cfg.gate_min_rows_swing}
    for book in BOOKS:
        if book not in store_reports:
            continue
        s = store_reports[book]
        lbl = book.capitalize()
        gate(f"{lbl} rows", s["rows"], f">= {row_floors.get(book, 1000):,}",
             s["rows"] >= row_floors.get(book, 1000))
        gate(f"{lbl} NaN %", s["nan_pct_post_warmup"], f"< {cfg.gate_max_nan_pct}",
             s["nan_pct_post_warmup"] < cfg.gate_max_nan_pct)
        gate(f"{lbl} features", s["n_features"], f">= {cfg.gate_min_features}",
             s["n_features"] >= cfg.gate_min_features)
        gate(f"{lbl} stationary %", s["stationary_pct"],
             f">= {cfg.gate_min_stationary_pct}",
             s["stationary_pct"] >= cfg.gate_min_stationary_pct)
        gate(f"{lbl} max |corr(next ret)|", s["max_abs_forward_corr"],
             f"< {cfg.gate_max_fwd_corr}", s["max_abs_forward_corr"] < cfg.gate_max_fwd_corr)
    tot_allnan = sum(v["n_all_nan"] for v in store_reports.values())
    gate("All-NaN feature columns", tot_allnan, "0", tot_allnan == 0)

    verdict = "PASS" if all(c["pass"] for c in checks) else "FAIL"

    report = {
        "phase": 1,
        "run_timestamp": datetime.now().isoformat(timespec="seconds"),
        "symbol": cfg.symbol,
        "broker_utc_offset": cfg.broker_utc_offset,
        "config": {k: (str(v) if isinstance(v, Path) else v) for k, v in asdict(cfg).items()},
        "runtime_seconds": time.perf_counter() - t_start,
        "timeframes": tf_reports,
        "cross_tf_consistency": consistency,
        "bar_calendar_profile": calendar,
        "leakage_audit": audits,
        "stores": store_reports,
        "family_counts": dict(sorted(family_counts.items(), key=lambda x: -x[1])),
        "ffd_orders": ffd_orders,
        "gate": {"verdict": verdict, "checks": checks},
    }
    (cfg.output_dir / "data_quality_report.json").write_text(
        json.dumps(report, indent=2, default=str), encoding="utf-8")
    (cfg.output_dir / "leakage_audit.json").write_text(
        json.dumps(audits, indent=2, default=str), encoding="utf-8")
    write_markdown_report(report, cfg.output_dir)

    print("\n" + "=" * 78)
    print("PHASE 1 ACCEPTANCE GATES")
    print("=" * 78)
    for c in checks:
        mark = "PASS" if c["pass"] else "FAIL"
        print(f"  [{mark}]  {c['name']:<34} {str(c['value']):>14}   (need {c['required']})")
    print("=" * 78)
    print(f"  GATE VERDICT: {verdict}")
    print("=" * 78)
    for book, s in store_reports.items():
        print(f"  {book:<9} {s['rows']:>8,} rows x {s['n_columns']:>4} cols  "
              f"| {s['first'][:16]} -> {s['last'][:16]}")
    print(f"\n  Outputs in: {cfg.output_dir.resolve()}")
    print(f"  Runtime: {report['runtime_seconds']:.1f}s")
    if verdict == "PASS":
        print("\n  Next: share results_phase1/data_quality_report.md, then Phase 2.")
    else:
        print("\n  Fix the FAILing gates before building Phase 2 on this foundation.")
    return 0 if verdict == "PASS" else 2


if __name__ == "__main__":
    sys.exit(main())
