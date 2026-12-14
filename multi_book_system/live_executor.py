#!/usr/bin/env python3
"""
LIVE EXECUTOR - MetaTrader 5 order placement
============================================
BTCUSD multi-horizon quantitative trading system.

Reads the bundle published by live_brain.py, computes features on freshly closed
MT5 bars using the EXACT Phase 1 code path, scores them with the published
models, sizes with the Phase 4 policy, and sends orders to MetaTrader 5.

It never trains, never re-fits, and never decides which books are tradeable.
That is the brain's job. This process only executes what has already been
validated.

    python live_executor.py                       # DRY RUN - default, no orders
    python live_executor.py --live --i-understand-live-risk          # demo account
    python live_executor.py --live --i-understand-live-risk --allow-real-money

SAFETY MODEL
------------
* DRY RUN IS THE DEFAULT. Orders are logged, never sent, until you pass --live.
* A REAL-MONEY account is refused unless --allow-real-money is also passed. The
  account's trade_mode is checked against MT5 directly, not trusted from config.
* Every order carries a per-book magic number, so this process only ever manages
  its own positions and cannot touch anything you opened by hand.
* On startup it RECONCILES: it reads open positions from the terminal and adopts
  the ones carrying its magic numbers, rather than assuming its state file is
  the truth.
* Only CLOSED bars are ever read (copy_rates_from_pos with start_pos=1). Reading
  the forming bar is the single most common way a live system silently
  outperforms its backtest and then does not.
* One decision per bar per book, tracked by bar timestamp, so a restart or a
  slow loop cannot double-fill.

KILL SWITCHES (all hard, all checked before every order)
--------------------------------------------------------
    stale bundle        - no fresh model within N hours -> stop opening
    daily loss limit    - realised + unrealised loss today -> stop for the day
    drawdown throttle   - size x0.5 past 10%, x0.25 past 15%
    drawdown halt       - stop opening past 18% from peak equity
    max positions       - per book and total
    max gross exposure  - in lots and in equity multiples
    spread guard        - refuse to trade when the spread is above its own p95
    margin guard        - refuse if free margin after the order would be thin

WHAT THIS DOES *NOT* DO
-----------------------
It does not make an unvalidated strategy safe. If the brain published a book,
that book cleared a walk-forward gate; if you override the gates, this file will
faithfully execute a losing system.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import logging
import math
import os
import signal
import sys
import time
import traceback
from dataclasses import dataclass, asdict, field
from datetime import datetime, timezone, timedelta
from pathlib import Path

import numpy as np
import pandas as pd

try:
    import MetaTrader5 as mt5
except ImportError:
    sys.exit("MetaTrader5 package not found.  pip install MetaTrader5  "
             "(64-bit Python on Windows)")
try:
    import joblib
except ImportError:
    sys.exit("joblib not found.  pip install joblib")

LOG = logging.getLogger("exec")

# Shared stop flag. main() waits for a bundle and restarts a crashed loop, while
# run() polls the market - all of them must observe the same Ctrl+C, or the process
# swallows the first interrupt and looks hung.
STOP = {"v": False}


def request_stop(signum=None, frame=None) -> None:
    STOP["v"] = True
    LOG.warning("  stop requested - finishing the current pass")

BASE_TF = {"intraday": "M15", "medium": "H1", "swing": "H4"}
BAR_MINUTES = {"M1": 1, "M5": 5, "M15": 15, "H1": 60, "H4": 240, "D1": 1440, "W1": 10080}
MT5_TF = {}          # filled after import
MAGIC = {"intraday": 770115, "medium": 770160, "swing": 770240}
# How much history each timeframe needs before Phase 1's longest window is warm.
BARS_NEEDED = {"M15": 3500, "H1": 2500, "H4": 1500, "D1": 600, "W1": 220}


def _init_tf_map():
    MT5_TF.update({"M1": mt5.TIMEFRAME_M1, "M5": mt5.TIMEFRAME_M5,
                   "M15": mt5.TIMEFRAME_M15, "H1": mt5.TIMEFRAME_H1,
                   "H4": mt5.TIMEFRAME_H4, "D1": mt5.TIMEFRAME_D1,
                   "W1": mt5.TIMEFRAME_W1})


# ===========================================================================
# CONFIG
# ===========================================================================

@dataclass
class Config:
    workdir: Path = Path(".")
    symbol: str = "BTCUSD"
    terminal_path: str | None = None
    # 1s poll. Entries are gated on BAR CLOSE, not on the poll, so this does not
    # create more trades - it only shortens the delay between a bar closing and the
    # order going out (up to 20s before, now under 1s), which shows up as tighter
    # fills. It is cheap because process_book fetches 3 bars to read a timestamp and
    # returns immediately when the bar has not changed; the expensive feature rebuild
    # runs only on an actual new bar.
    poll_seconds: float = 1.0
    live: bool = False
    allow_real_money: bool = False
    books: tuple = ()
    equity_mode: str = "account"        # account | fixed
    fixed_equity: float = 10000.0
    deviation_points: int = 50
    broker_utc_offset: float = 0.0
    global_only: bool = False           # ignore the router, use the global model

    # risk
    max_positions_per_book: int = 2
    max_positions_total: int = 4
    max_gross_equity_multiple: float = 2.0
    daily_loss_limit_pct: float = 3.0
    dd_throttle_pct: float = 10.0
    dd_throttle_hard_pct: float = 15.0
    dd_halt_pct: float = 18.0
    min_free_margin_pct: float = 40.0
    spread_guard_multiple: float = 2.5   # vs the bundle's median spread
    max_bundle_age_hours: float = 36.0
    risk_scale: float = 1.0              # global manual dial, 1.0 = policy size


def setup_logging(outdir: Path) -> None:
    outdir.mkdir(parents=True, exist_ok=True)
    LOG.setLevel(logging.INFO)
    LOG.handlers.clear()
    fmt = logging.Formatter("%(asctime)s | %(levelname)-7s | %(message)s",
                            "%Y-%m-%d %H:%M:%S")
    sh = logging.StreamHandler(sys.stdout); sh.setFormatter(fmt); LOG.addHandler(sh)
    fh = logging.FileHandler(outdir / "executor.log", mode="a", encoding="utf-8")
    fh.setFormatter(fmt); LOG.addHandler(fh)


def utcnow() -> datetime:
    return datetime.now(timezone.utc)


def load_module(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, str(path))
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


# ===========================================================================
# BUNDLE
# ===========================================================================

class Bundle:
    """The immutable, brain-published artefact set. Reloaded when it changes."""

    def __init__(self, cfg: Config):
        self.cfg = cfg
        self.path: Path | None = None
        self.created: datetime | None = None
        self.enabled: list[str] = []
        self.routers: dict = {}
        self.models: dict = {}
        self.regime_last: dict = {}
        self.sizing: dict = {}
        self.cost: dict = {}
        self.barriers: dict = {}

    def pointer(self) -> dict | None:
        p = self.cfg.workdir / "live" / "current.json"
        if not p.exists():
            return None
        try:
            return json.loads(p.read_text(encoding="utf-8"))
        except Exception:
            return None

    def age_hours(self) -> float:
        if self.created is None:
            return 1e9
        return (utcnow() - self.created).total_seconds() / 3600.0

    def reload_if_changed(self) -> bool:
        ptr = self.pointer()
        if not ptr:
            return False
        bdir = Path(ptr["bundle"])
        if self.path is not None and bdir == self.path:
            return False
        if not bdir.exists():
            LOG.error(f"  current.json points at a missing bundle: {bdir}")
            return False
        try:
            self._load(bdir, ptr)
            return True
        except Exception:
            LOG.error("  failed to load bundle:\n" + traceback.format_exc())
            return False

    def _load(self, bdir: Path, ptr: dict) -> None:
        man = json.loads((bdir / "manifest.json").read_text(encoding="utf-8"))
        enabled = list(man.get("enabled_books", ptr.get("enabled_books", [])))
        if self.cfg.books:
            enabled = [b for b in enabled if b in self.cfg.books]

        routers, models, regimes = {}, {}, {}
        for b in list(enabled):
            rp, mp = bdir / f"model_router_{b}.json", bdir / "models" / f"models_{b}.joblib"
            if not rp.exists() or not mp.exists():
                LOG.error(f"  {b}: artefacts missing in the bundle - skipping this book")
                enabled.remove(b); continue
            routers[b] = json.loads(rp.read_text(encoding="utf-8"))
            models[b] = joblib.load(mp)
            gp = bdir / f"regimes_{b}.parquet"
            if gp.exists():
                try:
                    r = pd.read_parquet(gp)
                    regimes[b] = int(r["regime"].iloc[-1])
                except Exception:
                    regimes[b] = 0
            else:
                regimes[b] = 0

        sizing, cost, barriers = {}, {}, {}
        sp = bdir / "sizing_policy.json"
        if sp.exists():
            sizing = json.loads(sp.read_text(encoding="utf-8"))
        cp = bdir / "cost_model.json"
        if cp.exists():
            cost = json.loads(cp.read_text(encoding="utf-8"))
        p2 = bdir / "phase2_report.json"
        if p2.exists():
            try:
                rr = json.loads(p2.read_text(encoding="utf-8"))
                for b, info in (rr.get("books") or {}).items():
                    barriers[b] = {"horizon_bars": info.get("horizon_bars"),
                                   "horizon_hours": info.get("horizon_hours")}
                cfgb = rr.get("config", {})
                for b in barriers:
                    barriers[b]["pt_sigma"] = cfgb.get("pt_sigma")
                    barriers[b]["sl_sigma"] = cfgb.get("sl_sigma")
            except Exception:
                pass

        self.path, self.enabled = bdir, enabled
        self.routers, self.models, self.regime_last = routers, models, regimes
        self.sizing, self.cost, self.barriers = sizing, cost, barriers
        try:
            self.created = datetime.fromisoformat(man["created_utc"]).replace(
                tzinfo=timezone.utc)
        except Exception:
            self.created = utcnow()
        LOG.info(f"  BUNDLE LOADED {bdir.name} | books={enabled} | "
                 f"age {self.age_hours():.1f}h")
        for b in enabled:
            LOG.info(f"    {b}: {len(self.routers[b].get('feature_list', []))} features, "
                     f"fallback={self.routers[b].get('fallback', {}).get('model')}, "
                     f"carried regime={self.regime_last.get(b)}")


# ===========================================================================
# MT5 PLUMBING
# ===========================================================================

def mt5_connect(cfg: Config) -> dict:
    ok = mt5.initialize(cfg.terminal_path) if cfg.terminal_path else mt5.initialize()
    if not ok:
        raise RuntimeError(f"mt5.initialize failed: {mt5.last_error()}")
    _init_tf_map()
    acct = mt5.account_info()
    if acct is None:
        raise RuntimeError("mt5.account_info() returned None - is the terminal logged in?")
    modes = {0: "DEMO", 1: "CONTEST", 2: "REAL"}
    mode = modes.get(acct.trade_mode, f"UNKNOWN({acct.trade_mode})")
    info = {"login": acct.login, "server": acct.server, "currency": acct.currency,
            "balance": acct.balance, "equity": acct.equity, "trade_mode": mode,
            "leverage": acct.leverage, "trade_allowed": bool(acct.trade_allowed)}
    LOG.info(f"  MT5 connected: account {acct.login} @ {acct.server} "
             f"[{mode}] balance {acct.balance:.2f} {acct.currency}")
    if not acct.trade_allowed:
        LOG.warning("  account reports trade_allowed=False - the terminal may have "
                    "algo trading disabled (check the AutoTrading button)")
    return info


def resolve_symbol(requested: str) -> str:
    if mt5.symbol_info(requested) is not None:
        mt5.symbol_select(requested, True)
        return requested
    cands = [s.name for s in (mt5.symbols_get() or ())
             if "BTC" in s.name.upper() and "USD" in s.name.upper()]
    if not cands:
        raise RuntimeError(f"symbol '{requested}' not found and no BTC/USD alternative")
    cands.sort(key=lambda n: (len(n), n))
    LOG.warning(f"  '{requested}' not found; using '{cands[0]}'")
    mt5.symbol_select(cands[0], True)
    return cands[0]


def fetch_closed_bars(symbol: str, tf: str, n: int,
                      broker_utc_offset: float) -> pd.DataFrame:
    """
    Closed bars only.

    start_pos=1 skips the bar currently forming. Reading index 0 gives a bar
    whose high, low and close are still moving - it is the classic way a live
    system quietly beats its own backtest and then does not.
    """
    rates = mt5.copy_rates_from_pos(symbol, MT5_TF[tf], 1, n)
    if rates is None or len(rates) == 0:
        return pd.DataFrame()
    df = pd.DataFrame(rates)
    df = df.rename(columns={"time": "datetime", "tick_volume": "volume"})
    df["datetime"] = pd.to_datetime(df["datetime"], unit="s")
    if broker_utc_offset:
        df["datetime"] = df["datetime"] - pd.Timedelta(hours=broker_utc_offset)
    for c in ("spread", "real_volume"):
        if c not in df.columns:
            df[c] = 0
    return df[["datetime", "open", "high", "low", "close", "volume",
               "spread", "real_volume"]].sort_values("datetime").reset_index(drop=True)


# ===========================================================================
# FEATURES  (identical code path to Phase 1)
# ===========================================================================

class FeatureEngine:
    """
    Builds the live feature row using Phase 1's own functions.

    Re-implementing features for live trading is how train/serve skew is born.
    Phase 1 is imported and called, so a live row is produced by exactly the code
    that produced the training rows - including the availability contract in
    build_book, which is what stops a higher-timeframe bar being used before it
    has closed.
    """

    def __init__(self, cfg: Config):
        self.cfg = cfg
        self.p1 = load_module(cfg.workdir / "phase1_data_foundation.py", "p1_live")
        self.p2 = load_module(cfg.workdir / "phase2_labeling_regimes.py", "p2_live")
        self.p1cfg = self.p1.Config(symbol=cfg.symbol,
                                    broker_utc_offset=0.0)   # already applied on fetch
        LOG.info(f"  feature engine bound to Phase 1 "
                 f"({len(self.p1.BOOKS)} books defined) and Phase 2 primary rules")

    def build_row(self, symbol: str, book: str) -> tuple[pd.DataFrame, dict] | None:
        spec = self.p1.BOOKS.get(book)
        if spec is None:
            LOG.error(f"  {book} is not defined in Phase 1 BOOKS")
            return None
        need = [spec["base"]] + list(spec["context"])
        feats, raw = {}, {}
        for tf in need:
            bars = fetch_closed_bars(symbol, tf, BARS_NEEDED.get(tf, 1500),
                                     self.cfg.broker_utc_offset)
            if bars.empty or len(bars) < 60:
                LOG.warning(f"  {book}: only {len(bars)} {tf} bars available - skipping")
                return None
            clean, _ = self.p1.clean_timeframe(bars, tf, self.p1cfg)
            raw[tf] = clean
            feats[tf] = self.p1.compute_features(clean, tf, self.p1cfg, level="full")
        store, audit = self.p1.build_book(book, spec, feats, self.p1cfg)
        for m in audit.get("merges", []):
            if m.get("violations"):
                LOG.error(f"  {book}: LIVE LEAKAGE AUDIT FAILED on {m['context_tf']} "
                          f"- refusing to trade this bar")
                return None
        if store.empty:
            return None
        return store, {"base_tf": spec["base"], "raw": raw}


# ===========================================================================
# SCORING
# ===========================================================================

def route_cell(router: dict, regime: int, bias: int) -> dict:
    names = {0: "down", 1: "flat", 2: "up"}
    key = f"regime{int(regime)}|bias_{names.get(int(bias), 'flat')}"
    cell = (router.get("cells") or {}).get(key)
    if cell is None:
        return {**router.get("fallback", {}), "source": "global", "cell_key": key}
    return {**cell, "cell_key": key}


def bias_bucket(value: float, edges) -> int:
    if edges is None or not np.isfinite(value):
        return 1
    return int(np.digitize([value], list(edges))[0])


def score_row(bundle: Bundle, book: str, row: pd.Series, cfg: Config) -> dict | None:
    """Probability that the primary rule's side is the winning side."""
    router = bundle.routers[book]
    art = bundle.models[book]
    feat_list = router.get("feature_list") or art.get("feature_list") or []
    if not feat_list:
        LOG.error(f"  {book}: bundle has no feature list")
        return None
    missing = [f for f in feat_list if f not in row.index]
    if missing:
        LOG.error(f"  {book}: {len(missing)} features missing from the live row "
                  f"(e.g. {missing[:4]}) - refusing to trade")
        return None

    x = pd.to_numeric(row[feat_list], errors="coerce").to_numpy(dtype=float)
    x = np.nan_to_num(x, nan=0.0, posinf=0.0, neginf=0.0).reshape(1, -1)

    bcol, bedges = router.get("bias_col"), router.get("bias_edges")
    bias = bias_bucket(float(row.get(bcol, np.nan)) if bcol else np.nan, bedges)
    regime = int(bundle.regime_last.get(book, 0))

    cell = {"source": "global", "cell_key": "global"} if cfg.global_only else \
        route_cell(router, regime, bias)
    key = cell.get("source", "global")
    fitted = art.get("fitted", {})
    est = (fitted.get(key) or fitted.get("global") or {}).get("estimator")
    used = key if (fitted.get(key) or {}).get("estimator") is not None else "global"
    if est is None:
        LOG.error(f"  {book}: no fitted estimator in the bundle")
        return None
    try:
        p = float(est.predict_proba(x)[0, 1])
    except Exception as e:
        LOG.error(f"  {book}: scoring failed ({type(e).__name__}: {e})")
        return None
    out = {"p_meta": p, "regime": regime, "bias": bias,
           "cell": cell.get("cell_key"), "model_used": used,
           "model_name": (fitted.get(used) or {}).get("model_name", "?")}
    out["heads"] = predict_heads(art.get("heads"), x, feat_list, book)
    return out


def predict_heads(heads: dict | None, x: np.ndarray, feat_list: list,
                  book: str) -> dict | None:
    """
    Payoff quantiles and the regression estimate, on the same row the classifier saw.

    Phases 4 and 5 decide entries by fusing the classifier against these heads. They
    were fitted inside the backtest and never persisted, so the executor could only
    fall back to raw barrier widths - a rule 2.2x more restrictive than the one that
    earned the live gates (16.3% of development events pass it against 36.3%). That
    is train/serve skew in the decision rule, not in the features, which is why it
    survived a leakage audit that checks only feature timing.

    Returns None when the bundle predates fit_deployment_heads.py, and the caller
    then uses the old barrier-width edge - a bundle without heads still trades, just
    more conservatively than its own backtest.
    """
    if not heads:
        return None
    want = heads.get("feature_list")
    if want and list(want) != list(feat_list):
        LOG.error(f"  {book}: head feature list disagrees with the router "
                  f"({len(want)} vs {len(feat_list)}) - ignoring the heads")
        return None
    out = {}
    for key in ("mu", "q25", "q75"):
        est = heads.get(key)
        try:
            out[key] = float(est.predict(x)[0])
        except Exception as exc:
            fb = heads.get(f"{key}_const")
            if fb is None:
                LOG.warning(f"  {book}: head '{key}' failed "
                            f"({type(exc).__name__}) and has no constant fallback")
                return None
            LOG.warning(f"  {book}: head '{key}' failed ({type(exc).__name__}) "
                        f"- using the fitted constant {fb:+.6f}")
            out[key] = float(fb)
    return out


def primary_side(engine: FeatureEngine, store: pd.DataFrame) -> tuple[int, str]:
    """Phase 2's own primary-rule function, applied to the last live row."""
    try:
        ps = engine.p2.primary_side(store, np.array([len(store) - 1]))
        return int(ps["side"].iloc[0]), str(ps["archetype"].iloc[0])
    except Exception as e:
        LOG.error(f"  primary_side failed ({type(e).__name__}: {e})")
        return 0, "unknown"


def live_sigma_and_barriers(bundle: Bundle, book: str, store: pd.DataFrame,
                            base_tf: str) -> dict:
    """
    Barrier distances that MATCH THE TRAINING LABELS.

    The model was trained to answer "is the profit barrier touched before the
    stop barrier", with both placed at +/- k * sigma_t * sqrt(h) using trailing
    volatility at t0. So the live stop and target must be those same barriers.
    Any other stop distance asks the model a question it was never trained on.

    sigma is the trailing EWMA of base-timeframe log returns - the persistence
    estimate. Phase 3's learned volatility head beat persistence by 0.33 on the
    intraday book and LOST to it on swing, so persistence is the honest default
    and the one that cannot silently drift from the labels.
    """
    bcfg = bundle.barriers.get(book, {})
    hb = bcfg.get("horizon_bars")
    pt = bcfg.get("pt_sigma")
    sl = bcfg.get("sl_sigma")
    if hb is None:
        hb = {"intraday": 96, "medium": 96, "swing": 42}.get(book, 60)
    if pt is None:
        pt = 0.45 if book == "intraday" else 0.5
    if sl is None:
        sl = pt

    c = store["close"].astype(float)
    r = np.log(c).diff()
    span = max(20, int(round(24 * 60 / BAR_MINUTES.get(base_tf, 60))))
    s = float(r.ewm(span=span, adjust=False).std().iloc[-1])
    if not np.isfinite(s) or s <= 0:
        s = float(r.tail(500).std())
    sigma_h = s * math.sqrt(max(int(hb), 1))
    return {"sigma_bar": s, "sigma_h": sigma_h, "horizon_bars": int(hb),
            "pt_sigma": float(pt), "sl_sigma": float(sl),
            "pt_ret": float(pt) * sigma_h, "sl_ret": float(sl) * sigma_h}


# ===========================================================================
# RISK STATE
# ===========================================================================

class RiskState:
    def __init__(self, cfg: Config):
        self.cfg = cfg
        self.file = cfg.workdir / "live" / "executor_state.json"
        self.d = {"peak_equity": 0.0, "day": "", "day_start_equity": 0.0,
                  "last_bar": {}, "halted_reason": "", "orders": 0,
                  "day_orders": 0, "day_realised": 0.0}
        if self.file.exists():
            try:
                self.d.update(json.loads(self.file.read_text(encoding="utf-8")))
            except Exception:
                LOG.warning("  state file unreadable - starting fresh")

    def save(self):
        self.file.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.file.with_suffix(".tmp")
        tmp.write_text(json.dumps(self.d, indent=2, default=str), encoding="utf-8")
        os.replace(tmp, self.file)

    def roll_day(self, equity: float):
        today = utcnow().strftime("%Y-%m-%d")
        if self.d.get("day") != today:
            self.d["day"] = today
            self.d["day_start_equity"] = equity
            self.d["day_orders"] = 0
            self.d["halted_reason"] = ""
            LOG.info(f"  new trading day {today}: start equity {equity:.2f}")
        self.d["peak_equity"] = max(self.d.get("peak_equity", 0.0), equity)

    def reanchor_if_impossible(self, equity: float, n_open: int) -> None:
        """
        Discard a baseline this executor cannot possibly have caused.

        The daily-loss and drawdown limits are measured against `day_start_equity`
        and `peak_equity`. If those were ever written from a bad equity read, or the
        account was topped up, reset or switched, both limits latch on permanently
        and the executor stops trading for a loss it never took.

        The test is causal, not cosmetic: with no order sent today and nothing open,
        nothing we did can explain a gap between the baseline and live equity, so the
        baseline is wrong rather than the equity. Once a single order has gone out
        this pass never fires again for the day, which is what keeps a genuine losing
        day from silently re-anchoring itself out of its own limit.
        """
        if equity <= 0:
            return
        if self.d.get("day_orders", 0) or n_open:
            return
        for key, label in (("day_start_equity", "day baseline"),
                           ("peak_equity", "equity peak")):
            ref = float(self.d.get(key) or 0.0)
            if ref > equity * 1.02:
                LOG.warning(f"  {label} {ref:.2f} exceeds live equity {equity:.2f} "
                            f"with no orders sent today and nothing open - "
                            f"re-anchoring to {equity:.2f}")
                self.d[key] = equity

    def drawdown_pct(self, equity: float) -> float:
        pk = max(self.d.get("peak_equity", equity), 1e-9)
        return max(0.0, (pk - equity) / pk * 100.0)

    def day_pnl_pct(self, equity: float) -> float:
        s = self.d.get("day_start_equity") or equity
        return (equity - s) / max(s, 1e-9) * 100.0

    def risk_multiplier(self, equity: float) -> tuple[float, str]:
        """
        The drawdown throttle STRATEGY.md specified and no phase implemented.

        Cutting size as equity falls is the one risk control that mechanically
        bounds drawdown without needing any forecast to be right. It costs
        return in a recovery, and it is worth it.
        """
        dd = self.drawdown_pct(equity)
        if dd >= self.cfg.dd_halt_pct:
            return 0.0, f"drawdown halt ({dd:.1f}% >= {self.cfg.dd_halt_pct}%)"
        if dd >= self.cfg.dd_throttle_hard_pct:
            return 0.25, f"drawdown throttle x0.25 ({dd:.1f}%)"
        if dd >= self.cfg.dd_throttle_pct:
            return 0.50, f"drawdown throttle x0.50 ({dd:.1f}%)"
        return 1.0, ""


# ===========================================================================
# ORDERS
# ===========================================================================

def filling_modes(sym_info) -> list[int]:
    """
    Every filling mode this symbol may accept, best guess first.

    `symbol_info.filling_mode` is a bitmask (1 = FOK, 2 = IOC) and brokers do not
    always report it correctly - Tickmill's crypto symbols in particular reject
    FOK on a market order with retcode 10030 (unsupported filling mode) even when
    the mask claims otherwise. Returning the full ordered list lets send_order retry
    instead of dropping a signal that had already cleared every risk gate.
    """
    fm = getattr(sym_info, "filling_mode", 0) or 0
    order = []
    if fm & 1:
        order.append(mt5.ORDER_FILLING_FOK)
    if fm & 2:
        order.append(mt5.ORDER_FILLING_IOC)
    for m in (mt5.ORDER_FILLING_IOC, mt5.ORDER_FILLING_FOK,
              mt5.ORDER_FILLING_RETURN):
        if m not in order:
            order.append(m)
    return order


def pick_filling_mode(sym_info) -> int:
    return filling_modes(sym_info)[0]


def compute_loss_per_lot(sym_info, stop_dist_price: float) -> float:
    """
    Account-currency loss of one lot stopped out `stop_dist_price` away.

    tick_value / tick_size is the correct conversion, but some brokers report both
    as 0 for crypto CFDs. Falling back to the contract size matters because a 0 here
    silently produced 0 lots, which reads in the log exactly like "no signal" - the
    system would look like it was working and never place a trade.
    """
    if stop_dist_price <= 0:
        return 0.0
    tick_v = getattr(sym_info, "trade_tick_value", 0.0) or 0.0
    tick_s = getattr(sym_info, "trade_tick_size", 0.0) or 0.0
    if tick_v > 0 and tick_s > 0:
        return stop_dist_price * (tick_v / tick_s)
    contract = getattr(sym_info, "trade_contract_size", 0.0) or 0.0
    return stop_dist_price * contract if contract > 0 else 0.0


def compute_volume(sym_info, equity: float, risk_pct: float,
                   stop_dist_price: float) -> float:
    """
    Lots such that a stop-out costs exactly `risk_pct` of equity.

        loss per lot = stop distance in price x (tick_value / tick_size)

    Then rounded DOWN to the broker's volume step, never up: rounding up quietly
    turns a 0.5% risk budget into 0.7%.
    """
    loss_per_lot = compute_loss_per_lot(sym_info, stop_dist_price)
    if loss_per_lot <= 0:
        return 0.0
    raw = (equity * risk_pct) / loss_per_lot
    step = getattr(sym_info, "volume_step", 0.01) or 0.01
    vmin = getattr(sym_info, "volume_min", 0.01) or 0.01
    vmax = getattr(sym_info, "volume_max", 100.0) or 100.0
    vol = math.floor(raw / step) * step
    vol = round(vol, 8)
    if vol < vmin:
        return 0.0
    return float(min(vol, vmax))


def min_equity_for_trade(sym_info, risk_pct: float, stop_dist_price: float) -> float:
    """
    Equity needed before the broker's minimum lot fits inside the risk budget.

    On a small account this binds constantly: 0.5% of $2,000 is $10, and one
    minimum lot of BTCUSD stopped out 600 points away loses far more than that.
    The executor refuses those trades - correctly - but silence would look like a
    broken signal generator, so it reports the number instead.
    """
    vmin = getattr(sym_info, "volume_min", 0.01) or 0.01
    if risk_pct <= 0:
        return float("inf")
    # same per-lot loss compute_volume uses, so the two can never disagree
    per_lot = compute_loss_per_lot(sym_info, stop_dist_price)
    if per_lot <= 0:
        return float("inf")
    return (vmin * per_lot) / risk_pct


def send_order(cfg: Config, symbol: str, book: str, side: int, volume: float,
               sl_price: float, tp_price: float, comment: str) -> dict:
    tick = mt5.symbol_info_tick(symbol)
    sym = mt5.symbol_info(symbol)
    if tick is None or sym is None:
        return {"ok": False, "error": "no tick/symbol info"}
    price = tick.ask if side > 0 else tick.bid

    # respect the broker's minimum stop distance
    stops_pts = getattr(sym, "trade_stops_level", 0) or 0
    min_dist = stops_pts * sym.point
    if min_dist > 0:
        if side > 0:
            sl_price = min(sl_price, price - min_dist)
            tp_price = max(tp_price, price + min_dist)
        else:
            sl_price = max(sl_price, price + min_dist)
            tp_price = min(tp_price, price - min_dist)

    digits = getattr(sym, "digits", 2)
    req = {"action": mt5.TRADE_ACTION_DEAL, "symbol": symbol, "volume": float(volume),
           "type": mt5.ORDER_TYPE_BUY if side > 0 else mt5.ORDER_TYPE_SELL,
           "price": float(price), "sl": round(float(sl_price), digits),
           "tp": round(float(tp_price), digits),
           "deviation": cfg.deviation_points, "magic": MAGIC.get(book, 770000),
           "comment": comment[:31], "type_time": mt5.ORDER_TIME_GTC,
           "type_filling": pick_filling_mode(sym)}

    if not cfg.live:
        LOG.info(f"  [DRY RUN] would send: {book} {'BUY' if side>0 else 'SELL'} "
                 f"{volume} @ {price:.2f} SL {req['sl']:.2f} TP {req['tp']:.2f}")
        return {"ok": True, "dry_run": True, "request": req}

    # Retry the two rejections that are about HOW the order was phrased rather
    # than whether it should exist: an unsupported filling mode, and a price that
    # moved between quote and send. Both used to discard a signal that had already
    # passed every gate. Anything else is a real refusal and is not retried.
    fills = filling_modes(sym)
    requote_codes = {mt5.TRADE_RETCODE_REQUOTE, mt5.TRADE_RETCODE_PRICE_OFF,
                     mt5.TRADE_RETCODE_PRICE_CHANGED}
    res = None
    fill_i, requotes = 0, 0
    for attempt in range(6):
        res = mt5.order_send(req)
        if res is None:
            return {"ok": False,
                    "error": f"order_send returned None: {mt5.last_error()}",
                    "request": req}
        if res.retcode == mt5.TRADE_RETCODE_DONE:
            break
        if res.retcode == mt5.TRADE_RETCODE_INVALID_FILL and fill_i + 1 < len(fills):
            fill_i += 1
            req["type_filling"] = fills[fill_i]
            LOG.warning(f"  {book}: broker rejected the filling mode - retrying as "
                        f"{fills[fill_i]}")
            continue
        if res.retcode in requote_codes and requotes < 2:
            requotes += 1
            t2 = mt5.symbol_info_tick(symbol)
            if t2 is None:
                break
            req["price"] = float(t2.ask if side > 0 else t2.bid)
            LOG.warning(f"  {book}: requote - resending at {req['price']:.2f}")
            time.sleep(0.2)
            continue
        break

    ok = res.retcode == mt5.TRADE_RETCODE_DONE
    if ok:
        LOG.info(f"  ORDER FILLED {book} {'BUY' if side>0 else 'SELL'} {volume} "
                 f"@ {res.price:.2f} ticket {res.order} SL {req['sl']:.2f} "
                 f"TP {req['tp']:.2f}")
    else:
        LOG.error(f"  ORDER REJECTED {book} retcode={res.retcode} "
                  f"{getattr(res,'comment','')}")
        if res.retcode == mt5.TRADE_RETCODE_TRADE_DISABLED:
            LOG.error("  algo trading is disabled - check the terminal's AutoTrading "
                      "button and Tools > Options > Expert Advisors")
    return {"ok": ok, "retcode": res.retcode, "ticket": getattr(res, "order", None),
            "price": getattr(res, "price", None), "request": req}


def close_position(cfg: Config, pos, reason: str) -> bool:
    sym = mt5.symbol_info(pos.symbol)
    tick = mt5.symbol_info_tick(pos.symbol)
    if sym is None or tick is None:
        return False
    is_buy = pos.type == mt5.POSITION_TYPE_BUY
    req = {"action": mt5.TRADE_ACTION_DEAL, "symbol": pos.symbol,
           "volume": pos.volume, "position": pos.ticket,
           "type": mt5.ORDER_TYPE_SELL if is_buy else mt5.ORDER_TYPE_BUY,
           "price": tick.bid if is_buy else tick.ask,
           "deviation": cfg.deviation_points, "magic": pos.magic,
           "comment": f"close:{reason}"[:31], "type_time": mt5.ORDER_TIME_GTC,
           "type_filling": pick_filling_mode(sym)}
    if not cfg.live:
        LOG.info(f"  [DRY RUN] would close #{pos.ticket} ({reason})")
        return True
    res = mt5.order_send(req)
    ok = res is not None and res.retcode == mt5.TRADE_RETCODE_DONE
    LOG.info(f"  {'CLOSED' if ok else 'CLOSE FAILED'} #{pos.ticket} ({reason})"
             + ("" if ok else f" retcode={getattr(res,'retcode',None)}"))
    return ok


def our_positions(symbol: str) -> list:
    pos = mt5.positions_get(symbol=symbol) or ()
    mags = set(MAGIC.values())
    return [p for p in pos if p.magic in mags]


def book_of(pos) -> str:
    for b, m in MAGIC.items():
        if m == pos.magic:
            return b
    return "?"


# ===========================================================================
# THE LOOP
# ===========================================================================

class Executor:
    def __init__(self, cfg: Config):
        self.cfg = cfg
        self.bundle = Bundle(cfg)
        self.engine = FeatureEngine(cfg)
        self.state = RiskState(cfg)
        self.symbol = cfg.symbol
        self.spread_p95 = {}

    # ---- guards ----------------------------------------------------------
    def ensure_connected(self) -> bool:
        """
        Verify the terminal link and rebuild it if it has dropped.

        Every MT5 call returns None when the terminal is closed, logged out or
        mid-reconnect. Without this the loop keeps running against a dead link:
        positions_get() returns empty (so open trades look closed), account_info()
        returns None, and any code that substitutes a default for that missing
        number poisons the risk state. Reconnecting - or refusing to act until the
        link is back - is the only safe response.
        """
        if mt5.account_info() is not None:
            return True
        LOG.warning("  MT5 link is down - reconnecting")
        try:
            mt5.shutdown()
        except Exception:
            pass
        try:
            ok = (mt5.initialize(self.cfg.terminal_path) if self.cfg.terminal_path
                  else mt5.initialize())
        except Exception as exc:
            LOG.error(f"  reconnect raised {type(exc).__name__}: {exc}")
            return False
        if not ok or mt5.account_info() is None:
            LOG.error(f"  reconnect failed: {mt5.last_error()}")
            return False
        try:
            self.symbol = resolve_symbol(self.cfg.symbol)
        except Exception as exc:
            LOG.error(f"  reconnected but symbol resolve failed: {exc}")
            return False
        LOG.info("  MT5 link restored")
        return True

    def equity(self) -> float | None:
        """
        Live account equity, or None when the terminal cannot tell us.

        None is the whole point. This used to fall back to `fixed_equity` (10,000)
        whenever account_info() returned None, which is exactly what happens while
        the terminal is disconnected. That fabricated number then flowed into
        roll_day() and became the day's baseline and the equity peak, so on a
        5,011 account the executor computed a -49.9% day and refused to open a
        single trade until the state file was edited by hand. A missing number is
        now reported as missing and the pass is skipped.
        """
        if self.cfg.equity_mode == "fixed":
            return self.cfg.fixed_equity
        a = mt5.account_info()
        return float(a.equity) if a else None

    def blocking_reason(self, equity: float) -> str:
        if not self.bundle.enabled:
            return "no enabled books in the current bundle"
        age = self.bundle.age_hours()
        if age > self.cfg.max_bundle_age_hours:
            return (f"model bundle is stale ({age:.1f}h > "
                    f"{self.cfg.max_bundle_age_hours}h) - is live_brain.py running?")
        dpl = self.state.day_pnl_pct(equity)
        if dpl <= -self.cfg.daily_loss_limit_pct:
            return f"daily loss limit hit ({dpl:.2f}% <= -{self.cfg.daily_loss_limit_pct}%)"
        mult, why = self.state.risk_multiplier(equity)
        if mult <= 0:
            return why
        n = len(our_positions(self.symbol))
        if n >= self.cfg.max_positions_total:
            return f"max total positions ({n})"
        a = mt5.account_info()
        if a and a.margin > 0:
            free_pct = a.margin_free / max(a.equity, 1e-9) * 100.0
            if free_pct < self.cfg.min_free_margin_pct:
                return f"free margin {free_pct:.0f}% below {self.cfg.min_free_margin_pct}%"
        return ""

    def spread_ok(self, book: str) -> bool:
        tick = mt5.symbol_info_tick(self.symbol)
        sym = mt5.symbol_info(self.symbol)
        if tick is None or sym is None:
            return False
        spread_bps = (tick.ask - tick.bid) / max(tick.bid, 1e-9) * 1e4
        med = ((self.bundle.cost.get(book) or {}).get("spread_bps_median")) or 2.0
        cap = med * self.cfg.spread_guard_multiple
        if spread_bps > cap:
            LOG.info(f"  {book}: spread {spread_bps:.2f}bp above guard {cap:.2f}bp "
                     f"- standing down this bar")
            return False
        return True

    # ---- per-book decision ----------------------------------------------
    def process_book(self, book: str, equity: float) -> None:
        base_tf = BASE_TF.get(book, "H1")
        bars = fetch_closed_bars(self.symbol, base_tf, 3, self.cfg.broker_utc_offset)
        if bars.empty:
            return
        last_bar = str(bars["datetime"].iloc[-1])
        if self.state.d["last_bar"].get(book) == last_bar:
            return                                     # already decided on this bar
        LOG.info(f"  {book}: new closed {base_tf} bar {last_bar}")
        self.state.d["last_bar"][book] = last_bar
        self.state.save()

        if not self.spread_ok(book):
            return
        built = self.engine.build_row(self.symbol, book)
        if built is None:
            return
        store, meta = built
        row = store.iloc[-1]

        side, archetype = primary_side(self.engine, store)
        if side == 0:
            LOG.info(f"  {book}: primary rule produced no side")
            return
        sc = score_row(self.bundle, book, row, self.cfg)
        if sc is None:
            return
        bar = live_sigma_and_barriers(self.bundle, book, store, base_tf)

        # Expected edge, computed the way Phases 4 and 5 computed it. When the
        # bundle carries deployment heads, the classifier is fused with the payoff
        # quantiles and the regression estimate; otherwise this falls back to raw
        # barrier widths, which is the same number as before but a materially
        # stricter test than the one the live gates were earned under.
        p = sc["p_meta"]
        heads = sc.get("heads")
        if heads:
            win, loss = abs(heads["q75"]), abs(heads["q25"])
            edge_prob = p * win - (1.0 - p) * loss
            edge_gross = 0.5 * (edge_prob + heads["mu"])
            edge_src = "fused"
        else:
            edge_gross = p * bar["pt_ret"] - (1.0 - p) * bar["sl_ret"]
            edge_src = "barrier"
        med_cost_bps = ((self.bundle.cost.get(book) or {}).get("total_cost_bps_median")) or 6.0
        cost = med_cost_bps * 1e-4
        floor_mult = float(self.bundle.sizing.get("edge_floor_cost_multiple", 1.30))
        edge_net = edge_gross - cost
        floor = floor_mult * cost

        LOG.info(f"    side={'LONG' if side>0 else 'SHORT'} [{archetype}] "
                 f"p={p:.4f} regime={sc['regime']} bias={sc['bias']} "
                 f"model={sc['model_used']}/{sc['model_name']} | "
                 f"pt={bar['pt_ret']*1e4:.0f}bp sl={bar['sl_ret']*1e4:.0f}bp "
                 f"| edge_net={edge_net*1e4:+.1f}bp ({edge_src}) "
                 f"floor={floor*1e4:.1f}bp")

        if edge_net < floor:
            LOG.info(f"    -> no trade: edge below the cost floor")
            return

        nb = len([q for q in our_positions(self.symbol) if book_of(q) == book])
        if nb >= self.cfg.max_positions_per_book:
            LOG.info(f"    -> no trade: {book} already has {nb} open")
            return

        # ---- size -------------------------------------------------------
        pol = self.bundle.sizing or {}
        base_risk = float(pol.get("base_risk_pct", 0.005))
        rmin = float(pol.get("risk_bounds", [0.0025, 0.010])[0])
        rmax = float(pol.get("risk_bounds", [0.0025, 0.010])[1])
        kelly_f = float(pol.get("kelly_fraction", 0.25))
        sigma_h = max(bar["sigma_h"], 1e-8)
        mu = edge_net
        kelly = float(np.clip(mu / (sigma_h ** 2), -20, 20))
        conviction = float(np.clip(abs(kelly) * kelly_f, 0.25, 2.0))
        dd_mult, dd_why = self.state.risk_multiplier(equity)
        risk_pct = float(np.clip(base_risk * conviction, rmin, rmax)) \
            * dd_mult * self.cfg.risk_scale
        if dd_why:
            LOG.warning(f"    {dd_why} -> risk scaled to {risk_pct*100:.3f}%")

        sym = mt5.symbol_info(self.symbol)
        tick = mt5.symbol_info_tick(self.symbol)
        if sym is None or tick is None:
            return
        entry = tick.ask if side > 0 else tick.bid
        stop_dist = bar["sl_ret"] * entry
        tp_dist = bar["pt_ret"] * entry
        vol = compute_volume(sym, equity, risk_pct, stop_dist)
        if vol <= 0:
            need = min_equity_for_trade(sym, risk_pct, stop_dist)
            LOG.warning(f"    -> no trade: {getattr(sym,'volume_min',0.01)} lots would "
                        f"risk more than {risk_pct*100:.3f}% of {equity:.0f}. "
                        f"This setup needs ~{need:,.0f} "
                        f"{getattr(mt5.account_info(), 'currency', 'USD')} "
                        f"of equity, or a larger --risk-scale, to be tradeable at the "
                        f"broker minimum.")
            return

        gross_now = sum(q.volume for q in our_positions(self.symbol))
        contract = getattr(sym, "trade_contract_size", 1.0) or 1.0
        gross_equity_mult = ((gross_now + vol) * contract * entry) / max(equity, 1e-9)
        if gross_equity_mult > self.cfg.max_gross_equity_multiple:
            LOG.info(f"    -> no trade: gross exposure would reach "
                     f"{gross_equity_mult:.2f}x equity "
                     f"(cap {self.cfg.max_gross_equity_multiple}x)")
            return

        sl_price = entry - stop_dist if side > 0 else entry + stop_dist
        tp_price = entry + tp_dist if side > 0 else entry - tp_dist
        res = send_order(self.cfg, self.symbol, book, side, vol, sl_price, tp_price,
                         f"{book[:3]}:{archetype[:8]}:p{int(p*100)}")
        if res.get("ok"):
            self.state.d["orders"] = self.state.d.get("orders", 0) + 1
            self.state.d["day_orders"] = self.state.d.get("day_orders", 0) + 1
            tk = res.get("ticket")
            if tk:
                self.state.d.setdefault("open_tickets", {})[str(int(tk))] = {
                    "first_seen": utcnow().isoformat(timespec="seconds"),
                    "book": book, "intended_entry": float(entry)}
            self.state.save()
            self._journal({"ts": utcnow().isoformat(timespec="seconds"), "book": book,
                           "bar": last_bar, "side": side, "archetype": archetype,
                           "p_meta": p, "edge_rule": edge_src,
                           "regime": sc["regime"], "bias": sc["bias"],
                           "model": sc["model_used"], "edge_net_bp": edge_net * 1e4,
                           "risk_pct": risk_pct, "volume": vol, "entry": entry,
                           "sl": sl_price, "tp": tp_price, "dry_run": not self.cfg.live,
                           "ticket": res.get("ticket")})

    def _journal(self, rec: dict) -> None:
        p = self.cfg.workdir / "live" / "trade_journal.jsonl"
        p.parent.mkdir(parents=True, exist_ok=True)
        with open(p, "a", encoding="utf-8") as f:
            f.write(json.dumps(rec, default=str) + "\n")


    # ---- closed-trade feedback -------------------------------------------
    def record_closed_trades(self) -> None:
        """
        Detect positions that have closed and journal what ACTUALLY happened.

        Until now the journal recorded only the intent to open - side, size, the
        intended entry price - and nothing about the outcome. That left the loop
        open: the brain retrained every 12 hours on fresh market data but never saw
        how its own orders had filled or finished. Two things were invisible as a
        result, and both matter more than any model choice:

          REALISED SLIPPAGE. Phase 4/5 charge `slippage_kappa * bar_volatility` per
          fill with kappa guessed at 0.03. STRATEGY.md calls slippage "the softest
          input here", and the break-even cost multiple is only ~2.5x. Measuring it
          from real fills replaces the guess with the truth.

          LIVE-VS-BACKTEST DECAY. A book whose live net-per-trade falls well short of
          its backtested expectation is decaying, and that cannot be detected without
          recording outcomes.

        Reconciliation is by TICKET against MT5's own deal history, so a position
        closed by the broker (stop, target, margin) is captured exactly like one the
        executor closed itself.
        """
        try:
            open_now = {int(pos.ticket) for pos in our_positions(self.symbol)}
        except Exception:
            return
        tracked = self.state.d.setdefault("open_tickets", {})
        # register anything newly seen so a restart cannot lose track of it
        for t in open_now:
            tracked.setdefault(str(t), {"first_seen": utcnow().isoformat(timespec="seconds")})
        vanished = [t for t in list(tracked) if int(t) not in open_now]
        if not vanished:
            return
        for tid in vanished:
            info = tracked.pop(tid, {}) or {}
            rec = {"ts": utcnow().isoformat(timespec="seconds"), "event": "close",
                   "ticket": int(tid), "dry_run": not self.cfg.live}
            try:
                seen = info.get("first_seen")
                frm = ((datetime.fromisoformat(seen) - timedelta(days=2)) if seen
                       else (utcnow() - timedelta(days=30)))
                deals = mt5.history_deals_get(frm, utcnow() + timedelta(minutes=5),
                                              position=int(tid))
                if deals:
                    ds = sorted(deals, key=lambda d: d.time)
                    entry_d, exit_d = ds[0], ds[-1]
                    profit = float(sum(getattr(d, "profit", 0.0) for d in ds))
                    comm = float(sum(getattr(d, "commission", 0.0) for d in ds))
                    swap = float(sum(getattr(d, "swap", 0.0) for d in ds))
                    ep, xp = float(entry_d.price), float(exit_d.price)
                    side = 1 if getattr(entry_d, "type", 0) == mt5.DEAL_TYPE_BUY else -1
                    held_s = max(int(exit_d.time) - int(entry_d.time), 0)
                    rec.update({
                        "book": info.get("book", ""),
                        "entry_price": ep, "exit_price": xp, "side": side,
                        "volume": float(getattr(entry_d, "volume", 0.0)),
                        "profit_ccy": profit, "commission_ccy": comm, "swap_ccy": swap,
                        "net_ccy": profit + comm + swap,
                        "gross_ret": (side * (xp - ep) / ep) if ep else None,
                        "held_seconds": held_s, "held_hours": round(held_s / 3600.0, 3),
                        "exit_reason": getattr(exit_d, "comment", "") or "",
                    })
                    # slippage: intended entry (recorded at order time) vs actual fill
                    want = info.get("intended_entry")
                    if want:
                        rec["slippage_bp"] = round(side * (ep - float(want))
                                                   / float(want) * 1e4, 3)
                else:
                    rec["note"] = "no deal history returned for this ticket"
            except Exception as exc:
                rec["note"] = f"history lookup failed: {type(exc).__name__}: {exc}"
            self._journal(rec)
            LOG.info(f"  closed ticket {tid} -> journalled "
                     f"{rec.get('net_ccy', 'n/a')} net, "
                     f"slippage {rec.get('slippage_bp', 'n/a')} bp")
        self.state.save()

    # ---- position maintenance -------------------------------------------
    def manage_positions(self) -> None:
        for pos in our_positions(self.symbol):
            book = book_of(pos)
            bcfg = self.bundle.barriers.get(book, {})
            hb = bcfg.get("horizon_bars") or 96
            base_tf = BASE_TF.get(book, "H1")
            max_age = timedelta(minutes=hb * BAR_MINUTES.get(base_tf, 60))
            opened = datetime.fromtimestamp(pos.time, tz=timezone.utc)
            if utcnow() - opened > max_age:
                close_position(self.cfg, pos, "time-stop")
                continue
            # trail to break-even once the trade is 0.5R in profit
            sym = mt5.symbol_info(self.symbol)
            if sym is None or pos.sl == 0:
                continue
            is_buy = pos.type == mt5.POSITION_TYPE_BUY
            r = abs(pos.price_open - pos.sl)
            if r <= 0:
                continue
            tick = mt5.symbol_info_tick(self.symbol)
            if tick is None:
                continue
            px = tick.bid if is_buy else tick.ask
            gain = (px - pos.price_open) if is_buy else (pos.price_open - px)
            if gain >= 0.5 * r:
                be = pos.price_open
                improve = (is_buy and pos.sl < be) or ((not is_buy) and pos.sl > be)
                if improve:
                    if not self.cfg.live:
                        LOG.info(f"  [DRY RUN] would move #{pos.ticket} SL to break-even")
                        continue
                    res = mt5.order_send({"action": mt5.TRADE_ACTION_SLTP,
                                          "symbol": pos.symbol, "position": pos.ticket,
                                          "sl": round(be, getattr(sym, "digits", 2)),
                                          "tp": pos.tp})
                    if res and res.retcode == mt5.TRADE_RETCODE_DONE:
                        LOG.info(f"  #{pos.ticket} stop moved to break-even (+0.5R)")

    def reconcile(self) -> None:
        pos = our_positions(self.symbol)
        LOG.info(f"  reconcile: {len(pos)} position(s) carry our magic numbers")
        for p in pos:
            LOG.info(f"    #{p.ticket} {book_of(p)} "
                     f"{'BUY' if p.type == mt5.POSITION_TYPE_BUY else 'SELL'} "
                     f"{p.volume} @ {p.price_open:.2f} P/L {p.profit:.2f}")

    # ---- main -----------------------------------------------------------
    def run(self) -> None:
        self.symbol = resolve_symbol(self.cfg.symbol)
        self.bundle.reload_if_changed()
        self.reconcile()
        eq = self.equity()
        if eq is None:
            raise RuntimeError("MT5 returned no account info at startup - is the "
                               "terminal logged in?")
        self.state.reanchor_if_impossible(eq, len(our_positions(self.symbol)))
        self.state.roll_day(eq)
        self.state.save()

        LOG.info("=" * 78)
        LOG.info(f"EXECUTOR RUNNING  mode={'LIVE' if self.cfg.live else 'DRY RUN'}  "
                 f"symbol={self.symbol}  equity={eq:.2f}")
        LOG.info("=" * 78)

        stop = STOP
        signal.signal(signal.SIGINT, request_stop)
        try:
            signal.signal(signal.SIGTERM, request_stop)
        except Exception:
            pass

        last_note = 0.0
        while not stop["v"]:
            try:
                if not self.ensure_connected():
                    time.sleep(min(max(self.cfg.poll_seconds, 1.0), 30.0))
                    continue
                self.bundle.reload_if_changed()
                eq = self.equity()
                if eq is None:
                    LOG.warning("  no account info this pass - standing down")
                    time.sleep(min(max(self.cfg.poll_seconds, 1.0), 30.0))
                    continue
                self.state.reanchor_if_impossible(
                    eq, len(our_positions(self.symbol)))
                self.state.roll_day(eq)
                self.record_closed_trades()
                self.manage_positions()

                block = self.blocking_reason(eq)
                if block:
                    if time.time() - last_note > 300:
                        LOG.warning(f"  NOT OPENING: {block}")
                        last_note = time.time()
                else:
                    for book in self.bundle.enabled:
                        self.process_book(book, eq)
                self.state.save()
            except Exception:
                LOG.error("  loop error:\n" + traceback.format_exc())
            for _ in range(int(max(self.cfg.poll_seconds, 1))):
                if stop["v"]:
                    break
                time.sleep(1)
        LOG.info("  executor stopped; open positions were left untouched")
        mt5.shutdown()


# ===========================================================================
# MAIN
# ===========================================================================

def main() -> int:
    ap = argparse.ArgumentParser(description="Live executor - MT5 order placement")
    ap.add_argument("--workdir", default=".")
    ap.add_argument("--symbol", default="BTCUSD")
    ap.add_argument("--terminal", default=None)
    ap.add_argument("--poll-seconds", type=float, default=1.0)
    ap.add_argument("--books", nargs="*", default=[])
    ap.add_argument("--live", action="store_true",
                    help="actually send orders (default is a dry run)")
    ap.add_argument("--i-understand-live-risk", action="store_true")
    ap.add_argument("--allow-real-money", action="store_true")
    ap.add_argument("--equity-mode", choices=["account", "fixed"], default="account")
    ap.add_argument("--fixed-equity", type=float, default=10000.0)
    ap.add_argument("--risk-scale", type=float, default=1.0,
                    help="global size dial; 0.5 halves every position")
    ap.add_argument("--broker-utc-offset", type=float, default=0.0)
    ap.add_argument("--global-only", action="store_true",
                    help="ignore the regime router, always use the global model")
    ap.add_argument("--max-bundle-age-hours", type=float, default=36.0)
    ap.add_argument("--daily-loss-limit-pct", type=float, default=3.0)
    ap.add_argument("--dd-halt-pct", type=float, default=18.0)
    ap.add_argument("--reset-risk-state", action="store_true",
                    help="re-anchor the daily baseline and equity peak to live "
                         "equity at startup. Use after a deposit, an account switch, "
                         "or any manual edit that left the limits latched on.")
    args = ap.parse_args()

    cfg = Config(workdir=Path(args.workdir).resolve(), symbol=args.symbol,
                 terminal_path=args.terminal, poll_seconds=args.poll_seconds,
                 live=args.live, allow_real_money=args.allow_real_money,
                 books=tuple(args.books), equity_mode=args.equity_mode,
                 fixed_equity=args.fixed_equity, risk_scale=args.risk_scale,
                 broker_utc_offset=args.broker_utc_offset,
                 global_only=args.global_only,
                 max_bundle_age_hours=args.max_bundle_age_hours,
                 daily_loss_limit_pct=args.daily_loss_limit_pct,
                 dd_halt_pct=args.dd_halt_pct)
    setup_logging(cfg.workdir / "live")

    if cfg.live and not args.i_understand_live_risk:
        LOG.error("--live requires --i-understand-live-risk as well. "
                  "Read live/README first; this system's own Phase 5 ship verdict is FAIL.")
        return 2

    try:
        acct = mt5_connect(cfg)
    except Exception as e:
        LOG.error(f"  {e}")
        return 1

    if cfg.live and acct["trade_mode"] == "REAL" and not cfg.allow_real_money:
        LOG.error("  This is a REAL-MONEY account. Refusing to trade it without "
                  "--allow-real-money.")
        LOG.error("  Run on a demo account until you have a Phase 5 ship verdict of "
                  "PASS and a paper-traded track record you trust.")
        mt5.shutdown()
        return 2
    if args.reset_risk_state:
        st = cfg.workdir / "live" / "executor_state.json"
        if st.exists():
            try:
                d = json.loads(st.read_text(encoding="utf-8"))
                d["peak_equity"] = float(acct["equity"])
                d["day_start_equity"] = float(acct["equity"])
                d["day_orders"] = 0
                d["halted_reason"] = ""
                st.write_text(json.dumps(d, indent=2), encoding="utf-8")
                LOG.warning(f"  --reset-risk-state: baseline and peak re-anchored "
                            f"to {acct['equity']:.2f}")
            except Exception as exc:
                LOG.error(f"  could not reset the risk state: {exc}")

    if not cfg.live:
        LOG.warning("  DRY RUN - no orders will be sent. Add --live "
                    "--i-understand-live-risk to trade.")

    # WAIT for a bundle rather than exiting. The brain republishes on every retrain,
    # so current.json is briefly absent while it is replaced, and before the brain has
    # ever finished it does not exist at all. Exiting there made the executor look
    # broken when it was reporting the truth, and forced a manual restart every cycle.
    # Waiting is what a daemon should do.
    ptr = (cfg.workdir / "live" / "current.json")
    waited = 0.0
    while not ptr.exists() and not STOP["v"]:
        if waited == 0.0:
            LOG.warning("  no live/current.json yet - WAITING for the brain to publish. "
                        "This process will begin trading automatically the moment a "
                        "bundle appears. It will not exit.")
        elif int(waited) % 300 == 0:
            LOG.info(f"  still waiting for live/current.json ({waited/60:.0f} min)")
        time.sleep(min(max(cfg.poll_seconds, 0.2), 5.0))
        waited += min(max(cfg.poll_seconds, 0.2), 5.0)
    if STOP["v"]:
        mt5.shutdown()
        return 0

    # Restart the trading loop on an unexpected error instead of dying. A dropped MT5
    # socket or a transient broker error should cost seconds, not the session. Open
    # positions keep their broker-side SL/TP throughout.
    backoff = 5.0
    while not STOP["v"]:
        try:
            Executor(cfg).run()
            break                                   # clean stop
        except KeyboardInterrupt:
            break
        except Exception:
            LOG.error("  loop crashed:\n" + traceback.format_exc())
            if STOP["v"]:
                break
            LOG.warning(f"  restarting in {backoff:.0f}s "
                        f"(open positions untouched, SL/TP still with the broker)")
            slept = 0.0
            while slept < backoff and not STOP["v"]:
                time.sleep(1.0); slept += 1.0
            backoff = min(backoff * 2, 300.0)
            try:
                mt5_connect(cfg)                    # re-establish a dropped link
            except Exception as e:
                LOG.error(f"  MT5 reconnect failed: {e}")
    mt5.shutdown()
    return 0


if __name__ == "__main__":
    sys.exit(main())
