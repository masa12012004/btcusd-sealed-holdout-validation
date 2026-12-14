# BTCUSD Quant Strategy — 7-Phase Research Pipeline

A reproducible, leakage-aware research pipeline that tests **whether a tradeable
edge exists** in BTCUSD OHLCV — it is *not* a profit machine and will tell you
plainly when there is no edge. Seven phases, seven Python files, each writing its
results to its own folder in `{csv, json, md, png}` only.

> Timeframe chosen: **1h BTCUSD**, ~3 years. Change with `--interval` in Phase 1
> (everything downstream follows the file it produces).

## Pipeline

| Phase | File | Folder | What it does |
|---|---|---|---|
| 1 | `phase1_data.py` | `phase1_data/` | Fetch OHLCV (Binance, stdlib) + data-quality audit |
| 2 | `phase2_features.py` | `phase2_features/` | Leakage-safe features + EDA (ADF/KPSS, ACF, tails) |
| 3 | `phase3_targets.py` | `phase3_targets/` | Triple-barrier + directional labels; 80/20 → B1–B8, H1–H4 (H4 sealed); purge+embargo |
| 4 | `phase4_baseline.py` | `phase4_baseline/` | Rule baselines + **execution-aware backtest engine** (imported by 5–7) |
| 5 | `phase5_models.py` | `phase5_models/` | Model tournament (logreg / GBM / MLP) + activation comparison + calibration |
| 6 | `phase6_walkforward.py` | `phase6_walkforward/` | Walk-forward (expanding vs rolling retrain) + regime filter, over H1–H3 |
| 7 | `phase7_report.py` | `phase7_report/` | Cost stress, block-bootstrap CIs, deflated Sharpe, **single sealed-H4 eval**, final report |

## Install

```bash
pip install numpy pandas scikit-learn scipy matplotlib
# optional (auto-used if present): statsmodels lightgbm xgboost
```
Phase 1 needs no third-party package (stdlib HTTP). Everything else uses the core
scientific stack; LightGBM/XGBoost/statsmodels are optional and the code falls back
gracefully (sklearn HistGradientBoosting, a DF-regression ADF fallback).

## Run (in order, from this folder)

```bash
python phase1_data.py --interval 1h --start 2022-10-01   # real data from Binance
python phase2_features.py
python phase3_targets.py            # --horizon 24 --k_tp 2 --k_sl 1  (1:2 plan)
python phase4_baseline.py
python phase5_models.py             # --target y_tb_bin | y_dir
python phase6_walkforward.py        # --retrain_every 168
python phase7_report.py
```

Offline smoke test (no network, synthetic series — clearly flagged, for pipeline
validation only): `python phase1_data.py --synthetic` then run 2→7.
Load your own CSV instead: `python phase1_data.py --csv path/to/ohlcv.csv`.

## Design guarantees (and honest limits)

- **No look-ahead**: decide at bar close *t*, fill at *t+1* open; features are
  backward-looking; triple-barrier scans forward highs/lows only.
- **Same-bar TP & SL → stop** (worst case), never the favourable outcome.
- **Purge + embargo** around every train/val boundary (label overlap = H bars).
- **H4 is sealed**: touched once, in Phase 7, never used to choose anything.
- **Costs always on** (fee + slippage on entry and exit); stress-tested to 5×.
- **Multiplicity accounted for** via deflated Sharpe + block-bootstrap CIs.
- Not modelled / not fabricated: funding, order-book depth, exchange-wide volume.
  `volume` is venue tick volume, not total market volume.
- **MT5 note**: the spec references MetaTrader 5. This pipeline defaults to Binance
  (free, no broker account). To use MT5, replace Phase 1's fetch with the
  `MetaTrader5` package's `copy_rates_range` and keep the same CSV schema
  (`timestamp,open,high,low,close,volume,quote_volume,trades`).
- **India VDA tax**: do not assume any INR-settled BTC future is exempt from the
  30% VDA regime; obtain a written CA opinion before live trading.
- Live execution is **disabled by design**. This is research, not a trading bot.

A positive backtest is evidence, not proof. Trust the sealed-H4 number, the
bootstrap CI, and the deflated Sharpe over any in-sample curve.

## Concepts drawn from the attached compendiums
Stationarity (ADF/KPSS), heavy-tailed return distributions, block bootstrap for
dependent series, backtest multiplicity / deflated Sharpe, Markov/regime states,
CLT-based intervals, GBM/Itô log-return dynamics, and fixed-fraction (risk-to-stop)
sizing — each used only where it answers a concrete question.
