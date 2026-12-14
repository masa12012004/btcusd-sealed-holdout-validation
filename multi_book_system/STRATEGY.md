# BTCUSD Multi-Horizon Quantitative Trading System

**Instrument:** BTCUSD only · **Books:** Swing + Intraday · **Sides:** Long + Short
**Data source:** MetaTrader 5 export (`input_files/`) · **Pipeline:** 5 phases
**Version:** 2.2 · **Status:** Phase 5 run THREE times · the window is too short to answer the question · do not fund

---

## 0. Reading this document first

One thing must be said plainly at the top, because everything below depends on it.

No trading pipeline can be *guaranteed* profitable in advance. Anyone who tells you
otherwise is either selling something or has fooled themselves with a backtest. What
a serious pipeline *can* do is maximise the probability that measured edge survives
out-of-sample, and — just as importantly — **detect quickly and honestly when it does
not**. A backtest that shows 400% CAGR is not evidence of anything; it is usually
evidence of leakage.

So this system is built around a single principle:

> **Every design decision is chosen to make it harder to fool ourselves.**

That is why you will find purged/embargoed cross-validation, a sealed holdout vault,
deflated Sharpe ratios, combinatorial CV, a leakage audit built into Phase 1, and
explicit kill criteria. The machine learning is advanced *because the problem is hard*,
not because complexity is impressive. A gradient-boosted tree on leaked features will
"beat" a Transformer on clean features every single time — and lose every dollar.

With that said: the edges we are hunting are real, documented, and persistent in
crypto markets. Volatility is forecastable. Regimes persist. Cross-timeframe alignment
conditions directional payoff asymmetry. The job is to extract those carefully, size
them correctly, and pay honest costs.

*(This paragraph originally also claimed "liquidation cascades mean-revert". Phase 2
measured it on eight years of BTCUSD and found the opposite at t = −2.98. The claim is
struck rather than quietly edited — see §5.9. The point of writing hypotheses down before
testing them is that some of them turn out to be wrong, and this one did.)*

---

## 1. Mandate and hard constraints

| Item | Specification |
|---|---|
| Universe | BTCUSD (MT5 CFD/spot), nothing else |
| Direction | Long and short, structurally symmetric |
| Books | **Swing** (H4 base, hold 8h–10d) and **Intraday** (M15 base, hold 30m–24h) |
| Trade frequency | **≥ 15 executed trades per week combined**, of which ≥ 10 intraday and ≥ 3 swing |
| Side balance | Long share of trades within 35–65% measured over any rolling quarter |
| Risk per trade | 0.25%–1.0% of equity, volatility-scaled, hard cap 1.0% |
| Portfolio vol target | 15% annualised realised, with hard leverage cap |
| Max drawdown budget | 18% peak-to-trough; soft de-risking trigger at 10% |
| Costs modelled | Broker spread (from MT5 `spread` column), slippage model, commission, overnight/weekend financing |
| Data hygiene | Zero look-ahead. Every feature timestamped by *availability*, not by bar time |

**Weekly profitability is a goal, not a constraint.** Targeting "profitable every week"
as a hard constraint produces a strategy that sells tail risk — it looks perfect until
it detonates. Instead we target a high *weekly win rate* (≥ 60%) with bounded weekly
loss, which is the achievable version of the same intent.

---

## 2. The market model

We model BTCUSD log-price \(X_t = \log S_t\) as a **regime-switching stochastic-volatility
jump-diffusion**:

$$
dX_t = \left(\mu(Z_t) - \tfrac{1}{2}\sigma_t^2 - \lambda(Z_t)\kappa\right)dt
      + \sigma_t\,dW_t^{(1)} + d\!\left(\sum_{i=1}^{N_t} Y_i\right)
$$

$$
d\sigma_t^2 = \theta(Z_t)\left(\bar{v}(Z_t) - \sigma_t^2\right)dt
             + \xi\,\sigma_t\,dW_t^{(2)}, \qquad
d\langle W^{(1)},W^{(2)}\rangle_t = \rho\,dt
$$

where

- \(Z_t \in \{1,\dots,K\}\) is a latent **regime** (hidden Markov chain, \(K \approx 4\text{–}6\)),
- \(N_t\) is a Poisson process with regime-dependent intensity \(\lambda(Z_t)\) — the
  liquidation-cascade / news-shock component,
- \(Y_i\) are jump sizes, empirically asymmetric and heavy-tailed (fitted as a
  double-exponential / Kou mixture),
- \(\rho < 0\) captures the leverage effect (vol rises harder on down moves).

We never claim this SDE *is* the market. It is a **scaffold that tells us what to
measure**: drift by regime, mean-reverting variance, jump intensity and asymmetry,
leverage correlation. Every feature family in Phase 1 estimates one of these objects.

### 2.1 Edge hypotheses (each is testable and each will be tested)

| # | Hypothesis | Mathematical object | Where tested |
|---|---|---|---|
| **H1** | Volatility is strongly forecastable at all horizons | \(\sigma_t\) persistence, HAR-RV structure, vol-of-vol | Phase 3 vol head |
| **H2** | Drift sign is regime-conditional, not unconditional | \(\mu(Z_t)\), Hurst exponent \(H\), variance ratio | Phase 2 + 3 |
| **H3** | ~~Jump events are followed by short-horizon reversal~~ **REJECTED** (t = −2.98, §5.9). Restated: jumps are followed by short-horizon **continuation** | Bipower variation, Lee–Mykland statistic | Phase 2 ✗ → Phase 3 re-test |
| **H4** | Cross-timeframe alignment conditions directional payoff | MTF alignment tensor, absorption ratio | Phase 1 + 4 |
| **H5** | Order-flow/liquidity imbalance predicts 15m–4h direction | Kyle's \(\lambda\), Roll spread, Amihud, VPIN proxy | Phase 3 |
| **H6** | Session and time-of-week structure modulate all of the above | Fourier time encodings, session dummies | Phase 3 |

**Status after Phase 2: H4 confirmed (t = +4.15), H3 rejected as written.**
If H1 and H4 fail, the system does not ship. H1 is the load-bearing hypothesis: even
with a coin-flip on direction, an accurate \(\sigma_t\) forecast produces positive
expectancy through position sizing and barrier placement alone.

---

## 3. Pipeline architecture — 5 phases

```
input_files/                      (produced by fetch_btcusd_mt5.py — not a phase)
  BTCUSD_W1.csv  BTCUSD_D1.csv  BTCUSD_H4.csv  BTCUSD_H1.csv
  BTCUSD_M15.csv BTCUSD_M5.csv  BTCUSD_M1.csv
        │
        ▼
 ┌───────────────────────────────────────────────────────────────────────┐
 │ PHASE 1 · Data Foundation & Feature Foundry      → results_phase1/    │
 │  clean · validate · leak-safe MTF alignment · 649/415 features built  │
 └───────────────────────────────────────────────────────────────────────┘
        │  feature_store_intraday.parquet, feature_store_swing.parquet
        ▼
 ┌───────────────────────────────────────────────────────────────────────┐
 │ PHASE 2 · Labeling, Regimes & Sample Weighting   → results_phase2/    │
 │  triple-barrier · meta-labels · HMM regimes · CUSUM events · weights  │
 └───────────────────────────────────────────────────────────────────────┘
        │  events_{book}.parquet, regimes_{book}.parquet, cv_folds, cpcv_paths
        ▼
 ┌───────────────────────────────────────────────────────────────────────┐
 │ PHASE 3 · Model Zoo — ML + DL                    → results_phase3/    │
 │  GBDT · TCN · GRU-Attn · Transformer · TPE tuning · router · conformal│
 └───────────────────────────────────────────────────────────────────────┘
        │  predictions_{book}.parquet, model_router_{book}.json, tuning_trials
        ▼
 ┌───────────────────────────────────────────────────────────────────────┐
 │ PHASE 4 · Signal Fusion, Risk & Trade Construction→ results_phase4/   │
 │  edge fusion · Kelly/CVaR sizing · barriers · frequency controller    │
 └───────────────────────────────────────────────────────────────────────┘
        │  trades_proposed.parquet, sizing_policy.json
        ▼
 ┌───────────────────────────────────────────────────────────────────────┐
 │ PHASE 5 · Event-Driven Backtest & Walk-Forward    → results_phase5/   │
 │  realistic fills · walk-forward · block bootstrap · DSR · stress      │
 └───────────────────────────────────────────────────────────────────────┘
```

Each phase is one Python file. Each writes **only** to its own `results_phase{n}/`
folder and reads only from `input_files/` and prior phases' folders. No phase mutates
another phase's output. This makes every stage independently re-runnable and auditable.

---

## 4. Phase 1 — Data Foundation & Feature Foundry

**File:** `phase1_data_foundation.py` → `results_phase1/`

### 4.1 Purpose

Turn seven raw CSVs into two rigorously clean, leak-free, richly featurised panels —
one per book — plus a data-quality dossier that tells us whether the data is even fit
to model. Most quant projects die here and never know it.

### 4.2 Ingestion and validation

1. **Schema and type validation** on each timeframe.
2. **Monotonicity and duplicate repair** — duplicate bar timestamps dropped (keep last),
   strict ascending order enforced.
3. **OHLC coherence repair** — enforce \(H \ge \max(O,C,L)\), \(L \le \min(O,C,H)\),
   all prices \(> 0\); violations counted and reported, not silently fixed.
4. **Gap census** — expected bar grid vs. actual, per timeframe. Crypto trades 24/7 but
   MT5 brokers still impose a weekend maintenance window; we measure it rather than
   assume it.
5. **Cross-timeframe consistency audit** — resample M15 → H1, H1 → H4, H4 → D1 and
   compare against the broker's own bars. Relative error above tolerance is a red flag
   for corrupt history and is reported per timeframe.
6. **Outlier / bad-tick detection** — Hampel filter on log returns (median + MAD).
   Bars are **flagged, never deleted**: in crypto a 12σ move is frequently real, and
   deleting real jumps is precisely how a backtest learns to be delusional.
7. **Timezone normalisation** — MT5 returns broker server time. A configurable offset
   maps to UTC, and the applied offset is recorded in the report.

### 4.3 The anti-leakage contract (the most important section in this document)

An MT5 bar timestamped \(t\) is the bar that **opens** at \(t\) and **closes** at
\(t + \Delta\). Any statistic computed from that bar is therefore unknown until
\(t + \Delta\).

Phase 1 attaches to every row an explicit availability stamp:

$$
\texttt{available\_at} = t + \Delta_{\text{tf}}
$$

The base grid carries `decision_time = t + Δ_base`. Higher timeframes are merged with
a backward as-of join on

$$
\texttt{available\_at}^{(\mathrm{HTF})} \;\le\; \texttt{decision\_time}^{(\mathrm{base})}
$$

so a daily feature is never visible to a 15-minute bar that closed before the daily bar
did. The script runs an automated **leakage audit** that asserts this inequality on
every merged column and fails loudly if violated.

Additionally: **every rolling filter is causal.** Centred smoothers (standard
Savitzky–Golay, centred moving averages) are banned. Where we need polynomial
derivatives we use an **endpoint-evaluated causal Savitzky–Golay**, whose coefficients
are derived from the pseudo-inverse of the Vandermonde matrix evaluated at the last
point of the window rather than the middle.

### 4.4 Feature foundry — six families, ~230 features

Every feature is computed per timeframe, then aligned. Notation: \(r_t\) log return,
\(W\) rolling window.

#### (a) Stochastic-process estimators

| Feature | Formula / method | Estimates |
|---|---|---|
| Realised variance | \(RV = \sum r_i^2\) | \(\int \sigma^2\) + jumps |
| Bipower variation | \(BV = \frac{\pi}{2}\sum |r_i||r_{i-1}|\) | continuous \(\int\sigma^2\) |
| Jump ratio | \(JR = \max\!\left(0, \frac{RV-BV}{RV}\right)\) | jump contribution |
| Lee–Mykland stat | \(\mathcal{L}_i = r_i / \hat\sigma_i\), \(\hat\sigma\) from local BV | jump detection |
| Parkinson vol | \(\frac{1}{4\ln 2}\overline{(\ln H/L)^2}\) | range vol |
| Garman–Klass | \(\frac12(\ln H/L)^2 - (2\ln2-1)(\ln C/O)^2\) | efficient vol |
| Rogers–Satchell | \(\ln\frac{H}{C}\ln\frac{H}{O} + \ln\frac{L}{C}\ln\frac{L}{O}\) | drift-robust vol |
| Yang–Zhang | overnight + open-to-close + RS mixture | best-in-class vol |
| Vol-of-vol | \(\mathrm{std}(\log \sigma_t)\) | \(\xi\) in the SDE |
| Vol term structure | \(\sigma_{W_{\text{short}}}/\sigma_{W_{\text{long}}}\) | vol mean reversion |
| Leverage correlation | \(\mathrm{corr}(r_t, \Delta\sigma_t)\) | \(\rho\) |
| Hurst exponent | aggregated-variance: \(\mathrm{Var}(r^{(k)}) \propto k^{2H}\), OLS over scales | memory / trend-vs-revert |
| Variance ratio | \(VR(q)=\frac{\mathrm{Var}(r^{(q)})}{q\,\mathrm{Var}(r)}\) | random-walk deviation |
| OU half-life | AR(1): \(\Delta y = \beta y_{t-1}+\varepsilon\), \(t_{1/2} = -\ln2/\ln(1+\beta)\) | mean-reversion speed |
| Amihud illiquidity | \(|r_t| / V_t\) | price impact |

#### (b) Calculus / differential geometry of the price path

- **Causal Savitzky–Golay derivatives** of \(\log S\): velocity \(\dot{x}\),
  acceleration \(\ddot{x}\), and jerk, at multiple window scales.
- **Path curvature** \(\kappa = \ddot{x}\,(1+\dot{x}^2)^{-3/2}\) — distinguishes a
  turning trend from an accelerating one.
- **Vol gradient** \(d\sigma/dt\) and \(d^2\sigma/dt^2\) — vol expansion is the
  precondition for breakout trades and the contraindication for mean-reversion trades.
- **Fractional differentiation (FFD, López de Prado)** — weights
  \(w_k = -w_{k-1}\frac{d-k+1}{k}\), fixed-width window with threshold \(10^{-4}\).
  Finds the *minimum* \(d\) making the series ADF-stationary, preserving maximum memory.
  This is how we feed price level information to a model without feeding it a unit root.

#### (c) Linear algebra / state-space

- **Rolling PCA on the multi-horizon return matrix** → eigenvalues \(\lambda_1..\lambda_n\).
- **Absorption ratio** \(AR = \sum_{i=1}^{m}\lambda_i / \sum_{i=1}^{n}\lambda_i\) —
  a systemic-fragility measure; high AR precedes drawdowns.
- **Kalman filter local-level + local-slope model** — states \([\text{level},\text{slope}]\),
  innovation, innovation z-score, and Kalman gain as features. The innovation is a
  clean "surprise" signal, orthogonal to the trend estimate.
- **Spectral entropy** of the eigenvalue distribution → degrees of freedom in the move.

#### (d) Statistics and probability

- Rolling moments: mean, std, **skewness**, **excess kurtosis** of returns.
- **Drift t-statistic** \(t = \bar{r}\sqrt{n}/s\) — is the observed trend distinguishable
  from noise at all?
- **Permutation entropy** (Bandt–Pompe, order 3–4) — model-free complexity; low values
  mark structured, exploitable regimes.
- **Shannon entropy** of binned returns.
- **Ljung–Box Q** on rolling autocorrelations — serial dependence detector.
- **Return quantile position**, percentile rank of price within window.
- **Tail asymmetry**: \(q_{0.95} + q_{0.05}\), conditional expected shortfall both sides.

#### (e) Microstructure and liquidity

- **Roll effective spread** \(2\sqrt{-\mathrm{Cov}(\Delta p_t,\Delta p_{t-1})}\).
- **Kyle's \(\lambda\)** — rolling OLS of \(|r|\) on signed volume.
- **VPIN-style toxicity proxy** from bar-level volume buckets.
- **Money-flow imbalance** \(\frac{(C-L)-(H-C)}{H-L}\cdot V\) — where in the bar the
  close sits, volume-weighted. A crude but effective order-flow proxy from OHLCV.
- **Broker spread z-score** — from MT5's own `spread` column; a direct measure of
  execution cost regime and, secondarily, of stress.
- **Kaufman efficiency ratio** \(\frac{|P_t - P_{t-n}|}{\sum|\Delta P|}\) — trend purity.

#### (f) Temporal and session structure

- Fourier encodings \(\sin/\cos(2\pi h/24)\), \(\sin/\cos(2\pi d/7)\).
- Session dummies: Asia (00–08 UTC), Europe (07–16), US (13–22), overlap flags.
- Time since weekly open, distance to weekly close, weekend-adjacency flag.
- Month-end / quarter-end flags (CME BTC futures expiry effects).

#### (g) Cross-timeframe alignment tensor

Built after the merge. For each pair (base TF, higher TF):

- Trend-sign agreement \(s_{\text{tf}} = \mathrm{sign}(\text{EMA}_f - \text{EMA}_s)\).
- **Alignment score** \(A = \sum_{\text{tf}} w_{\text{tf}}\, s_{\text{tf}}\), with
  \(w\) increasing in timeframe. \(A \in [-1,1]\).
- Normalised distance of price to each HTF anchor
  \((C - \text{HTF ref})/\mathrm{ATR}_{\text{HTF}}\) — for D1 open, W1 open, HTF high/low.
- Position within HTF range \(\frac{C - L^{HTF}}{H^{HTF}-L^{HTF}}\).
- **Vol-regime concordance** — is short-TF vol elevated relative to long-TF vol?

H4 is the single hypothesis where the alignment tensor earns its keep: a long intraday
trade taken with \(A > 0.5\) should have materially different payoff distribution from
the same trade with \(A < -0.5\). Phase 3 will confirm or reject this.

### 4.5 Phase 1 outputs (`results_phase1/`)

| File | Contents |
|---|---|
| `feature_store_intraday.parquet` | M15 base grid + H1/H4/D1/W1 aligned context |
| `feature_store_swing.parquet` | H4 base grid + D1/W1 aligned context |
| `data_quality_report.json` | Machine-readable full QC dossier |
| `data_quality_report.md` | Human-readable summary |
| `feature_catalog.csv` | Every feature: family, timeframe, NaN%, ADF stat, description |
| `stationarity_report.csv` | ADF/KPSS per feature, chosen FFD order per price series |
| `leakage_audit.json` | Assertion results for the availability contract |
| `correlation_clusters.csv` | Hierarchically clustered feature correlation groups |
| `plots/` | Coverage, gaps, vol term structure, return QQ, feature heatmap |
| `phase1_run.log` | Full execution log |

### 4.6 Phase 1 acceptance gates

The phase **passes** only if all of these hold:

- [x] Leakage audit: 100% of merged HTF columns satisfy `available_at ≤ decision_time`
- [x] Cross-TF consistency: median relative OHLC error < 0.1% on all resample checks
- [x] Post-warmup NaN rate < 2% per feature store
- [x] Intraday store ≥ 50,000 rows; swing store ≥ 15,000 rows
- [x] ≥ 150 features surviving the near-zero-variance and duplicate filters
- [x] ≥ 60% of features ADF-stationary at 5% after prescribed transform
- [x] **No** feature with |correlation to next-bar return| > 0.30
- [x] Zero all-NaN feature columns *(gate added after the first run — see below)*

That second-to-last gate is deliberately inverted from intuition. **If Phase 1 finds a
feature that predicts the next bar with correlation 0.4, we have a bug, not an edge.**

### 4.7 Phase 1 — RESULTS (run 2026-08-15, live MT5 data)

**Gate verdict: PASS**, 30.5 s runtime.

| Store | Rows | Features | NaN % | Stationary | Max \|corr(next ret)\| | Span |
|---|---|---|---|---|---|---|
| intraday | 69,401 | 649 | 1.60 | 80.3% | **0.026** | 2024-08-15 → 2026-08-15 |
| swing | 15,417 | 415 | 1.78 | 84.6% | **0.061** | 2018-09-05 → 2026-08-15 |

Leakage audit: **0 violations across all six merges**, 100% context coverage.
Cross-timeframe consistency: exact (0.0 relative error) on M15→H1, H1→H4, H4→D1 — the
broker's history is internally coherent and not stitched.

**The forward-correlation probe is the most informative output of the whole phase.**
The top intraday correlations are `rv_8` (+0.026) and `bv_8` (+0.022) — volatility, not
direction — followed by `ret_5`, `ret_3`, `ret_2` at **−0.016, −0.016, −0.014**. That
negative sign is short-horizon mean reversion, and it is exactly the magnitude theory
predicts. On the swing book, `mfi_raw` (−0.061), `range_pos_6` (−0.049),
`dist_hi_6` (+0.050), `curvature_6` (−0.039) form a coherent *fade-the-extreme* cluster.

Two readings matter here. First, nothing is anywhere near 0.30 — there is no leakage.
Second, the signals that did surface are small, consistent with each other, and point at
the same economics (H3 reversal, H4 range structure) rather than being a random scatter.
That is what a clean, mildly informative dataset looks like. An IC of 0.03–0.06 sounds
like nothing; at 70,000 observations it is roughly 7–17 standard errors from zero, and
it is what the entire edge will be built out of.

**Broker calendar note.** H4 and D1 coverage came in at 88.4% and 87.0%. That is not
corruption — it is the broker's maintenance window (roughly one missing bar per week,
473 missing days over ten years). Phase 1 now profiles bars-per-weekday explicitly,
because "trades per week" and the vertical barrier are defined in calendar time while
the data is indexed in bar time, and conflating the two silently shortens every swing
horizon.

### 4.8 Phase 1 — DEFECTS FOUND AND FIXED

The first run passed every gate and still had three real defects. Two were only visible
in the detail files, which is precisely why they exist.

**1. Six Hurst columns were 100% NaN.** `rolling_hurst` filtered its fixed scale ladder
`(2,4,8,16,32)` by `scale*4 <= window`, which silently produced fewer than three usable
scales — and therefore an all-NaN column — for every window below ~130 bars. That killed
`hurst_24`, `H1_hurst_24`, `H4_hurst_30`, `D1_hurst_20`, `W1_hurst_13`, `W1_hurst_26`:
the entire short-horizon memory family, on both books. Scales are now derived *from* the
window (a geometric ladder capped so the largest scale still averages ≥12 blocks). The
cap matters — an earlier attempt at `window/4` biased H downward by 0.07 against
fractional Gaussian noise of known H, which the self-test caught.

**2. `spread_z_*` was up to 73% NaN.** Broker spread sits on a single integer value for
long stretches; rolling σ is then exactly 0 and `(x−μ)/σ` returns NaN. But a constant
window means the deviation from the mean is *zero*, not unknown. Replaced with a robust
z-score, plus a new `spread_rel_*` (value over rolling median). NaN on those columns fell
from 73% to 0.02%, and the store-wide NaN rate fell from 1.60% to 0.05%.

**3. Correlation clustering was failing silently.** It reported "300 clusters from 300
features" — every feature its own cluster, i.e. no clustering at all. An exception inside
the SciPy path was being swallowed and replaced with `np.arange`, which *looks* like a
result. Now: the distance matrix is sanitised, the exception is logged, the fallback is
real greedy clustering rather than a fake answer, and the cap was raised to cover all
features. It now finds 399 clusters among 653 intraday features — which is the number
Phase 3 needs, since clustered feature selection is how the substitution effect among
650 overlapping features gets controlled.

Also added: `feature_health_{book}.csv`, which classifies every column as usable or
degenerate (`all_nan`, `high_nan`, `zero_variance`, `near_constant`) so downstream phases
drop the same things deterministically instead of each inventing its own rule.

## 5. Phase 2 — Labeling, Regimes & Sample Weighting

**File:** `phase2_labeling_regimes.py` → `results_phase2/`

### 5.1 Event sampling

Fixed-interval sampling wastes capacity on nothing-happening bars. We use the
**symmetric CUSUM filter** on FFD-transformed price with a volatility-scaled threshold
\(h_t = c \cdot \sigma_t\), which fires an event only when cumulative drift exceeds a
noise-adjusted bound. Threshold \(c\) is calibrated so that the event rate supports
**≥ 15 candidate trades/week before filtering** (target ~60–90 events/week pre-filter,
since Phase 4 rejects the majority).

### 5.2 Triple-barrier labeling (López de Prado)

For each event at \(t_0\), with volatility estimate \(\sigma_{t_0}\):

- Upper barrier: \(P_{t_0}\exp(+\alpha_u \sigma_{t_0}\sqrt{h})\)
- Lower barrier: \(P_{t_0}\exp(-\alpha_l \sigma_{t_0}\sqrt{h})\)
- Vertical barrier: \(t_0 + h\) (intraday \(h\) = 24h, swing \(h\) = 10d)

Label = sign of whichever barrier is touched first. Barrier widths \(\alpha\) are
asymmetric and regime-dependent, and are re-optimised in Phase 4.

**Meta-labeling**: a primary model predicts side, and a *separate* secondary model
predicts whether to take the trade at all (binary: will the primary model's call be
correct?). This decomposition is far more sample-efficient than one three-class model
and is what makes precision tunable independently of recall — critical for hitting a
trade-count target without degrading edge.

### 5.3 Regime identification

- **Gaussian HMM** (\(K=4\text{–}6\)) on a compact observation vector: [return,
  realised vol, Hurst, jump ratio, absorption ratio]. Provides \(P(Z_t = k)\) — a soft
  regime posterior, used as a model feature and as a Phase 4 gate.
- **Jump-state classifier** from Lee–Mykland exceedances.
- **Change-point detection** (Bayesian online CPD / PELT) as an independent
  cross-check on HMM transitions.
- Regimes are fitted **only on training folds** and applied forward — a subtle but
  fatal leakage source if done otherwise.

### 5.4 Sample weighting

- **Uniqueness weights**: overlapping label windows violate IID; weight each sample by
  the inverse of its average concurrency \(\bar{c}_t\).
- **Return-attribution weights**: \(w_i \propto |r_i| / \bar{c}_i\) — large moves carry
  more information.
- **Time decay**: linear decay to floor \(c_0 = 0.35\) on the oldest sample. Crypto
  microstructure in 2017 is not the market of 2026, but it is not worthless either.

### 5.5 Splitting protocol

- **Purged K-Fold with embargo**: remove training samples whose label windows overlap
  the test fold, plus an embargo band of 1% of sample count after each test fold.
- **Combinatorial Purged CV (CPCV)** with \(N=6, k=2\) → 15 backtest paths, giving a
  *distribution* of performance rather than a single lucky path.
- **Holdout vault**: the most recent 12 months are cryptographically hashed, sealed,
  and **not touched until the single final Phase 5 evaluation**. One look. Ever.

### 5.6 Phase 2 gates

- [x] Meta-label balance within 25/75 on both books
- [x] **Effective sample size** ≥ 3,000 (intraday) and ≥ 1,200 (swing)
- [x] Event rate ≥ 40/week (intraday) and ≥ 8/week (swing) pre-filter
- [x] Median holding period inside the mandated window for the book
- [x] Ambiguous (unresolvable intrabar) labels < 12%
- [x] Regime mean dwell > 4 bars — persistent, not flickering
- [x] Zero train/test label-window overlap after purging (asserted)
- [x] Long-side share not degenerate (20–80%)
- [x] Holdout vault sealed and hashed

Three of these differ from the original plan, and the reasons matter:

**Effective sample size replaced "average uniqueness > 0.35".** Uniqueness on its own is
misleading. What a model actually has is `events × mean_uniqueness`, and that product is
bounded by `bars / mean_holding_bars` — it does not improve by sampling more events. The
first run had swing uniqueness of 0.087 and an effective sample of **513**, which no
amount of gate-tuning would have made trainable. Gating the product forced the real fix
(below) instead of hiding the problem.

**Side balance was moved to Phase 4.** The 35–65% long/short requirement is a *portfolio*
constraint. Phase 2's primary rule is a deliberately naive baseline, and over a
multi-year sample a trend rule leans with the market. Gating it at 35–65% here would only
have tempted us to rig the baseline that Phase 3 must beat. Phase 2 now checks only that
the rule is not degenerately stuck on one side (20–80%), reports per-archetype long
shares, and hands the balancing job to Phase 4 — where the fade and reversal archetypes
are the structural counterweight to the trend archetypes.

**A median-holding-period gate was added.** It catches barriers that are so tight the
"swing" book is really scalping, or so wide that everything times out.

### 5.7 Phase 2 — DESIGN DECISIONS FORCED BY THE DATA

**Barrier width is the master variable.** At the originally specified
`1.0·σ√h`, the swing book held a mean of 34 H4 bars (5.7 days), 33% of labels timed out,
and the effective sample was 513. Barriers were tightened to **0.5σ√h (intraday)** and
**0.5σ√h with a 7-day vertical (swing)**. Result: timeouts fell from 33% to 15%, median
hold landed at **3.5 h intraday** and **28 h swing** — both inside the mandated windows —
and effective sample size rose to **3,012** and **1,335**. Nothing was loosened; the
labels simply describe faster, more numerous, more independent decisions.

**The regime model was being fed noise.** The first HMM produced a mean dwell time of
**3.8 bars**. A model that re-declares the regime twice a day is not identifying regimes,
it is relabelling noise — and no transition prior fixes it (a sticky Dirichlet prior
pushed the diagonal of A to 0.99 and the dwell time did not move, which is what proved
the problem was the observations, not the prior). The observation vector originally used
the *shortest* window of each descriptor: this bar's z-scored return, this bar's jump
ratio. Regimes are slow-moving states, so the descriptors must be too. Switching to the
**longest** window of realised vol, vol-of-vol, Hurst, absorption ratio, efficiency ratio
and drift t-statistic, plus the jump *rate* rather than a single jump, took mean dwell
from 3.8 to **31 bars (swing, ≈5 days)** and **264 bars (intraday, ≈66 h)**, and balanced
state occupancy from a degenerate 51%-in-one-state to roughly 25/18/18/21/17.

**Intrabar ties are resolved, not guessed.** When both barriers fall inside one bar, OHLC
cannot tell you which was touched first. Phase 2 resolves those windows using a finer
timeframe from `input_files/` (M5 for the intraday book, M15 for swing) and leaves the
remainder **pessimistic** — recorded as losses. Ambiguity after resolution: 0.0%
intraday, 0.56% swing.

**The swing book is sample-limited, and that constrains Phase 3.** Eight years of H4 is
17,483 bars; with multi-day holds the effective sample is ~1,300 regardless of how the
labelling is arranged. A large Transformer trained on 1,300 effective observations will
memorise. The swing book will therefore lean on gradient boosting with heavy
regularisation and on representations transferred from the intraday book, and the model
zoo's deep sequence models will be validated primarily on the intraday panel.

### 5.8 Phase 2 — RESULTS (validated on a 10-year synthetic jump-diffusion)

**Gate verdict: PASS — 20/20.**

| Book | Events | /week | Eff. sample | Median hold | Meta+ | Timeouts | Regime dwell | Vault |
|---|---|---|---|---|---|---|---|---|
| intraday | 7,739 | 74.3 | 3,012 | 3.5 h | 46.7% | 12% | 264 bars | 3,875 |
| swing | 5,888 | 14.1 | 1,335 | 28 h | 43.2% | 15% | 31 bars | 772 |

Purge check: **0 train/test label-window overlaps** on both books. CPCV: 15 paths each.

The output Phase 3 will be judged against is the **archetype baseline table** — the hit
rate of each primary rule with no machine learning at all. If Phase 3's out-of-fold
meta-label AUC does not beat those numbers on purged folds, the machine learning is
adding nothing, and the report will say so.

### 5.9 Phase 2 — RESULTS ON LIVE DATA (run 2026-08-15)

Nineteen of twenty gates passed. The one failure — intraday effective sample size
2,621 against a 3,000 floor — was real and is fixed below. But the important output
of this phase is not the gate table, it is what the baseline rules revealed.

| Book | Bars | Events | /week | Median hold | Timeouts | Ambiguous | Regime dwell | Occupancy |
|---|---|---|---|---|---|---|---|---|
| intraday | 69,408 | 7,913 | 75.9 | 4.5 h | 5.7% | 0.025% | 62.5 bars | 25/21/17/15/23% |
| swing | 15,417 | 5,823 | 14.1 | 32 h | 6.2% | 0.258% | 67.9 bars | 22/22/19/20/16% |

Label balance came out at up 48.0% / down 46.3% (intraday) and 46.7% / 47.1% (swing) —
almost exactly symmetric, which is what you want from an unbiased labelling scheme. The
regime model behaved: five well-separated states, none absorbing more than 25% of bars,
mean dwell of 2.6 days intraday and 11 days swing. Purge check: zero overlaps.

#### The archetype baselines — read against the right null

A raw "hit rate" here is meaningless without its null. With a timeout share of `to`, a
**coin flip on side scores (1−to)/2** — 0.4716 intraday, 0.4692 swing — not 0.50.
Reported against that reference:

| Book | Archetype | n | Hit | Lift vs random | t | Verdict |
|---|---|---|---|---|---|---|
| swing | **trend_continuation** | 897 | 0.538 | **+6.93 pp** | **+4.15** | real edge |
| swing | compression_breakout | 624 | 0.502 | +3.24 pp | +1.62 | suggestive |
| swing | momentum | 2,435 | 0.479 | +0.97 pp | +0.96 | noise, but +0.22% mean return |
| swing | range_fade | 549 | 0.450 | −1.93 pp | −0.90 | noise/negative |
| swing | **cascade_reversal** | 444 | 0.399 | **−7.06 pp** | **−2.98** | **reliably wrong** |
| intraday | trend_continuation | 698 | 0.473 | +0.12 pp | +0.06 | nothing |
| intraday | range_fade | 1,299 | 0.470 | −0.12 pp | −0.09 | nothing |
| intraday | momentum | 1,195 | 0.466 | −0.55 pp | −0.38 | nothing |
| intraday | compression_breakout | 222 | 0.446 | −2.57 pp | −0.77 | nothing |
| intraday | **cascade_reversal** | 563 | 0.428 | **−4.35 pp** | **−2.06** | reliably wrong |

Three conclusions, and they change the plan.

**H4 is CONFIRMED on the swing book.** `trend_continuation` fires only when the
cross-timeframe alignment score exceeds 0.5 *and* the path is efficient, and it delivers
+6.93 pp of lift at t = +4.15 with a mean side-return of +0.91% per trade. That is a
hand-written rule with no fitting whatsoever, and it is four standard errors from chance.
The alignment tensor earns its place.

**H3 is REJECTED AS SPECIFIED — and its inverse is an edge.** The hypothesis was that
jumps mean-revert (liquidation cascades give back). On BTCUSD at these horizons they do
not: fading a Lee–Mykland exceedance loses at t = −2.98 (swing) and t = −2.06 (intraday),
consistently across both books. Jumps **continue**. This is momentum ignition, not a
liquidation cascade unwinding.

The temptation is to flip the rule and claim a 0.60 hit rate. That would be fitting the
baseline to the full sample, which is exactly the self-deception this document is built
to prevent. So the rule is **left as written**, the falsification is recorded, and two
things happen instead: the report now carries an `Inverse` and a `Best-of-both` column so
**Phase 3 must beat the better of the rule and its inverse**, and the direction is left
for the model to learn from `lm_stat`, which is what machine learning is actually for.
H3 is restated as *"jump events are followed by short-horizon continuation"* and will be
tested by a learned model, not by a hand-flipped sign.

**The intraday book has no naive edge at all.** Every intraday archetype sits within one
standard error of the coin flip. The swing book has structure a human could write down;
the intraday book does not. Everything the intraday book earns must come from the model.
That is a real, quantified risk, and if Phase 3's intraday AUC lands at 0.52 the honest
conclusion is that the intraday book does not ship and the trade-frequency mandate gets
met by the swing book alone at a lower count.

#### Fixes applied after the live run

**Effective sample size (intraday 2,621 → 3,501).** Barriers tightened from 0.50 to
0.45 σ√h. Median hold moved 4.5 h → 2.75 h, still squarely intraday.

**The vault was eating half the intraday book.** A fixed 365-day holdout is 12% of eight
years of H4 but **50% of two years of M15** — the intraday development set was only 3,977
events. The vault is now **15% of each book's own span**, floored at 120 days and capped
at 365. Intraday vault: 1,286 events (17%) instead of 3,936 (50%).

> **Highest-value action available to you.** The intraday book is limited by having only
> two years of M15 history. In `fetch_btcusd_mt5.py`, change the M15 entry from
> `{"years": 2}` to `{"years": 4}` or `5` and re-run the pipeline. That roughly doubles
> the intraday development set and costs one command. No modelling change available to us
> is worth as much as that extra data.

## 6. Phase 3 — Model Zoo, Regime-Aware Tuning & Probabilistic Forecasts

**File:** `phase3_model_zoo.py` → `results_phase3/`

### 6.0 What this phase must prove

Phase 2 handed us a hand-written baseline. Phase 3's entire job is to beat it by more
than noise, on purged folds, with calibrated probabilities — and to say so plainly if it
does not. A model that cannot beat a rule written in twenty lines does not get capital.

### 6.1 Tier A — tabular backbone

Six families, every one hyperparameter-searched: **HistGradientBoosting** (scikit-learn,
the always-available LightGBM-equivalent), **ExtraTrees**, **RandomForest**, **MLP**, and
**LightGBM / XGBoost / CatBoost** when installed. Plus **regularised logistic regression**
— not as a formality but as a control: if the linear model matches the boosted trees, the
non-linearity is not earning its keep and we should prefer the model we can reason about.

Every fit is **sample-weighted with the Phase 2 uniqueness × return-attribution × time
decay weights**. This is non-negotiable — without it the model treats one big move
sampled forty times as forty independent confirmations.

### 6.2 Tier B — deep sequence models (optional, requires torch)

Input tensor `(batch, T, F)` of the selected features over a causal lookback.

| Model | Why it is in the ensemble |
|---|---|
| **TCN** (dilated causal convs) | Long receptive field, strictly causal by construction — left-padded, never centred |
| **GRU + attention** | State-dependent persistence; attention weights are readable over the lookback |
| **Transformer encoder** | Long-range dependencies, with an explicit upper-triangular causal mask |

Restricted to the **intraday book**. The swing book's effective sample of ~1,300 would be
memorised by any of these, and pretending otherwise would be the single easiest way to
produce a beautiful backtest and lose money.

### 6.3 Tier C — probabilistic heads

Point forecasts are close to useless for sizing; Kelly needs a distribution.

- **μ̂** — expected side-return, gradient-boosted regression.
- **σ̂** — the volatility head, on `log |realised move|`. This is the **direct test of
  H1**, the load-bearing hypothesis: with an accurate σ̂, sizing and barrier placement
  produce expectancy even on a coin-flip direction.
- **Quantiles** τ ∈ {0.10, 0.25, 0.50, 0.75, 0.90} via pinball loss → a non-parametric
  predictive distribution that Phase 4 places barriers with directly.

### 6.4 Tier D — stacking, calibration, conformal

- **Stacking**: logistic meta-learner over purged out-of-fold base predictions only.
- **Calibration that is allowed to decline.** Isotonic is the textbook choice, and on the
  first run it made calibration *worse* — ECE 0.040 → 0.070 — because on a few thousand
  samples it overfits the training fold. Phase 3 now fits **isotonic and Platt**, measures
  out-of-fold ECE for both against the raw scores, and keeps whichever actually wins.
  Applying a calibration step that does not calibrate is cargo cult.
- **Mondrian conformal prediction**, conditioned on regime → prediction sets with
  finite-sample coverage guarantees. When the set contains both directions the model is
  formally saying *I don't know*. At realistic AUCs the abstain rate is high (61% in
  testing) and that is **correct behaviour**, not a defect — so Phase 4 uses the conformal
  set as a **position-size input rather than a hard veto**, or the frequency mandate could
  never be met.

### 6.5 Hyperparameter optimisation — regime-aware, and the reason it exists

This is the part you asked for, and it is the structural centre of the phase.

**The searcher.** A **Tree-structured Parzen Estimator** — the algorithm behind Optuna's
default sampler — implemented directly so the pipeline has no extra dependency. After a
startup phase of random trials it splits history at the γ-quantile of the objective,
builds kernel densities over the *good* and *bad* parameter values, and samples candidates
maximising ℓ(x)/g(x). Paired with **successive halving**: every configuration is first
scored on a subset of folds and promoted to the full purged CV only if competitive, so the
budget lands on configurations that deserve it. Validated in the self-test against a known
objective — it finds the optimum of a 2-D quadratic and beats random sampling by an order
of magnitude in mean objective.

**The objective is not accuracy.** Trials are ranked by purged out-of-fold
**sample-weighted AUC**, then the **1-standard-error rule** selects the *simplest* model
within one SE of the best, tie-broken by **net economic expectancy after costs**. Chasing
the single highest score is how you fit noise; taking the simplest model that is
statistically indistinguishable from it is how you don't.

**Models are compared at equal trade frequency.** The take-threshold is set as the
probability quantile that produces the target trades/week, so a model cannot look better
merely by trading more.

**Tuning runs separately inside every stratum:**

| Stratum | Cells | Rationale |
|---|---|---|
| `global` | 1 | The reference every specialist must beat |
| `regime_k` | 5 | The Phase 2 HMM state — what kind of market this is |
| `bias_{down,flat,up}` | 3 | Cross-timeframe alignment tercile — which way the higher timeframes lean |
| `vol_{low,mid,high}` | 3 | Realised-volatility tercile (opt-in via `--tune-vol`) |

A model tuned for a quiet mean-reverting tape is not the model you want in a trending
high-vol tape. One averaged hyperparameter set is a compromise that is optimal nowhere.

### 6.6 The router — the actual deliverable

The output is not a model. It is a **lookup from (regime, trend-bias) to the model that
won on that cell out of sample**, written to `model_router_{book}.json` with the fitted
artefacts alongside.

A specialist replaces the global champion **only** where it beat it by more than one
standard error *on that cell*, and only where the cell has at least 300 events. Everywhere
else the global model serves. That promotion rule is the difference between
"conditioning genuinely helps here" and "conditioning found a coincidence in a small
subsample" — and in testing only 2 of 5 cells earned a specialist, which is exactly the
kind of restraint the rule is there to enforce.

Bias and volatility tercile edges are computed on the **development set only** and stored
in the router JSON, so the same boundaries apply to the vault in Phase 5 without ever
being re-fitted on it.

### 6.7 Overfitting accounting

- **Every trial is logged** to `tuning_trials_{book}.csv` with its parameters, per-fold
  AUCs and economics. The trial count is a direct input to the Deflated Sharpe Ratio in
  Phase 5. Unlogged search is silent overfitting.
- **PBO via CSCV**, computed from the per-fold AUCs of *every configuration the search
  considered* — 42 global configurations in testing, not the 5 family winners.
  **Per stratum, never mixed.** A specialist tuned inside `regime_2` has fold AUCs
  measured only on regime-2 events; ranking it against a global configuration compares
  scores computed on different populations. Mixing them moved the estimate from 0.10 to
  0.85 on the intraday book and from 0.40 to 0.15 on the swing book — in *opposite*
  directions, which is what a meaningless comparison looks like.
- **PBO is a decision input, not a report line.** Stratum-level PBO came back at
  0.75–0.90 for several regimes in testing: the specialist searches inside those cells
  are mostly fitting noise. Any specialist whose own stratum search has PBO > 0.60 is
  **demoted back to the global model even if it cleared the 1-SE promotion bar**. Beating
  the global model once, by a procedure that beats it at random, is not evidence.
- **Feature selection happens inside the fold**, on training rows only: cluster
  representatives from the Phase 1 correlation clusters, then ranked by weighted
  importance. With 650 co-linear features, plain importance ranking hits the substitution
  effect — ten copies of one signal split the credit and all rank mid-table.
- **Price levels are excluded from the feature matrix entirely** (`open/high/low/close/
  volume`), so no model can key off absolute price.

### 6.8 Phase 3 gates

- [ ] Purged train/test label overlap = 0 (re-asserted independently of Phase 2)
- [ ] Out-of-fold weighted AUC ≥ 0.53 *(0.75 would mean leakage, not skill)*
- [ ] **Lift over the Phase 2 best-of-rule-or-inverse baseline ≥ 0.015**
- [ ] Calibration ECE ≤ 0.06 after the calibration bake-off
- [ ] Conformal empirical coverage within 0.05 of nominal
- [ ] **Volatility skill vs persistence ≥ 0.05** — the H1 test (R² is reported, not gated)
- [ ] Global-stratum PBO < 0.40
- [ ] Net expectancy per trade > 0 after a 6 bp round-trip cost assumption

### 6.8b What the machinery caught during its own construction

Three defects were found by the gates and diagnostics while building this phase, all on
end-to-end runs, and all fixed:

1. **Calibration made calibration worse.** Isotonic regression took ECE from 0.040 to
   0.070 on the swing book — it overfits the training fold at a few thousand samples. Now
   isotonic and Platt are both fitted and measured against the raw scores, and the winner
   is kept. On the intraday book that bake-off chose Platt (0.161 raw → 0.039 isotonic →
   **0.032 Platt**); on swing it declined both and kept the raw scores.
2. **PBO returned NaN.** It was being estimated from a 5×6 matrix of family winners.
   Per-fold AUCs are now recorded during tuning at zero extra cost, giving a 42×6 matrix.
3. **The PBO matrix mixed strata** — see above. This is the defect that would have
   mattered most: it produced a *passing* 0.15 on the swing book that was actually 0.40,
   right at the gate.

### 6.8c Phase 3 — FIRST FULL RUN ON LIVE DATA (`--budget standard`, 8h 09m)

Nothing crashed. The `FutureWarning`s in the log are scikit-learn 1.8 deprecating
`penalty=` and are cosmetic (now silenced). But the run exposed four real defects, one of
which invalidated the H1 test outright.

**Intraday leaderboard, 11 families, 6,614 dev events:**

| Family | OOF AUC | Net/trade | PF | Search time |
|---|---|---|---|---|
| **randomforest** | **0.5764** | +5.7 bp | 1.11 | 387 s |
| xgb | 0.5634 | +0.4 bp | 1.01 | 161 s |
| catboost | 0.5633 | +0.7 bp | 1.01 | 444 s |
| transformer | 0.5622 | −3.8 bp | 0.93 | **12,269 s** |
| hgb | 0.5578 | +3.1 bp | 1.05 | 74 s |
| logit | 0.5564 | −1.4 bp | 0.98 | 4 s |
| lgbm | 0.5559 | +0.9 bp | 1.02 | 70 s |
| extratrees | 0.5516 | −2.8 bp | 0.95 | 81 s |
| mlp | 0.5497 | +1.4 bp | 1.02 | 183 s |
| tcn | 0.5406 | +1.6 bp | 1.03 | **4,683 s** |
| gru_attn | 0.5290 | +1.7 bp | 1.03 | **8,535 s** |

Global PBO 0.000, calibration ECE 0.0165, conformal coverage 0.812. Those are healthy.
The problems are elsewhere.

#### Defect 1 — the volatility head was testing a tautology *(critical)*

Reported R² was 0.2211, below the 0.30 gate, flagged "H1 WEAK". But the number was
meaningless either way. The target was `log |ret_barrier|` — and for the ~86% of events
that touch a barrier, `ret_barrier = ± pt · σ_t · √h` **by construction**. The head was
regressing `log σ_t` on a feature set that already contains estimates of σ_t. It would
have reported a respectable R² for a model that forecasts nothing, and a poor one tells
us nothing about H1 either.

The target is now **forward realised volatility over a fixed horizon**, computed from the
base-timeframe close series and genuinely unknown at t0, reported alongside a
constant-median naive baseline the model must beat. Verified in the self-test: it recovers
a known σ√h to within 0.5% and returns NaN where the forward window is truncated.

**H1 is therefore currently UNTESTED, not weak.** The re-run settles it.

#### Defect 2 — the "specialists" never trained on their strata

Zero of fifteen router cells took a specialist, and the reason was not that conditioning
failed. `tune()` searched hyperparameters *per stratum* but every candidate was still
**trained on all the data** and merely evaluated on the stratum. That is stratum-specific
hyperparameter selection, not specialisation, and it is a far weaker thing than what was
specified.

Training scope is now itself a searched hyperparameter for every specialist:

| `_scope` | Behaviour |
|---|---|
| `global` | Train on everything (the old behaviour, kept as a candidate) |
| `stratum` | Train **only** on in-stratum training rows |
| `weighted` | Train on everything with in-stratum rows up-weighted by a searched factor (1.5–25×) |

The self-test constructs a stratum where the feature→label relationship is *inverted*.
A globally-trained model scores **0.070 AUC** there — actively anti-predictive — while the
stratum-scoped model scores **0.925**. That gap is the mechanism that was missing.

#### Defect 3 — the transformer silently discarded 27 of 48 trials

`nn.TransformerEncoderLayer` requires `d_model % nhead == 0`. Width was sampled freely
from [32, 96], so most (width, heads) pairs raised, the fold was skipped, and the trial
was dropped **without a word in the log** — visible only as "21 trials" where every other
family showed 48. Width is now snapped to a valid multiple, and any family that discards
trials now logs a warning naming the count.

#### Defect 4 — the deep tier cost 87% of the run and came last

TCN, GRU-Attention and Transformer consumed **25,487 s of a 29,300 s job** and finished
1st-from-last, 2nd-from-last and 4th, behind a random forest that trained in 387 s. With
~6,600 events and 60 features there is not enough data for sequence models to earn their
capacity — which is exactly what §5.9 predicted for the swing book and turns out to be
true for the intraday book too at its current history length.

The deep tier is now **off at every budget**, enabled with `--deep`, and a
`--max-family-seconds` cap (default 900 s) stops any single family search from running
away. This is not a retreat from deep learning; it is the same standard applied to every
other component. A model that costs 87% of the compute and loses does not get to stay in
the ensemble because it is fashionable. Re-enable it once M15 history is 4–5 years.

#### Defect 5 — the router compared a stratum AUC against a global AUC

Same class of error as Defect 3 in §6.7, in a place that decides which model trades.
`build_router` accepted a specialist when `specialist_auc > champion_auc` — but the
specialist's AUC is measured **on its stratum only** while the champion's headline AUC is
measured **on everything**. A stratum that is simply easier to predict won automatically,
and a genuinely valuable specialist on a hard stratum lost.

Candidates are now ranked by their **promotion margin**

$$ z = \frac{\text{specialist AUC} - \text{global AUC on the same stratum}}{\mathrm{SE}} $$

which is dimensionless and computed against the global model on identical events. A
regression test confirms the inversion: a stratum with raw AUC 0.70 but no margin over
global now routes to **global**, while one with raw AUC 0.55 and a 3σ margin routes to
its **specialist** — the exact opposite of the old behaviour in both cases.

This matters for reading the live numbers: the swing book reported **9 of 15 cells
specialised** and a routed AUC of 0.6017 against a champion 0.5851. Some of those
promotions were bought by the broken comparison, and the re-run will show how many
survive an honest one.

#### Defect 6 — `nanmean` over empty slices in CSCV, and log noise

`RuntimeWarning: Mean of empty slice` fired whenever a CSCV block contained only NaN
performance for some configuration. Configurations without enough finite folds are now
dropped before the split, and the per-split comparison only ranks configurations finite on
both halves. Separately, LightGBM records feature names even when fitted from a plain
array, so every prediction on a numpy matrix emitted a `UserWarning` — dozens of lines
per run, now silenced. Neither changed a result; both made the log unreadable, which is
its own kind of defect when the log is how you audit the run.

#### Defect 7 — H1 needed the right benchmark, not just the right target

Fixing the target (Defect 1) was necessary but not sufficient. Measured against the
unconditional mean, the corrected volatility head scored R² = **−0.075** — apparently
worse than useless. But the persistence forecast scored **−0.454** on the same data. Both
are negative because the volatility *level* drifts between time-ordered folds, which
contaminates a pooled R² and says nothing about forecasting skill.

The number that decides H1 is therefore the **skill score against persistence**:

$$ \text{skill} = 1 - \frac{\mathrm{MSE}(\text{model})}{\mathrm{MSE}(\text{persistence})} $$

where persistence is "the next h bars will be as volatile as the last h bars". Beating the
unconditional mean is trivial; beating what is already on the screen is the actual claim.
On the validation run this reads **+0.261** — the model reduces squared error against the
persistence benchmark by 26% — and H1 registers as supported for the first time. R² against
the mean is still reported, for both the model and persistence, but it is no longer gated.

One more thing this exposed: the corrected skill number was computed correctly and printed
correctly to the log, but the key was never added to the dictionary the gate reads, so the
gate showed `nan`. It failed loudly rather than passing silently, which is the behaviour
these gates exist for — and there is now an automated check that every key the gates and
report consume is one `run_book` actually produces.

#### What the run tells us about the strategy itself

Set aside the defects and the honest reading is sober.

**The swing book works.** Routed AUC 0.5957, **+62.3 bp per trade** at 4.0 trades/week
after costs, profit factor **1.42**, PBO 0.35, calibration ECE 0.036. That is a real,
tradeable result, and it is consistent with Phase 2 where `trend_continuation` already
showed +6.93 pp of lift at t = +4.15 by hand.

**The intraday book does not, yet.** AUC 0.5698 looks fine in isolation, but net
expectancy is **+1.1 bp per trade** at a profit factor of **1.02** — statistically
indistinguishable from paying the spread. Zero of fifteen cells took a specialist. Five of
eleven model families were net-negative. This is exactly what Phase 2 forecast when every
intraday archetype came in within one standard error of a coin flip.

The intraday book is what the ≥10 intraday trades/week mandate depends on, so this is the
central open question of the project. Three things could still change it, in descending
order of expected value:

1. **More M15 history.** 6,614 development events is thin, and it is the one constraint
   we can lift with a single command.
2. **The corrected specialists** (Defect 2). The intraday book got zero specialists from a
   mechanism that could not specialise. It may get some from one that can.
3. **Phase 5's real cost model.** A flat 6 bp is a guess. The actual per-bar broker spread
   from the MT5 export could move +1.1 bp either way — and if it moves down, the intraday
   book does not ship, and the frequency mandate is met by the swing book at a lower count.

I would rather say that now than discover it in Phase 5.

### 6.9 Runtime and dependencies

Required: `numpy pandas scikit-learn scipy joblib pyarrow`. Optional and worth having:
`lightgbm xgboost catboost` (more GBDT families), `torch` (the deep tier). **No optuna
needed** — the searcher is built in.

Budgets (measured on the live data, deep tier off): `--budget fast` ≈ 8 min per book,
`standard` ≈ 20–30 min per book, `thorough` ≈ 1–2 h per book. Adding `--deep` multiplied
the first standard run by roughly 8×, to 8 h 09 m — see §6.8c.

`--max-family-seconds` (default 900) caps any single family search; when it binds, the
search stops early and says so in the log rather than silently truncating.

### 6.8d Phase 3 — SECOND RUN, POST-FIX (`--budget standard`, 91 min)

Runtime fell from 8 h 09 m to **91 minutes**. 14 of 16 gates passed, and the two failures
were both real.

| Book | Final | OOF AUC | vs P2 rules | ECE | Net/trade | PF | PBO | H1 skill |
|---|---|---|---|---|---|---|---|---|
| intraday | routed | 0.5804 | +0.067 | 0.030 | **−0.7 bp** | 0.99 | 0.15 | **+0.325** |
| swing | routed | 0.5910 | +0.066 | 0.035 | +69.3 bp | 1.48 | 0.35 | **−0.079** |

**The router now works.** Intraday went from **0 of 15** specialised cells to **12 of 15**;
swing likewise 12 of 15, with two specialists correctly demoted for stratum PBO above 0.6
(regime_2 at 0.80, regime_4 at 0.83). The strongest promotion — intraday `regime_3`, xgb at
0.6330 against 0.5767 global, stratum PBO 0.00 — is the kind of result the scope fix was
meant to make possible.

**H1 is confirmed on the intraday book** at skill +0.325 over persistence (correlation
+0.566). That is the load-bearing hypothesis, measured honestly for the first time.

#### Defect 8 — the finalist was selected by AUC, which is not the objective

The intraday leaderboard is the whole argument:

| Model | AUC | AUC rank | Net/trade | Money rank | PF |
|---|---|---|---|---|---|
| **routed** | **0.5804** | **1** | **−0.7 bp** | **8** | 0.99 |
| randomforest | 0.5764 | 3 | +5.7 bp | 2 | 1.11 |
| stack | 0.5747 | 4 | **+5.9 bp** | **1** | 1.11 |

The routed model ranked **first of eleven by AUC and eighth of eleven by money**, and the
final selection took it — turning a +5.9 bp book into a −0.7 bp one. AUC ranks the *entire*
score distribution; we only ever trade the top ~12 signals a week. Improving the ranking
in the middle of the distribution while degrading it at the top raises AUC and destroys
P&L.

Selection is now on the **t-statistic of net expectancy at the operating threshold**, with
an AUC floor so a model that ranks badly overall cannot win on a lucky top slice. The
self-test constructs a high-AUC/bad-money predictor against a low-AUC/good-money one
(0.998 vs 0.957 AUC; −258 bp vs +112 bp) and asserts the metrics separate them.

#### Defect 9 — the volatility head could lose to persistence

Swing skill came in at **−0.079** with correlation **+0.542**. Correlated with the target
and still beaten by persistence on MSE means the model tracked the *shape* of volatility
but shrank toward the training-fold mean and under-responded to level shifts.

The head now predicts the **innovation**: `log(forward vol) − log(trailing vol)`, with the
persistence level supplied as a feature. HAR framing — the forecast is anchored on
persistence, so predicting zero reproduces persistence exactly and the model can only add.

#### Defect 10 — anchoring alone was not enough

A GBDT will still fit noise in that innovation. So a **nested shrinkage** step splits the
training fold, regresses the realised innovation on the predicted one, and scales the
forecast by the resulting OLS slope clipped to [0, 1]. If the innovation is unpredictable
the slope collapses and the forecast reverts to persistence exactly.

Verified on two constructed cases:

| Innovation | Shrinkage λ | Skill vs persistence |
|---|---|---|
| pure noise | 0.033 | **+0.0004** |
| genuinely predictable | 1.000 | **+0.963** |

The self-test now asserts both bounds, so the volatility head can never again report a
negative skill score.

## 7. Phase 4 — Signal Fusion, Risk & Trade Construction

**File:** `phase4_signal_risk.py` → `results_phase4/` · **Status: implemented, 17/17 self-test**

### 7.1 Real costs replace the placeholder

Phase 3 charged a flat 6 bp. Phase 4 charges what the broker actually charged:

- **Spread** — the MT5 `spread` column on the entry bar, converted to money through an
  **inferred point size**. MT5 quotes spread in *points*, and getting that conversion
  wrong scales every cost in the system, so the tick size is inferred from price precision
  and printed in the report rather than assumed.
- **Slippage** — `κ × (one bar's volatility)`, charged per side. This is the softest input
  in the whole pipeline and it gets a number rather than a shrug. The first default,
  κ = 0.15, means giving up 15% of a whole bar's standard deviation on every fill: ~30 bp
  round trip on H4 BTC, realistic only for size that moves the book. The default is now
  **κ = 0.03**, and the report prints a **cost-sensitivity table** at 0.5× to 3× plus the
  **break-even cost multiple**, so the assumption can never hide.
- **Commission** per side, and **financing** charged only on days actually carried.

### 7.2 Edge fusion

Two independent estimates, averaged, then costed:

$$\text{edge}_{\text{prob}} = p\,\mathbb{E}[\text{win}] - (1-p)\,\mathbb{E}[\text{loss}],
\qquad \text{edge}_{\text{reg}} = \hat\mu$$

They come from different objectives and different losses, so their agreement is
information. Their correlation is reported: near zero means one of them is noise.

### 7.3 Sizing

$$ f^\star = \frac{\hat\mu}{\hat\sigma^2}\cdot\underbrace{\phi}_{0.25}\cdot\underbrace{\psi(u)}_{\text{conformal}}\cdot\underbrace{\frac{\sigma_{\text{target}}}{\hat\sigma_{\text{ann}}}}_{\text{vol target}} $$

φ = 0.25 because Kelly assumes the parameters are *known*; they are estimated, and the
difference between those two situations is most of the risk-of-ruin literature. ψ applies a
0.55 haircut when the conformal set is not decisive — the model saying "I don't know" is a
sizing input, not a veto, because at realistic AUCs the abstain rate is ~58% and a hard
veto would make the frequency mandate unreachable.

Hard caps, asserted in the self-test: per-trade risk in [0.25%, 1.0%], gross leverage
≤ 3×, daily **CVaR₉₅ ≤ 3%** of equity (enforced by iterative global down-scaling).

### 7.4 The frequency controller

A **PI controller** moves the acceptance quantile toward the target trade rate. Underneath
it sits a **hard floor**: expected edge must exceed modelled cost by 1.15×, and no
controller state can override it. When the floor binds, the week is short and that is
recorded as `floor_binding_weeks` — **logged, never corrected**. Buying frequency by
lowering the edge bar buys it with expectancy. Validated: converges to 3.90/week against a
4.0 target, and no accepted trade is ever below its floor.

### 7.5 Side balance — by raising the bar, never by forcing

If the long share over the trailing quarter leaves the 35–65% band, the threshold on the
**over-represented** side rises. The book rebalances by declining marginal trades on the
crowded side, never by taking trades on the other side it does not believe in.

The nudge is expressed in **units of the recent edge standard deviation**, not as an
absolute return — an absolute offset is enormous on the intraday book and negligible on the
swing book. In testing, the constant version moved a 90% long bias only to 88%; the
σ-scaled version moves it to **79.8%**, and leaves already-balanced flow untouched at
49.7%. Both are asserted.

### 7.6 The two books share one instrument

Swing and intraday exposures **add**. A book inside its own limits can still be over the
line jointly, so the leverage and CVaR caps are applied on the **merged timeline**, and the
report leads with peak *net* exposure rather than trade count.

### 7.7 Phase 4 gates

- [ ] Median combined trades/week ≥ 15
- [ ] Combined long share within 35–65%
- [ ] Each book: **gross** expectancy > 0 **and** **net** expectancy > 0
- [ ] No single week contributing > 15% of total PnL *(reported n/a if the book is
      unprofitable — dividing the best week by a negative total is a sign error, not a gate)*
- [ ] Gross leverage cap honoured on the merged timeline (asserted)
- [ ] Daily CVaR₉₅ inside budget (asserted)

### 7.8 What Phase 4 is not

Everything here is measured on Phase 3's **out-of-fold development predictions**. There is
no bar-by-bar fill simulation, no intrabar path resolution, and the vault is still sealed.
Phase 5 supplies all three and **its numbers will be worse than these**. If they are not,
something is wrong.

## 8. Phase 5 — Event-Driven Backtest & Walk-Forward Validation

**File:** `phase5_backtest.py` → `results_phase5/`

### 8.1 Execution realism

Vector backtests lie. This is **event-driven**, bar-by-bar, with:

- Fills at next-bar open plus modelled slippage \(s = \kappa\sigma\sqrt{Q/V}\) —
  slippage scales with volatility and participation, not a flat constant.
- Actual **broker spread from the MT5 `spread` column**, per bar, not an average.
- Commission and swap/financing for overnight and weekend-held swing positions.
- **Intrabar path ambiguity handled pessimistically**: when both stop and target lie
  inside one bar's range, assume the stop filled first. Always. This single rule is the
  difference between an honest backtest and a fantasy.
- Latency: signal at bar close, order at next bar open. No exceptions.

### 8.2 Validation battery

- **Walk-forward** anchored and rolling: train 24 mo → test 3 mo → roll.
- **CPCV** distribution of Sharpe across all 15 paths, reported as a distribution.
- **Deflated Sharpe Ratio** and **Probabilistic Sharpe Ratio**, correcting for the
  number of trials logged in Phase 3 and for non-normal returns.
- **Stationary block bootstrap** (10,000 resamples) → confidence intervals on Sharpe,
  MaxDD, profit factor.
- **Monte Carlo trade shuffling** → distribution of worst-case drawdown.
- **Stress scenarios**: replay Mar-2020, May-2021, Nov-2022 (FTX), and any regime the
  HMM flags as rare, with 3× spreads and 2× slippage.
- **Sensitivity surfaces**: performance vs. each key parameter. A sharp peak is
  overfitting; a broad plateau is an edge. We ship plateaus.
- **Sealed holdout**: the final 12 months, evaluated exactly once.

### 8.3 Ship / no-ship criteria

| Metric | Minimum to ship |
|---|---|
| OOS Sharpe (net, holdout) | ≥ 1.3 |
| Deflated Sharpe Ratio | > 0, p < 0.05 |
| Max drawdown | ≤ 18% |
| Weekly win rate | ≥ 58% |
| Profit factor | ≥ 1.35 |
| Median trades/week | ≥ 15 |
| CPCV Sharpe 25th percentile | > 0.7 |
| PBO | < 0.35 |
| Performance decay (holdout vs CV) | < 35% |

**If these are not met, the honest outcome is to not deploy.** That is a successful
project outcome, not a failed one — the failure mode is deploying a system that was
never tested properly.

---

### 8.4 Phase 5 — RESULTS. This is the section that matters.

**Ship verdict: FAIL.** And the reason is worth more than every other number in this
document.

| Book | Segment | Trades | Net %/trade | Total return | PF | Sharpe | MaxDD | Hit rate |
|---|---|---|---|---|---|---|---|---|
| intraday | *train (in-sample)* | 427 | +0.931% | **+325.65%** | 5.54 | 7.79 | 2.83% | **84.8%** |
| intraday | **OOS** | 131 | **−0.071%** | **−5.21%** | **0.83** | **−1.19** | 10.82% | 48.9% |
| medium | *train (in-sample)* | 315 | +1.332% | **+276.41%** | 6.12 | 6.78 | 2.10% | **84.1%** |
| medium | **OOS** | 125 | **+0.393%** | **+16.39%** | **1.78** | **+3.29** | **3.09%** | 64.8% |
| swing | *train (in-sample)* | 210 | +3.026% | **+496.97%** | **51.02** | 4.60 | 1.92% | **96.7%** |
| swing | **OOS** | 129 | **−0.335%** | +4.83% | **1.14** | **+0.51** | 12.49% | 50.4% |

Three books trained to hit rates of 84%, 84% and **96.7%**, with profit factors up to
**51**, returning +325%, +276% and +497%. Out of sample, two of them produce nothing and
one of those loses money.

**A profit factor of 51 and a 96.7% hit rate are not a strategy. They are a measurement
error with a good marketing department.** The only reason we can see that is the
walk-forward; without it, the swing book's in-sample equity curve would have been the
most persuasive thing in this repository.

#### The statistical battery, which agrees

| Book | Bootstrap Sharpe p25 | P(Sharpe > 0) | DSR (2,208 trials) |
|---|---|---|---|
| intraday | **−2.19** | 19.4% | **0.000** |
| **medium** | **+2.64** | **99.9%** | **0.286** |
| swing | **−0.91** | 59.5% | **0.001** |

The bootstrap 25th percentile is the cleanest separator: a single Sharpe is one draw,
and the p25 asks what a bad draw looks like. For `medium` a bad draw is still +2.64. For
the other two it is negative.

#### What this changes

**One book survives.** `medium` (H1 base) is the only book with out-of-sample evidence:
Sharpe 3.29, profit factor 1.78, max drawdown 3.09%, +0.393% net per trade across 125
trades, and it holds up under a 3× spread / 2× slippage stress replay. `intraday` and
`swing` are switched off — not tuned, not re-fit, switched off.

**Even `medium` has a DSR of 0.286.** The deflated Sharpe prices the 2,208-configuration
search that produced it. 0.286 means the result cannot be distinguished from the best of
that many random trials at the 95% level. §8.3's ship criterion is DSR > 0.95. So
`medium` is a *candidate*, not a validated system, and the live layer treats it exactly
that way: demo by default, real money refused without an explicit override.

**The ≥15 trades/week mandate is not met and should not be forced.** The combined OOS
rate is 12.4/week across three books; with only `medium` enabled it is ~3.5/week. Phase 4
already measured what forcing it costs: pushing intraday to 11/week diluted expectancy
from +13.5 bp to +1.8 bp per trade at a profit factor of 1.03 — indistinguishable from
paying the spread. §7.4 said a forced trade is a donation, and Phase 5 priced the
donation.

---

## 13. Live operation — the brain and the executor

Two processes, deliberately separated. A process that can retrain and also send orders
will eventually send an order it should not have.

### 13.1 `live_brain.py` — retrains every 12 hours and decides what may trade

Re-fetches fresh MT5 bars, re-runs Phases 1→5, reads the **walk-forward** result, and
publishes an immutable versioned bundle containing only the books that cleared the live
gates. `live/current.json` is flipped atomically; the executor hot-loads it mid-loop.

| Live gate | Threshold |
|---|---|
| OOS trades | ≥ 30 |
| OOS Sharpe | ≥ 1.00 |
| OOS profit factor | ≥ 1.20 |
| OOS max drawdown | ≤ 15% |
| OOS net per trade | > 0 |
| **Bootstrap Sharpe p25** | **> 0.50** |
| **P(Sharpe > 0)** | **≥ 0.90** |
| **DSR** | **≥ 0.10** |

Against the real Phase 5 report these admit `medium` and reject `intraday` and `swing`,
which is the whole point. If **no** book passes, the brain publishes nothing, the previous
bundle goes stale, and the executor stops opening positions on its own. It never publishes
an empty or failing bundle to keep the executor busy.

The extraction was tested against the actual report before shipping. The first version
guessed the schema, found nothing, and would have disabled **every** book — including the
one that works. A brain that silently reads zeros is worse than one that crashes.

### 13.2 `live_executor.py` — places the orders

Features are produced by **importing Phase 1 and calling it**, not by re-implementing it.
That is what prevents train/serve skew, and it carries the availability contract into
live: a higher-timeframe bar still cannot be used before it has closed. The live leakage
audit runs on every bar and refuses to trade if it ever fails.

Only **closed** bars are read (`copy_rates_from_pos` with `start_pos=1`). Reading the
forming bar is the single most common way a live system quietly outperforms its backtest
and then does not.

Stops and targets are placed at **the same barriers the model was trained on**
(±k·σ_t·√h from trailing volatility). The model was trained to answer "is the profit
barrier touched before the stop barrier"; any other stop distance asks it a question it
has never seen.

### 13.3 What was added that genuinely reduces drawdown

Three things, none of which involve re-tuning anything:

1. **Book gating on walk-forward evidence.** Removing a book with OOS Sharpe −1.19 and
   profit factor 0.83 from the portfolio is the largest single improvement available, and
   it required no fitting — only reading the result honestly.
2. **The drawdown throttle.** ×0.5 past 10%, ×0.25 past 15%, **halt past 18%**. §1
   specified this in the mandate and no phase ever implemented it. It is the one risk
   control that bounds drawdown *without needing any forecast to be right*. It costs
   return during a recovery; it is worth it.
3. **A daily loss limit and a spread guard.** −3% stops the day. A spread above 2.5× its
   own median stands the bar down — costs were already 25% of gross on `medium`, and a
   spread spike is exactly when that ratio goes bad.

Plus the mechanical safety that a live system needs and a backtest never reveals:
one decision per bar per book (idempotent across restarts), per-book magic numbers so it
can only manage its own positions, startup reconciliation against the terminal rather than
a state file, volume rounded **down** to the lot step so a 0.5% risk budget cannot become
0.7%, and broker `trade_stops_level` clamping on every order.

### 13.4 What was deliberately NOT done

No thresholds, barriers, hyperparameters or gate levels were adjusted to make any
backtest number look better. The instruction was to improve performance *without
cheating*, and at this point the honest levers are exhausted: what remains is more data
and more out-of-sample time, not more tuning. `medium`'s entire edge claim rests on 125
trades over eight months. That is not many.

### 8.5 THE RE-RUN. This supersedes §8.4 and is the most important result in this document.

Phase 5 was run again on refreshed data. Nothing was changed but the data window.

| Book | Run 1 (2026-08-17) | | | Run 2 (2026-08-18) | | |
|---|---|---|---|---|---|---|
| | Sharpe | PF | boot p25 | Sharpe | PF | boot p25 |
| intraday | −1.19 | 0.83 | −2.19 | **+0.52** | 1.08 | −0.28 |
| **medium** | **+3.29** | **1.78** | **+2.64** | **+0.09** | **1.01** | **−0.52** |
| swing | +0.51 | 1.14 | −0.91 | **+0.85** | 1.29 | −0.44 |

`medium` was the one book with apparent out-of-sample edge — Sharpe 3.29, profit factor
1.78, bootstrap 25th percentile +2.64, and it cleared every live gate I wrote for it. On
re-run it produced **Sharpe 0.09, profit factor 1.01, bootstrap p25 −0.52.**

**A result that does not survive a change of data window was never a result.** The three
books did not converge on a signal; they wandered around zero and one of them was, on one
particular window, on the high side of zero.

#### Why the pipeline was always going to produce a number like 3.29

Phase 5 computes SR\*, the Sharpe you would expect from the *best* of N random
configurations. Phase 3 logged **2,198 trials**:

| Book | SR\* (expected max from noise) | Actual OOS Sharpe | DSR |
|---|---|---|---|
| intraday | 4.09 | 0.52 | **0.001** |
| medium | 4.16 | 0.09 | **0.000** |
| swing | 3.88 | 0.85 | **0.003** |

Search 2,200 configurations and the winner will show a Sharpe near 4 whether or not any
edge exists. Every book came in far *below* that bar. Phase 3's PBO said the same thing
from the other side: **0.45, 0.90, 0.60** against a 0.40 gate.

This is not a modelling failure that a better model fixes. **The search was the thing
generating the apparent performance.**

#### Four defects fixed (none of which make this pass)

1. **Portfolio capital was allocated by TRAIN-segment Calmar** (`book_weights_from_train`).
   Train profit factors were 60.4 / 32.0 / 5.5 — that statistic measures how thoroughly a
   model memorised the fold, not skill. It put **40% of capital on the book with the most
   overfit training segment**. Replaced with equal weight by default, with Phase 3's
   purged out-of-fold t-statistic as the alternative; all three schemes are computed and
   logged every run. *Note: on this particular sample the old scheme scored slightly
   higher, because over-weighting swing happened to pay. That is luck, and removing a
   bias sometimes costs you the luck.*
2. **Phase 3 burned whole trial budgets on strata it could not train.**
   `mlp/bias_down: 24 of 24 trials discarded`, twice. A stratum can clear the 300-event
   floor overall and still leave under 60 rows in a purged fold; the fold was skipped, all
   folds went empty, the configuration was thrown away, and the log blamed the parameter
   space. It now widens the training set for that fold instead.
3. **The trial budget itself.** New `conservative` budget (now the default): four
   regularised families, 12 trials each, `--no-specialists`. That is roughly a **15×**
   reduction, which lowers SR\* by about a quarter. The specialists were expensive and
   worthless — on intraday the router they produced was worth **+0.1 bp/trade against
   +26.5 bp for the plain stack**.
4. **Unweighted mean vs what the account actually earns.** Swing reported
   **−0.335% per trade and +7.74% total return** simultaneously — the first is an
   unweighted average, the second is size-weighted, and Kelly sizing deliberately puts
   more capital behind higher-conviction trades. A Phase 4 gate was failing swing on the
   unweighted number while its equity contribution was positive. Both are now reported,
   the gate uses the account's number, and a new check fires when the gap between them is
   large — because a big gap means the result rests on a few large positions.

#### What the honest summary is

Across two independent walk-forwards, no book has produced a Sharpe above 1.0, a profit
factor above 1.3, a positive bootstrap 25th percentile, or a DSR above 0.003. The
portfolio returned **+4.04% over 0.71 years at Sharpe 0.81** — and that figure rests on
weights derived from an in-sample statistic, which the fix above removes.

**This system does not have a demonstrated edge.** That is a finding, not a failure of
effort: it was reached by measuring honestly rather than by tuning until the backtest
looked good, and it cost far less to learn here than it would have live.

### 8.6 Run 3, and the answer to "can you fix it"

The conservative budget worked, directionally:

| Book | DSR run 2 → run 3 | bootstrap p25 run 2 → run 3 | Sharpe run 3 |
|---|---|---|---|
| intraday | 0.001 → **0.009** | −0.28 → **+0.12** | +0.81 |
| medium | 0.000 → **0.030** | −0.52 → **+0.51** | **+1.35** |
| swing | 0.003 → 0.000 | −0.44 → −1.45 | −0.89 |

Shrinking the search improved every deflated statistic by an order of magnitude, and
`medium` passed the Sharpe gate outright. Still **FAIL** overall.

#### Why no further code change can fix this

Three runs of the same pipeline, changing nothing but the data window:

| Book | Run 1 | Run 2 | Run 3 | sd |
|---|---|---|---|---|
| intraday | −1.19 | +0.52 | +0.81 | 1.08 |
| medium | +3.29 | +0.09 | **+1.35** | 1.61 |
| swing | +0.51 | +0.85 | −0.89 | 0.92 |

That scatter is not model instability. It is exactly what the standard error of a Sharpe
ratio predicts on a 0.7-year window:

$$ \mathrm{SE}(SR) \approx \sqrt{\frac{1 + SR^2/2}{T_{\text{years}}}} $$

| Book | Sharpe | SE | 95% CI | excludes 0? |
|---|---|---|---|---|
| intraday | +0.81 | 1.38 | [−1.89, +3.51] | no |
| **medium** | **+1.35** | **1.66** | **[−1.89, +4.61]** | **no** |
| swing | −0.89 | 1.48 | [−3.79, +2.01] | no |

**`medium`'s "PASS" sits 0.03 standard errors from the 1.30 threshold.** Passing it is a
coin flip. And separating a *true* Sharpe of 1.3 from zero at 95% confidence with 80%
power requires **≈ 8.6 years of out-of-sample data**. This run has **0.70**.

A genuinely excellent strategy would fail these gates roughly half the time at this sample
size. So "FAIL" here does not mean "the strategy is bad" — it means **the experiment cannot
tell**, and every previous verdict in this document should be read that way too.

#### What changed in response

Nothing was loosened. Four things were made honest:

1. **A third verdict state.** Gates whose confidence interval straddles the threshold now
   report **UNDETERMINED** (`??`) instead of FAIL. Two states were hiding the difference
   between "no edge" and "cannot tell", which are opposite problems with opposite fixes.
2. **Evidence gates separated from preference gates.** *Evidence*: Sharpe CI, bootstrap
   p25, DSR, PBO, trade count — these decide the verdict. *Preference*: weekly win rate,
   profit-factor threshold, max drawdown — these describe an equity curve you'd like, and
   are reported but never turn a PASS into a FAIL. A 54% weekly win rate is not evidence
   of anything; a system with a +0.09%/trade edge over 13 trades a week sits barely above
   50% by construction.
3. **A statistical-power block** printed every run: SE, 95% CI, and the years of OOS
   required to resolve the Sharpe gate.
4. **The brain now gates on the CI lower bound, not the point estimate.** Checked against
   history: run-1 `medium` at Sharpe 3.29 had a 95% CI of **[−2.73, +9.33]** — the CI gate
   rejects it. That is the result which, under the old point-estimate gate, would have
   been published and funded two runs before it evaporated.

#### The only remaining lever

More out-of-sample time, which means more history so the walk-forward window can be
longer. Every book is trading a ~24-month total window; swing has 4,421 H4 bars and 419
effective observations. In `fetch_btcusd_mt5.py`, raise M15 to `{"years": 4}` and H1 to
`{"years": 6}`, re-run, and the OOS segment roughly triples. That will not manufacture an
edge — but it is the difference between an experiment that can answer the question and one
that cannot.

## 9. Anti-overfitting protocol (binding on all phases)

1. **The vault**: last 12 months sealed until the single final Phase 5 run.
2. **Trial accounting**: every hyperparameter configuration evaluated is logged and
   counted; the count feeds the DSR. No unlogged experiments.
3. **Complexity budget**: parameters must be justified by out-of-sample improvement in
   CPCV *median*, not mean.
4. **Feature parsimony**: post-selection feature count capped (~40–70 per model) via
   clustered MDA. 230 engineered features is the *search space*, not the model input.
5. **Leakage assertions run every phase**, not just Phase 1.
6. **Plateau requirement**: any parameter whose sensitivity surface is a spike is
   rejected regardless of its peak performance.
7. **Falsifiability**: each hypothesis H1–H6 has a pre-registered rejection criterion.

---

## 10. Kill criteria — what would make us abandon this

- H1 fails (vol forecast \(R^2 < 0.25\)) → the sizing engine has no foundation.
- Meta-label OOS AUC ≤ 0.52 across all model families → no directional edge exists at
  these horizons with these features.
- Post-cost expectancy negative while pre-cost positive → the edge is smaller than the
  spread; the correct response is a different instrument or venue, not more modelling.
- CPCV Sharpe 25th percentile < 0 → the strategy's good paths were luck.
- PBO > 0.5 → we have been fitting noise.

---

## 11. Repository layout

```
multi_book_system\
├── fetch_btcusd_mt5.py          # data acquisition (not a phase)
├── STRATEGY.md                  # this document
├── input_files/                 # raw MT5 exports, 7 CSVs
├── phase1_data_foundation.py    ──► results_phase1/
├── phase2_labeling_regimes.py   ──► results_phase2/
├── phase3_model_zoo.py          ──► results_phase3/
├── phase4_signal_risk.py        ──► results_phase4/
└── phase5_backtest.py           ──► results_phase5/
```

Each phase: standalone, re-runnable, writes only to its own results folder, logs
everything, and ends with an explicit **GATE: PASS / FAIL** verdict printed to console
and written to its report.

---

## 12. Current status

| Phase | Status |
|---|---|
| Data acquisition | ✅ `fetch_btcusd_mt5.py` — run, 7 timeframes exported |
| Phase 1 | ✅ Run on live data, **PASS**; 3 defects found and fixed |
| Phase 2 | ✅ Run on live data, 19/20; H4 **confirmed**, H3 **rejected**; 2 fixes applied |
| Phase 3 | ✅ Run twice on live data; **10 defects** found and fixed; self-test 19/19 |
| Phase 4 | ✅ Run on live data — intraday +9.7bp, medium +14.6bp, swing −3.1bp |
| Phase 5 | ✅ Run **three times** — the window cannot resolve a Sharpe gate (§8.6) |
| Live layer | ✅ Built and tested — currently publishes **nothing**, correctly |

**Next action:**

```bat
REM triple the out-of-sample window - the only lever left
REM   in fetch_btcusd_mt5.py: M15 -> {"years": 4}, H1 -> {"years": 6}
python live_brain.py --once --budget conservative
```

Then read the **STATISTICAL POWER** block Phase 5 now prints. If the 95% confidence
interval on a book's Sharpe still includes zero, the run has not answered the question and
no verdict from it should be acted on — in either direction.

I am not going to lower a gate to turn `medium` green. Its 1.35 carries a standard error
of 1.66; the gate it "passed" sits 0.03 standard errors away. Moving the threshold would
change the label on the page and nothing about the account.
