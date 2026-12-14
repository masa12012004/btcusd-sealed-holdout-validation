# BTCUSD — Sealed Holdout, Deflated Sharpe, and Knowing When Your Sample Cannot Answer

Two independent systematic BTCUSD research programmes, built a month apart, using
different data, different horizons and different model families. **Both were
rejected by their own pre-declared gates.**

The more useful of the two conclusions is not "this loses money." It is
**"this sample is too short to tell, and here is the arithmetic proving it."**

[![Python](https://img.shields.io/badge/python-3.10%2B-blue.svg)](https://www.python.org/)
[![Verdict](https://img.shields.io/badge/verdict-FAIL%20·%20do%20not%20deploy-critical.svg)](#study-b--three-books-and-31-gates)
[![Validation](https://img.shields.io/badge/validation-sealed%20holdout%20·%20DSR%20·%20bootstrap-informational.svg)](#validation-methods)
[![License](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)

---

## The finding, in one picture

<p align="center"><img src="multi_book_system/results_phase5/plots/equity_medium_ALL_SEGMENTS.png" width="900" alt="BTCUSD medium book equity by segment: train +457% towering over flat test and validation curves"></p>

That is the `medium` book. **In-sample: +457.2%. Out-of-sample: −3.1% and +5.8%.**

The grey line is what overfitting looks like when you plot it honestly — not a
curve that breaks, a curve that simply never existed outside the window it was
fitted on. Every book in this repository shows the same shape:

| Book | Train | Train Sharpe | **OOS** | **OOS Sharpe** | **DSR** |
|---|---:|---:|---:|---:|---:|
| intraday | +140.5% | 7.92 | **−1.5%** | **−0.31** | **0.001** |
| medium | +457.2% | 8.57 | **+2.6%** | **+0.33** | **0.003** |
| swing | +407.6% | 6.70 | **+20.8%** | **+2.22** | **0.135** |

The deflated Sharpe ratio in that last column accounts for the fact that **464
configurations were searched**. Reporting the best of 464 inflates the winner even
when every configuration is worthless; the DSR is what survives paying for the
search. None of them clear 0.95.

---

## The argument worth reading: *why no amount of re-testing fixes this*

Phase 5 of Study B was run three times on different data windows:

| Book | Run 1 | Run 2 | Run 3 | 95% CI on run 3 |
|---|---:|---:|---:|---|
| intraday | −1.19 | +0.52 | +0.81 | [−1.89, +3.51] |
| medium | **+3.29** | +0.09 | **+1.35** | [−1.89, +4.61] |
| swing | +0.51 | +0.85 | −0.89 | [−3.79, +2.01] |

It is tempting to read the `medium` row as "mostly positive, worth a shot." It is
not three results. **The standard error on a Sharpe ratio over a 0.70-year window
is about 1.5** — so those are one estimate seen three times, and every confidence
interval contains zero.

> **Resolving a true Sharpe of 1.3 from zero at 95% confidence requires ~8.6 years
> of out-of-sample data. This has 0.70.**
>
> Do not fund it — not because it has been shown to lose, but because it has not
> been shown to do anything, and **at this window length it cannot be.**

This is why the system prints `??` (UNDETERMINED) rather than `FAIL` for gates the
sample cannot resolve, and separates *evidence* gates from *preference* gates. A
strategy that fails is different from a question the data cannot answer, and
conflating them is how people talk themselves into funding noise.

### The portfolio curve that still gets rejected

<p align="center"><img src="multi_book_system/results_phase5/plots/00_PORTFOLIO.png" width="900" alt="Combined out-of-sample portfolio: +7.01% return, 3.91% max drawdown, Calmar 2.60 — and still fails its gates"></p>

+7.01% out-of-sample, max drawdown 3.91%, **Calmar 2.60, Sharpe 1.32**. On any
retail forum this is a screenshot that ends the discussion.

It fails anyway, because the Sharpe 95% confidence interval is **[−1.88, +4.53]**
and the profit factor is 1.21 against a required 1.35. A good-looking equity curve
that your own pre-declared gates reject is the single most valuable artefact in
this repository.

---

## Study A — the sealed holdout, opened once

`h1_sealed_holdout/` — 1h BTCUSD, 7 phases, MLP, 8 configurations searched. The H4
segment was **sealed from the start and evaluated exactly once**, at the end.

| | Strategy | Buy & hold |
|---|---:|---:|
| Trades | 284 | — |
| Win rate | 29.6% | — |
| Realised RR | 1.23 | — |
| **Net return** | **−47.13%** | **+30.79%** |
| Max drawdown | −47.1% | −7.8% |
| Sharpe | −15.92 | — |
| Profit factor | 0.515 | — |

### Robustness — three independent ways of asking the same question

<p align="center"><img src="h1_sealed_holdout/phase7_report/cost_stress.png" width="760" alt="Cost stress: net return at 1x, 2x, 3x and 5x modelled transaction costs"></p>

| Test | Result |
|---|---|
| Cost stress 1× / 2× / 3× / 5× | −47.1% / −71.6% / −85.4% / **−97.6%** |
| Block-bootstrap 95% CI on net % | **[−61.6, −27.8]**, P(net > 0) = **0.00** |
| Win-rate 95% CI | [24.5%, 34.9%] |
| **Deflated Sharpe P(skill > 0)** after 8 trials | **0.00** (null SR₀ = 0.087) |

Not a marginal rejection. The bootstrap never produces a positive outcome in any
resample, and the deflated Sharpe probability of skill rounds to zero.

### Walk-forward, and the baselines that did worse

| Policy | Trades | Win % | Net % | Sharpe | Max DD % |
|---|---:|---:|---:|---:|---:|
| Walk-forward, expanding | 942 | 32.2 | **−80.4** | −12.74 | −81.2 |
| Walk-forward, rolling | 944 | 32.2 | **−80.4** | −12.72 | −81.1 |
| Baseline: momentum | 6,174 | 30.7 | **−99.998** | −12.98 | −100.0 |
| Baseline: mean reversion | 2,876 | 28.9 | **−99.68** | −15.70 | −99.7 |
| Baseline: MA crossover | 6,103 | 31.4 | **−99.996** | −12.04 | −100.0 |

Two things fall out of this table. **Expanding and rolling retraining are
indistinguishable** (−80.42% vs −80.38%) — a result worth having, since choosing
between them is a decision many projects agonise over. And **the ML model at −47%
genuinely beat all three naive baselines**, which lost essentially the entire
account. Being better than a baseline that loses 99.998% is not an edge.

---

## Study B — three books and 31 gates

`multi_book_system/` — one shared 24-month window, three horizons (intraday /
medium / swing), a model zoo, event-driven backtest, fractional-Kelly sizing, and a
live brain/executor pair that **publishes nothing when the gates fail**.

### The split protocol, and the leak it closes

> Training sets are purged on **`t1`, not `t0`** — a label that opens before the
> cutoff but closes after it is not known yet, and training on it leaks the future
> into the past.

| Segment | Length | Fitted on |
|---|---|---|
| train | 15 months | itself — **in-sample reference only, never evidence** |
| test | 6 months | train |
| validation | 3 months | expanding over train + test, refit daily, trading one day forward at a time |

And the design limitation stated by the project itself rather than discovered by a
reader: **there is no sealed vault here.** The 15 + 6 + 3 schedule consumes the
whole 2-year window, so validation is the only out-of-sample read. That is a
deliberate trade — a common recent window for all three books, bought at the cost
of an independent final holdout.

### The one rule that separates an honest backtest from a fantasy

| Book | Target | Stop | Time | **Ambiguous** | Avg days held |
|---|---:|---:|---:|---:|---:|
| intraday | 40.3% | 42.3% | 17.3% | **0.0%** | 0.46 |
| medium | 47.5% | 41.9% | 10.6% | **0.0%** | 1.08 |
| swing | 70.3% | 28.1% | 1.6% | **0.0%** | 1.65 |

An *ambiguous* exit is a bar where the stop and the target were both inside the
range. OHLCV cannot resolve which was touched first. **Every one of them is booked
as a stop.** That is the assumption that turns a plausible backtest into a
defensible one, and it is why the ambiguous column reads 0.0% — they have all
already been charged against the strategy.

### Gate summary

31 gates across three books plus the portfolio. Verdict: **FAIL**.

| | intraday | medium | swing |
|---|---|---|---|
| OOS trade count ≥ 30 | ✅ 248 | ✅ 217 | ✅ 64 |
| OOS Sharpe ≥ 1.3 | ❌ −0.31 | ❌ 0.33 | ✅ 2.22 |
| Sharpe 95% CI excludes 0 | ❌ [−2.71, +2.09] | ❌ [−2.09, +2.75] | ❌ [−2.42, +6.88] |
| **DSR > 0.95** | ❌ **0.001** | ❌ **0.003** | ❌ **0.135** |
| OOS max drawdown ≤ 18% | ✅ 5.8% | ✅ 9.1% | ✅ 6.3% |
| OOS profit factor ≥ 1.35 | ❌ 0.95 | ❌ 1.06 | ✅ 2.06 |
| OOS weekly win rate ≥ 58% | ❌ 46.0% | ❌ 46.0% | ❌ 27.3% |
| Bootstrap Sharpe p25 > 0.7 | ❌ −1.11 | ❌ −0.50 | ✅ 1.39 |

The `swing` book passes four of eight and still fails, because its 95% CI spans
[−2.42, +6.88] on **64 trades** and its validation segment contains **5 trades, all
losers**. Passing some gates is not passing.

---

## Validation methods

Applied across both studies:

- **sealed holdout** opened once, never iterated on (Study A)
- **purging on label close (`t1`) plus embargo** — the leak most walk-forwards miss
- **deflated Sharpe ratio**, deflated for the real trial count: 8 in Study A, **464**
  in Study B
- **probabilistic Sharpe ratio** against a null SR₀ estimated from the search
- **block bootstrap** confidence intervals on net return, win rate and Sharpe
- **cost stress** at 1×–5× modelled transaction costs
- **naive baselines** — momentum, mean reversion, MA crossover — through the same
  cost model and the same barriers
- **Monte Carlo max-drawdown percentiles**
- **stress replays** at 3× spread and 2× slippage
- **conservative ambiguous-bar resolution** — every undecidable bar booked as a loss

---

## Reproduce

```bash
git clone https://github.com/masa12012004/btcusd-sealed-holdout-validation.git
cd btcusd-sealed-holdout-validation
pip install -r requirements.txt
```

**Study A — sealed holdout:**

```bash
cd h1_sealed_holdout
python phase1_data.py && python phase2_features.py && python phase3_targets.py
python phase4_baseline.py && python phase5_models.py
python phase6_walkforward.py && python phase7_report.py   # opens the H4 seal, once
```

**Study B — three books:**

```bash
cd multi_book_system
python live_brain.py --once --budget conservative   # fetch -> phase1..5 -> live gates
cat live/current.json                               # what it decided to enable
python live_executor.py                             # DRY RUN by default
```

`live_brain.py` runs the full pipeline and then applies the live gates. **If no book
passes it publishes nothing and says so — that is correct behaviour, not a failure.**
The brain and the executor are deliberately separate processes: *a process that can
retrain and also send orders will eventually send an order it should not have.*

Market data is fetched from MetaTrader 5 and **not redistributed here**.

---

## Hard limitations

Stated by the projects themselves, before any reader could raise them:

1. **OHLCV cannot resolve intrabar order.** Same-bar target/stop hits are counted as
   stops throughout (conservative, and the reason the ambiguous column is 0.0%).
2. **No funding rate, no order-book depth, no exchange-wide volume.** Not modelled,
   and deliberately not fabricated.
3. **Leverage amplifies the same edge and the same drawdown.** ₹10,000 at up to 10×
   does not create edge; the sealed holdout lost 47% of the account either way.
4. **A high win rate on few trades is not proof.** Trust the bootstrap CI and the
   deflated Sharpe, not the headline.
5. **Phase 2 artefacts in Study B are taken as given.** CUSUM sampling, barrier
   placement and HMM regime labels were computed once over the full history. The
   barriers use only trailing volatility at `t0`, but the regime posterior is a
   full-sample fit, **so residual optimism cannot be ruled out** on the segment
   results.
6. **Study B's swing book has ~4,400 H4 bars and ~420 effective observations.**
   Severely undersized for what is being asked of it.
7. **India VDA tax (30% plus applicable TDS and surcharge) is not assumed exempt**
   for any INR-settled BTC future. That is a question for a qualified CA, not a
   backtest.

### What I would check first, as a reviewer

**(a)** Study B's full-sample HMM regime posterior (limitation 5) — it is the one
acknowledged optimism channel, and quantifying it would change how the segment
results read. **(b)** Whether Study A's −47% sealed holdout is distinguishable from
its own walk-forward −80%, since the two disagree by more than the bootstrap CI
width suggests they should. **(c)** The swing book's validation segment: 5 trades is
not a sample, and treating its +20.8% OOS as meaningfully different from the other
two books is not supported.

---

## Repository layout

```
.
├── h1_sealed_holdout/          Study A — 1h BTCUSD, H4 segment sealed and opened once
│   ├── phase1_data.py … phase7_report.py
│   ├── phase6_walkforward/     walk-forward metrics, equity, regime plots
│   └── phase7_report/          sealed-holdout metrics, robustness, cost stress
├── multi_book_system/          Study B — intraday / medium / swing, 464 trials
│   ├── phase1_data_foundation.py … phase5_backtest.py
│   ├── live_brain.py           retrains and decides what may trade
│   ├── live_executor.py        separate process; dry-run by default
│   ├── RUNBOOK.md              operational guide — read section 0 first
│   ├── STRATEGY.md             full strategy specification
│   └── results_phase5/         gate table, per-segment results, plots
└── docs/
    └── OOS_RETEST_FINDINGS.md  why a fresh re-test cannot settle the question
```

Reports, metrics, gate tables and figures are committed so every number above is
checkable without running anything. Price data, parquet trade tapes and fitted
models are gitignored.

## License

MIT — see [LICENSE](LICENSE).

**Not investment advice, and explicitly not a deployable strategy.** Both studies
conclude FAIL. Live execution is disabled in both codebases, and the live brain
publishes nothing when its gates do not pass.
