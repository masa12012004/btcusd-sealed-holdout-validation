# Phase 5 - Event-Driven Backtest & Walk-Forward Validation

**Run:** 2026-10-10T19:07:50 · **Runtime:** 1461s


## Ship verdict: **FAIL**

| Gate | Value | Required | Result |
|---|---|---|---|
| intraday: OOS trade count | 248 | >= 30 | PASS |
| intraday: OOS Sharpe | -0.31 | >= 1.3 | FAIL |
| intraday: Sharpe 95% CI excludes 0 | [-2.71, +2.09] | lower bound > 0 | FAIL |
| intraday: DSR | 0.001 | > 0.95 | FAIL |
| intraday: OOS max drawdown | 5.83% | <= 18% | PASS |
| intraday: OOS profit factor | 0.95 | >= 1.35 | FAIL |
| intraday: OOS weekly win rate | 46.0% | >= 58% | FAIL |
| intraday: bootstrap Sharpe p25 | -1.1116 | > 0.7 | FAIL |
| medium: OOS trade count | 217 | >= 30 | PASS |
| medium: OOS Sharpe | 0.33 | >= 1.3 | FAIL |
| medium: Sharpe 95% CI excludes 0 | [-2.09, +2.75] | lower bound > 0 | FAIL |
| medium: DSR | 0.003 | > 0.95 | FAIL |
| medium: OOS max drawdown | 9.07% | <= 18% | PASS |
| medium: OOS profit factor | 1.06 | >= 1.35 | FAIL |
| medium: OOS weekly win rate | 46.0% | >= 58% | FAIL |
| medium: bootstrap Sharpe p25 | -0.5006 | > 0.7 | FAIL |
| swing: OOS trade count | 64 | >= 30 | PASS |
| swing: OOS Sharpe | 2.22 | >= 1.3 | PASS |
| swing: Sharpe 95% CI excludes 0 | [-2.42, +6.88] | lower bound > 0 | FAIL |
| swing: DSR | 0.135 | > 0.95 | FAIL |
| swing: OOS max drawdown | 6.29% | <= 18% | PASS |
| swing: OOS profit factor | 2.06 | >= 1.35 | PASS |
| swing: OOS weekly win rate | 27.3% | >= 58% | FAIL |
| swing: bootstrap Sharpe p25 | 1.3889 | > 0.7 | PASS |
| PORTFOLIO: total return | +7.01% | > 0% | PASS |
| PORTFOLIO: max drawdown | 3.91% | <= 18% | PASS |
| PORTFOLIO: Sharpe | 1.32 | >= 1.3 | PASS |
| PORTFOLIO: Sharpe 95% CI excludes 0 | [-1.88, +4.53] | lower bound > 0 | FAIL |
| PORTFOLIO: profit factor | 1.21 | >= 1.35 | FAIL |
| combined trades/week (OOS) | 14.86 | >= 8.0 | PASS |

## 1. The split protocol

Development events are cut chronologically; each segment is scored by a model fitted only on data whose **labels had closed** before that segment opened. Training sets are purged on `t1`, not `t0` - a label that opens before the cutoff but closes after it is not known yet, and training on it leaks the future into the past.

| Segment | Length | Fitted on |
|---|---|---|
| train | 15 months | itself - **in-sample reference only, never evidence** |
| test | 6 months | train |
| **validation** | 3 months | expanding window over train + test, refit every 1 day(s), trading one day forward at a time |

> **There is no sealed vault in this design.** The 15 + 6 + 3 month schedule consumes the entire 2-year window, so the validation segment is the only out-of-sample read and it is used once. That is a deliberate trade-off: a common recent window for all three books, bought at the cost of an independent final holdout. Treat the validation number accordingly - it is an honest walk-forward, not an untouched holdout.


## 2. Results by segment


**intraday**

| Segment | Trades | /week | Net %/trade | Total return % | PF | Sharpe | **MaxDD %** | Calmar | Hit | Weekly win |
|---|---|---|---|---|---|---|---|---|---|---|
| train | 402 | 6.27 | +1.356% | +140.48% | 10.57 | 7.92 | **2.61%** | 39.99 | 87.6% | 83.1% |
| test | 167 | 6.92 | -0.099% | -2.69% | 0.87 | -0.88 | **4.46%** | -1.28 | 47.3% | 56.0% |
| validation | 81 | 7.27 | +0.092% | +1.19% | 1.15 | 0.72 | **1.71%** | 3.31 | 50.6% | 25.0% |
| **OOS (test+validation)** | **248** | 6.83 | **-0.037%** | **-1.53%** | **0.95** | **-0.31** | **5.83%** | -0.38 | 48.4% | 46.0% |

**medium**

| Segment | Trades | /week | Net %/trade | Total return % | PF | Sharpe | **MaxDD %** | Calmar | Hit | Weekly win |
|---|---|---|---|---|---|---|---|---|---|---|
| train | 321 | 5.11 | +2.353% | +457.16% | 44.72 | 8.57 | **0.67%** | 469.77 | 95.0% | 84.4% |
| test | 154 | 6.61 | -0.082% | -3.05% | 0.93 | -0.51 | **8.55%** | -0.79 | 49.4% | 50.0% |
| validation | 63 | 5.96 | +0.398% | +5.82% | 1.51 | 2.00 | **3.81%** | 8.44 | 57.1% | 41.7% |
| **OOS (test+validation)** | **217** | 6.05 | **+0.058%** | **+2.59%** | **1.06** | **0.33** | **9.07%** | 0.42 | 51.6% | 46.0% |

**swing**

| Segment | Trades | /week | Net %/trade | Total return % | PF | Sharpe | **MaxDD %** | Calmar | Hit | Weekly win |
|---|---|---|---|---|---|---|---|---|---|---|
| train | 182 | 2.92 | +2.491% | +407.60% | 36.29 | 6.70 | **1.12%** | 256.93 | 96.7% | 62.9% |
| test | 59 | 2.93 | +1.067% | +25.16% | 2.56 | 3.41 | **5.18%** | 15.24 | 76.3% | 42.9% |
| validation | 5 | 1.94 | -1.971% | -3.50% | 0.00 | -12.46 | **3.50%** | -14.70 | 0.0% | 0.0% |
| **OOS (test+validation)** | **64** | 1.98 | **+0.830%** | **+20.77%** | **2.06** | **2.22** | **6.29%** | 5.67 | 70.3% | 27.3% |

> The TRAIN row is in-sample and is printed only so the decay from it to the later segments is visible. It is not evidence of anything.


## 3. Exit mix - where the money actually comes from

| Book | Target | Stop | Time | Ambiguous (pessimistic) | Avg days held |
|---|---|---|---|---|---|
| intraday | 40.3% | 42.3% | 17.3% | 0.0% | 0.46 |
| medium | 47.5% | 41.9% | 10.6% | 0.0% | 1.08 |
| swing | 70.3% | 28.1% | 1.6% | 0.0% | 1.65 |

*Ambiguous exits are bars where the stop and the target were both inside the range; every one of them is booked as a stop. That is the single rule that separates an honest backtest from a fantasy.*


## 4. Statistical validation

| Book | Sharpe (ann) | PSR | **DSR** | Trials | Bootstrap Sharpe p05/p50/p95 | P(SR>0) | MC MaxDD p95 |
|---|---|---|---|---|---|---|---|
| intraday | -0.31 | 0.400 | **0.001** | 464 | -2.22 / -0.33 / 1.46 | 39.3% | 8.8% |
| medium | 0.33 | 0.608 | **0.003** | 464 | -1.75 / 0.30 / 2.25 | 60.4% | 13.4% |
| swing | 2.23 | 0.973 | **0.135** | 464 | 0.07 / 2.22 / 4.10 | 95.4% | 7.7% |

*The DSR deflates the observed Sharpe by the expected maximum of the Phase 3 search. Testing many configurations and reporting the best inflates the winner even when every configuration is worthless; the DSR is what survives paying for that search.*


## 5. Stress replays (3x spread, 2x slippage)

| Book | Window | Trades | Net %/trade | PF | MaxDD % |
|---|---|---|---|---|---|
| intraday | 2024_h2 | 84 | +1.423% | 5.92 | 2.32% |
| medium | 2024_h2 | 64 | +2.967% | 97.06 | 0.30% |
| swing | 2024_h2 | 11 | +4.871% | nan | -0.00% |

## 6. Decay: development -> sealed vault

| Book | OOS net %/trade | Vault net %/trade | Decay | OOS Sharpe | Vault Sharpe | OOS MaxDD % | Vault MaxDD % |
|---|---|---|---|---|---|---|---|

*A vault result that decays more than ~35% from the development read should be treated as selection, not skill.*


## 7. What this run does and does not establish

- The model is refit on strictly prior data in every segment, and training sets are purged on label close. The walk-forward segment retrains and trades forward one day at a time.

- **All three books share one 24-month window.** The previous build ran swing on 8 years of H4 and intraday on 2 years of M15; swing then decayed from +353% in sample to -17% out of sample because it had been trained on 2018-2022 and asked to trade 2022-2026. A common recent window removes that mismatch, at the cost of sample size - severely so on H4, which has only ~4,400 bars and ~420 effective observations.

- **Phase 2 artefacts are taken as given.** The CUSUM sampling, barrier placement and HMM regime labels were computed once over the full history. The barriers use only trailing volatility at `t0`, but the regime posterior is a full-sample fit, so a residual optimism cannot be ruled out on the segment results. **The vault is the clean read.**

- Costs are the broker's own per-bar spread plus modelled slippage, commission and financing, charged at both fills.

- Sizing follows the Phase 4 policy (fractional Kelly 0.25, risk 0.25%-1.00% of equity per trade).
