# Out-of-sample re-test of `btcusd_final` — findings & how to reproduce

**Question asked:** take `btcusd_final`'s medium/swing books as they are and test them
on data they have never seen — does the thin edge survive out of sample?

**Short answer:** the test you want *is already the thing this system does every cycle*,
and across three independent windows the result is **statistically indistinguishable from
zero**. A fresh re-test is worth running (use `oos_retest.bat`), but by the author's own
arithmetic it cannot settle the question at this sample size. **Do not deploy real money.**

---

## 1. Why this couldn't be run here, and where it must run

`btcusd_final`'s input data on disk (`input_files\BTCUSD_H1.csv`) ends **2026-09-04**, the
same day its latest model bundle was built. The only data the current models have *not*
seen lives in MT5 on your Windows box. So a faithful OOS read can only be produced there,
by its own code — which is exactly what `oos_retest.bat` triggers (`live_brain.py --once`:
fetch to now → phase1..5 → gates). Re-implementing the scorer anywhere else would
introduce train/serve skew, the precise bug `fit_deployment_heads.py` exists to fix.

## 2. What the existing evidence already says

### 2a. The latest bundle (2026-09-03) — only `medium` was enabled
| Book | Trades | Sharpe | PF | Net/trade | MaxDD | DSR | P(SR>0) | Enabled? |
|---|--:|--:|--:|--:|--:|--:|--:|:--:|
| intraday | 262 | 0.48 | 1.08 | +0.05% | 5.5% | 0.004 | 0.68 | ❌ |
| **medium** | 160 | **1.75** | **1.30** | **+0.26%** | 4.9% | **0.065** | 0.92 | ✅ |
| swing | 116 | 1.32 | 1.30 | +0.38% | 7.5% | 0.018 | 0.91 | ❌ (DSR<0.02) |

Even the "winner" (medium) clears the *live* gates only barely: DSR 0.065 means that after
deflating for the 496 configurations searched, the probability this Sharpe reflects real
skill is ~6.5%. The live gates (DSR≥0.02) are deliberately looser than the Phase-5 ship
gates (DSR>0.95), which **all three books fail**.

### 2b. The same book re-run on three different windows (from the RUNBOOK)
| Book | Run 1 | Run 2 | Run 3 | 95% CI (run 3) |
|---|--:|--:|--:|---|
| intraday | −1.19 | +0.52 | +0.81 | [−1.89, +3.51] |
| medium | **+3.29** | **+0.09** | **+1.35** | [−1.89, +4.61] |
| swing | +0.51 | +0.85 | −0.89 | [−3.79, +2.01] |

These are not three results — they are **one estimate seen three times**, with a standard
error on Sharpe of ~1.5 over a 0.7-year window. Every confidence interval includes zero.

### 2c. The author's own conclusion (RUNBOOK §0, verbatim intent)
> Resolving a true Sharpe of 1.3 from zero at 95% confidence needs **~8.6 years** of
> out-of-sample data. This has **0.70**. … Do not fund this — not because it has been shown
> to lose, but because it has not been shown to do anything, and at this window length it
> cannot be.

## 3. What a fresh re-test adds (and what it can't)

`oos_retest.bat` runs one more honest cycle on data through today. Useful, because:
- It scores the frozen logic on ~5 weeks of genuinely new bars (Sept 4 → now).
- `medium` trades ~4/week, so this adds ~20 OOS trades.

But 20 trades moves the Sharpe standard error by almost nothing. To separate a true
Sharpe of ~1.3 from zero you need **years**, not weeks. So:
- **A good result does not confirm an edge** — it is consistent with luck.
- **A bad result is more informative** — if the live decay warnings fire or `medium` stops
  passing its own gates, that is real evidence against it.

## 4. The honest path forward (what "deploy" should mean here)

1. Run `oos_retest.bat` now for a fresh read; then let `live_brain.py --interval-hours 12`
   keep running so the walk-forward evidence accumulates.
2. Keep `live_executor.py` in **dry-run / demo** (its default). The RUNBOOK's own staged
   plan is: dry-run ≥1 week → demo at `--risk-scale 0.25` for ≥1 month → only then consider
   real money, and only if demo matches the backtest.
3. Treat the deciding number as the **demo track record over months**, not any backtest.

Deploying real capital now would contradict both systems' own evidence. The scientifically
correct state for this strategy today is: **keep collecting forward data, risk nothing.**

## 5. Reproduce
```bat
cd h1_sealed_holdout
.\oos_retest.bat
```
Reads `multi_book_system`, runs its pipeline on fresh MT5 data, prints the new gate
verdict. Interpretation: this file.
