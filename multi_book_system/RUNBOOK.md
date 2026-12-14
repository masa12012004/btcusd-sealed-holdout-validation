# RUNBOOK — running the brain and the executor

**Read section 0 before anything else.**

---

## 0. Where this system actually stands — READ THIS

Phase 5 has been run **three times**. Same code, different data windows:

| Book | Run 1 | Run 2 | Run 3 | 95% CI on run 3 |
|---|---|---|---|---|
| intraday | −1.19 | +0.52 | +0.81 | [−1.89, +3.51] |
| medium | **+3.29** | +0.09 | **+1.35** | [−1.89, +4.61] |
| swing | +0.51 | +0.85 | −0.89 | [−3.79, +2.01] |

Every interval includes zero. The standard error on a Sharpe ratio over a 0.7-year window
is about **1.5** — so all three numbers for `medium` are the same estimate seen three
times, not three different results.

**Resolving a true Sharpe of 1.3 from zero at 95% confidence needs ~8.6 years of
out-of-sample data. This has 0.70.**

So `live_brain.py` publishes nothing and `live_executor.py` has nothing to trade. Phase 5
now prints `??` (UNDETERMINED) rather than FAIL for gates the sample cannot resolve, and
separates *evidence* gates from *preference* gates.

**Do not fund this.** Not because it has been shown to lose — because it has not been
shown to do anything, and at this window length it cannot be.

## 1. Install

64-bit Python on the Windows box where MT5 runs.

```bat
cd multi_book_system
pip install MetaTrader5 numpy pandas pyarrow scipy scikit-learn joblib matplotlib
pip install lightgbm xgboost catboost statsmodels
```

In MetaTrader 5: **Tools → Options → Charts → Max bars in chart → Unlimited**, and make
sure the **AutoTrading** button in the toolbar is green. The executor logs a warning if
`trade_allowed` is false, which is almost always that button.

---

## 2. First run — always in this order

```bat
cd multi_book_system

REM 1. one full training cycle. 1.5-3 hours. Publishes live\current.json.
python live_brain.py --once --budget conservative

REM 2. confirm what it decided to enable
type live\current.json

REM 3. start the executor in DRY RUN and watch it for a full day
python live_executor.py
```

`live_brain.py --once` runs fetch → phase1 → phase2 → phase3 → phase4 → phase5, then
applies the live gates. If **no** book passes it publishes nothing and says so; that is
the correct behaviour, not a failure.

---

## 3. Running both together

They are separate processes on purpose: a process that can retrain and also send orders
will eventually send an order it should not have.

### Two terminals (start here)

```bat
REM --- terminal 1: the brain, retrains every 12 hours, forever ---
cd multi_book_system
python live_brain.py --interval-hours 12

REM --- terminal 2: the executor, DRY RUN ---
cd multi_book_system
python live_executor.py --poll-seconds 20
```

### One click

Save as `run_all.bat`:

```bat
@echo off
cd /d multi_book_system
start "BRAIN"    cmd /k python live_brain.py --interval-hours 12
timeout /t 10 >nul
start "EXECUTOR" cmd /k python live_executor.py --poll-seconds 20
echo Both started. Close either window to stop that process.
```

### As Windows services (once you trust it)

`live_brain.py` and `live_executor.py` both handle Ctrl-C and SIGTERM cleanly, so
[NSSM](https://nssm.cc) works directly:

```bat
nssm install QuantBrain    "python" "multi_book_system\live_brain.py --interval-hours 12"
nssm install QuantExecutor "python" "multi_book_system\live_executor.py"
nssm set QuantBrain    AppDirectory multi_book_system
nssm set QuantExecutor AppDirectory multi_book_system
nssm start QuantBrain
nssm start QuantExecutor
```

The executor **does not need restarting** when the brain publishes. It notices
`live/current.json` changed and hot-loads the new bundle mid-loop.

---

## 4. Going live (demo first)

```bat
REM demo account
python live_executor.py --live --i-understand-live-risk

REM real money - only after a demo track record you actually trust
python live_executor.py --live --i-understand-live-risk --allow-real-money --risk-scale 0.25
```

`--risk-scale 0.25` quarters every position. Start there. It is one number and it is the
easiest thing in this system to get wrong in the expensive direction.

---

## 5. What each process does

### `live_brain.py` — retrains and decides what may trade

| | |
|---|---|
| Every | 12 h (`--interval-hours`) |
| Reads | MT5 (fresh bars), all five phase scripts |
| Writes | `live/bundles/<UTC stamp>/`, `live/current.json`, `live/brain.log`, `live/cycles.jsonl` |
| Publishes a book only if | OOS trades ≥ 30, Sharpe ≥ 1.0, PF ≥ 1.20, MaxDD ≤ 15%, net/trade > 0, bootstrap Sharpe p25 > 0.5, P(SR>0) ≥ 0.90, DSR ≥ 0.10 |

If a phase crashes, the cycle aborts and **the previous bundle stays live**. If no book
passes, nothing is published and the old bundle goes stale — at which point the executor
stops opening new positions on its own.

Useful flags:

```bat
python live_brain.py --once --dry-run          REM train, judge, publish nothing
python live_brain.py --once --no-fetch         REM reuse input_files, skip MT5 download
python live_brain.py --budget fast             REM ~8 min/book instead of ~25
python live_brain.py --min-sharpe 1.5          REM stricter live gate
python live_brain.py --broker-utc-offset 3     REM if your broker is not on UTC
```

### `live_executor.py` — places the orders

| | |
|---|---|
| Loop | every 20 s (`--poll-seconds`) |
| Acts on | **closed** base-timeframe bars only, one decision per bar per book |
| Reads | `live/current.json` → the bundle; MT5 for bars, ticks, positions |
| Writes | `live/executor.log`, `live/trade_journal.jsonl`, `live/executor_state.json` |
| Touches | only positions carrying its own magic numbers (`intraday` 770115, `medium` 770160, `swing` 770240) |

Features are computed by **importing Phase 1 and calling it**, not by re-implementing it.
That is what stops train/serve skew — including the availability contract that prevents a
higher-timeframe bar being used before it has closed.

Stops and targets are placed at **the same barriers the model was trained on**
(`± k · σ_t · √h` from trailing volatility). The model was trained to answer "is the
profit barrier touched before the stop barrier"; any other stop distance asks it a
question it has never seen.

---

## 5b. What each 12-hour retrain actually consumes

The loop is now closed. Every cycle takes in the latest market data **and** what the
system's own orders actually did.

```
  fetch  ──► rolling window to the newest bar  (M15 2y, H1 4y, H4 8y, D1/W1 10y)
    │
    ├─ freshness assertion: newest bar must be < 24h old, else the cycle ABORTS
    │     (a silent MT5 failure would otherwise retrain on stale data and publish
    │      a bundle that looks current)
    │
  live/trade_journal.jsonl ──► closed trades with real fills
    │
    ├─ realised slippage ──► --slippage-kappa into Phase 4 and Phase 5
    │     replaces the guessed 0.03. Needs >= 25 closed trades; below that the
    │     modelled default stands and the log says so.
    │
    └─ live net/trade vs backtest ──► LIVE DECAY warnings
    │
  phase1 ─► phase2 ─► phase3 ─► phase4 ─► phase5 ─► gates ─► publish
```

**Cadence.** The schedule is anchored on the START of each cycle, so "every 12 hours"
is true. It previously slept 12h *after* a cycle finished, which made a 3-hour retrain
run every 15 hours and walk around the clock. If a cycle ever overruns the interval the
next one starts immediately, and cycles never overlap.

**Why slippage feedback matters more than it sounds.** Phases 4 and 5 charge
`kappa * bar_volatility` per fill. STRATEGY.md calls slippage "the softest input here",
and the break-even cost multiple is only ~2.5x — so a wrong kappa is one of the few
assumptions that can flip the sign of the entire system. Measuring it from real fills is
the difference between a backtest that is calibrated and one that is merely plausible.

**What the executor now records.** The journal used to hold entries only. It now also
writes a `close` record per position, reconciled by ticket against MT5's own deal
history, so broker-side closes (stop, target, margin) are captured identically to ones
the executor initiated: entry and exit price, realised profit, commission, swap, holding
time, exit reason, and slippage versus the intended entry.

## 6. Kill switches

All checked before every order, all hard.

| Switch | Default | Behaviour |
|---|---|---|
| Stale bundle | 36 h | stop opening — means the brain has died |
| Daily loss limit | −3% | stop opening for the rest of the UTC day |
| Drawdown throttle | −10% | size × 0.5 |
| Drawdown throttle (hard) | −15% | size × 0.25 |
| **Drawdown halt** | **−18%** | **stop opening entirely** |
| Max positions | 2/book, 4 total | |
| Max gross exposure | 2× equity | |
| Spread guard | 2.5× the bundle's median spread | stand down this bar |
| Free margin | 40% | refuse |

The drawdown throttle is the one risk control that bounds drawdown **without needing any
forecast to be right**. STRATEGY.md specified it in section 1 and no phase ever
implemented it. It costs return during a recovery. It is worth it.

Existing positions are never force-closed by a kill switch — their stops and targets are
already with the broker. The switches stop *new* risk.

---

## 7. Daily checks

```bat
REM did the brain retrain, and what did it decide?
type live\current.json
powershell -c "Get-Content live\brain.log -Tail 40"

REM what has the executor done?
powershell -c "Get-Content live\executor.log -Tail 60"
powershell -c "Get-Content live\trade_journal.jsonl -Tail 20"
```

Watch for:

* `NOT OPENING: model bundle is stale` → the brain is dead. Restart it.
* `no trade: edge below the cost floor` repeatedly → normal. The system declines more
  signals than it takes, by design.
* `X lots would risk more than N% of equity` → your account is too small for the current
  stop distance. The message prints the equity that setup needs.
* `LIVE LEAKAGE AUDIT FAILED` → stop everything and tell me. This should be impossible.

---

## 8. Stopping

Ctrl-C in either window; both finish the current pass and exit cleanly. **Open positions
are left alone** — their stops and targets live on the broker, not in this process. To
flatten, close them in MT5 yourself.

---

## 9. Troubleshooting

| Symptom | Cause | Fix |
|---|---|---|
| `mt5.initialize failed` | terminal closed or not logged in | open MT5, log in, retry |
| `account_info() returned None` | not logged in | log in |
| `trade_allowed=False` | AutoTrading is off | click the AutoTrading button |
| `no live/current.json` | brain has not published yet | `python live_brain.py --once` |
| `NO BOOK PASSED THE LIVE GATES` | walk-forward found no edge this cycle | correct behaviour — do not lower the gates to make it trade |
| Executor silent for hours | no bar closed yet | `medium` is H1: at most 24 decisions a day |
| `ORDER REJECTED retcode=10016` | invalid stops | broker's `trade_stops_level` is wide; the executor already clamps, but check the symbol spec |
| `ORDER REJECTED retcode=10019` | not enough money | lower `--risk-scale` or fund the account |
| Volume always 0 | account too small | see the equity figure in the warning |

---

## 10. The order I would actually do this in

1. `python live_brain.py --once` — confirm it publishes, read which books it enabled.
2. `python live_executor.py` — **dry run for at least a week.** Compare
   `trade_journal.jsonl` against what Phase 5 said to expect: `medium` should produce
   roughly **3–4 trades per week**. Wildly more or fewer means live and backtest have
   diverged and something is wrong.
3. Demo, `--live --i-understand-live-risk --risk-scale 0.25`, for a month or more.
   ~125 OOS trades is what the entire edge claim rests on; a month of demo adds ~15.
4. Only then consider real money, and only if the demo period looks like the backtest.

If demo does not resemble the backtest, the backtest was wrong. That is worth finding
out for free.
