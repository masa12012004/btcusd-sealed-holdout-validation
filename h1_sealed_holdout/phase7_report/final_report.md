# Phase 7 -- Final Risk, Robustness & Sealed Holdout

**Model:** `mlp`  |  **Configs tried (multiplicity):** 8

## Sealed H4 holdout (evaluated once)
- Trades: 284 | Win rate: 29.6% | Realized RR: 1.2260984932597112
- Net: **-47.13%** vs buy&hold 30.79% -> does NOT beat buy&hold
- Max drawdown: -47.1% | Sharpe: -15.92 | Profit factor: 0.5149613671690788

## Robustness
- Cost stress (1x..5x): net% = [-47.1, -71.6, -85.4, -97.6] -> breaks down under higher costs
- Block-bootstrap 95% CI net%: [-61.6, -27.8], P(net>0) = 0.00
- Win-rate 95% CI: [24.5%, 34.9%]
- Deflated Sharpe P(skill>0) after 8 trials: **0.00** (null SR0=0.087)

## Verdict
- The sealed-holdout evidence is **not strong enough** to claim a durable edge (fails to beat buy&hold, or breaks under costs, or deflated-Sharpe skill probability is low). This is the honest and expected outcome for 1h BTCUSD from OHLCV alone; do NOT deploy.

## Hard limitations (read before risking money)
- OHLCV cannot resolve intrabar TP/SL order; same-bar hits counted as stops (conservative).
- No funding, no order-book depth, no exchange-wide volume -- not modelled, not fabricated.
- ₹10,000 at up to 10x: leverage amplifies the SAME edge and the SAME drawdown; it does not create edge.
- A high win rate on few trades is not proof; trust the bootstrap CI and deflated Sharpe.
- India VDA tax (30% + applicable TDS/surcharge) is NOT assumed exempt for any INR-settled BTC future; get a written opinion from a qualified CA before live trading.
- Live execution stays disabled. Paper-trade on fresh data and reconcile with these numbers first.