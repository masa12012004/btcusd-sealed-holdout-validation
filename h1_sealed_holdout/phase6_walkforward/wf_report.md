# Phase 6 -- Walk-Forward & Regimes

Model `mlp` | eval region H1..H3 (H4 sealed) | retrain every 168 bars

| Policy | Trades | Win% | Net% | PF | MaxDD% | Sharpe |
|---|--:|--:|--:|--:|--:|--:|
| expanding | 942 | 32.2 | -80.4 | 0.6348219592425277 | -81.2 | -12.74 |
| rolling | 944 | 32.2 | -80.4 | 0.6355130423351489 | -81.1 | -12.72 |

## Per-regime (expanding policy)
| Regime | Trades | Win% | Net PnL |
|---|--:|--:|--:|

## Reading
- Neither retraining policy is assumed superior; compare net/Sharpe/DD above.
- If one regime holds all the edge, a regime filter is justified (tested, not assumed).
- Walk-forward retrains only on resolved-label data behind purge+embargo; no future leakage.
- KMeans regimes are a pragmatic proxy; a Gaussian HMM is the richer, heavier alternative.