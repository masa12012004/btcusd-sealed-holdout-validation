#!/usr/bin/env python3
"""
PHASE 4 -- BASELINES & EXECUTION-AWARE BACKTEST ENGINE
======================================================
Establishes the honest yardstick: can simple rules make net money after costs?
A model in Phase 5+ must beat these and buy&hold to justify its complexity.

This file ALSO exports the reusable backtest + metrics used by phases 5/6/7
(`from phase4_baseline import backtest, trade_metrics`). Keeping one engine means
every phase prices trades identically.

Execution model (deliberately pessimistic):
  * Decision uses info at close of bar t; ENTRY fills at bar t+1 OPEN.
  * Exits via triple barrier (TP/SL in sigma units) or vertical barrier (H bars).
  * Same-bar TP & SL  -> treated as STOP (worst case).
  * Costs: taker fee + slippage charged on BOTH entry and exit notional.
  * Position size from fixed fractional risk: size = (risk_frac*equity)/stop_dist.
  * Leverage capped; funding ignored unless you extend it (documented limitation).

Inputs  : phase3_targets/dataset.csv
Outputs (-> phase4_baseline/):
    baseline_trades.csv     every baseline's trades
    baseline_metrics.json   metrics per baseline + buy&hold
    baseline_report.md      (md)
    baseline_equity.png     equity curves (png)
"""
import argparse, json, os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUTDIR = "phase4_baseline"


# --------------------------------------------------------------------------- #
# Reusable engine (imported by later phases)
# --------------------------------------------------------------------------- #
def backtest(df, signal, k_tp=2.0, k_sl=1.0, sigma_col="ewma_vol", H=24,
             fee=0.0004, slippage=0.0002, risk_frac=0.005, capital=10000.0,
             max_leverage=10.0, allow_short=True, cooldown=True):
    """
    df     : must have open/high/low/close + sigma_col, index 0..n-1 chronological.
    signal : array-like length n, values in {+1 (long), -1 (short), 0 (flat)},
             interpreted at the CLOSE of each bar.
    Returns (trades_df, equity_array, metrics_dict). equity_array is per-trade.
    """
    o = df["open"].values; h = df["high"].values; l = df["low"].values; c = df["close"].values
    sig_v = df[sigma_col].values
    n = len(df); s = np.asarray(signal, dtype=float)
    equity = capital; eq_curve = [capital]
    trades = []
    t = 0
    while t < n - 1:
        side = s[t]
        if side == 0 or (side < 0 and not allow_short):
            t += 1; continue
        sigma = sig_v[t]
        entry_i = t + 1
        if entry_i >= n or not np.isfinite(sigma) or sigma <= 0:
            t += 1; continue
        entry_raw = o[entry_i]
        # slippage worsens entry
        entry = entry_raw * (1 + slippage) if side > 0 else entry_raw * (1 - slippage)
        if side > 0:
            tp = entry * np.exp(k_tp * sigma); sl = entry * np.exp(-k_sl * sigma)
        else:
            tp = entry * np.exp(-k_tp * sigma); sl = entry * np.exp(k_sl * sigma)
        stop_dist = abs(entry - sl)
        if stop_dist <= 0:
            t += 1; continue
        # position sizing: risk a fixed fraction of equity to the stop
        risk_cash = risk_frac * equity
        size = risk_cash / stop_dist                      # units of BTC
        notional = size * entry
        if notional > max_leverage * equity:              # leverage cap
            size = max_leverage * equity / entry; notional = size * entry

        last = min(entry_i + H - 1, n - 1); exit_i = last; exit_px = c[last]; outcome = "timeout"
        for j in range(entry_i, last + 1):
            if side > 0:
                hit_sl = l[j] <= sl; hit_tp = h[j] >= tp
            else:
                hit_sl = h[j] >= sl; hit_tp = l[j] <= tp
            if hit_sl and hit_tp:
                exit_i, exit_px, outcome = j, sl, "stop"; break   # conservative
            if hit_sl:
                exit_i, exit_px, outcome = j, sl, "stop"; break
            if hit_tp:
                exit_i, exit_px, outcome = j, tp, "target"; break
        # slippage worsens exit
        exit_fill = exit_px * (1 - slippage) if side > 0 else exit_px * (1 + slippage)
        gross = size * (exit_fill - entry) * (1 if side > 0 else -1)
        costs = fee * notional + fee * (size * exit_fill)
        pnl = gross - costs
        equity += pnl; eq_curve.append(equity)
        trades.append({"entry_i": int(entry_i), "exit_i": int(exit_i),
                       "side": "long" if side > 0 else "short", "outcome": outcome,
                       "entry": float(entry), "exit": float(exit_fill),
                       "size": float(size), "notional": float(notional),
                       "gross": float(gross), "costs": float(costs), "pnl": float(pnl),
                       "equity": float(equity), "bars_held": int(exit_i - entry_i + 1)})
        t = exit_i + 1 if cooldown else t + 1
        if equity <= 0:
            break
    tdf = pd.DataFrame(trades)
    return tdf, np.array(eq_curve), trade_metrics(tdf, np.array(eq_curve), capital, H)


def trade_metrics(tdf, eq, capital, H, bars_per_year=24*365):
    if tdf is None or len(tdf) == 0:
        return {"trades": 0, "note": "no trades"}
    pnl = tdf["pnl"].values
    wins = pnl[pnl > 0]; losses = pnl[pnl < 0]
    wr = len(wins) / len(pnl)
    avg_w = wins.mean() if len(wins) else 0.0
    avg_l = abs(losses.mean()) if len(losses) else 0.0
    pf = wins.sum() / abs(losses.sum()) if losses.sum() != 0 else np.inf
    net = eq[-1] - capital
    ret = np.diff(eq) / eq[:-1]
    # annualise per-trade returns by average holding time
    avg_hold = tdf["bars_held"].mean()
    trades_per_year = bars_per_year / max(avg_hold, 1)
    sharpe = (ret.mean() / ret.std() * np.sqrt(trades_per_year)) if ret.std() > 0 else 0.0
    downside = ret[ret < 0]
    sortino = (ret.mean() / downside.std() * np.sqrt(trades_per_year)) if len(downside) and downside.std()>0 else 0.0
    peak = np.maximum.accumulate(eq); dd = (eq - peak) / peak
    return {
        "trades": int(len(pnl)), "win_rate": float(wr),
        "avg_win": float(avg_w), "avg_loss": float(avg_l),
        "realized_rr": float(avg_w / avg_l) if avg_l > 0 else None,
        "net_pnl": float(net), "return_pct": float(net / capital * 100),
        "expectancy": float(pnl.mean()), "profit_factor": float(pf) if np.isfinite(pf) else None,
        "max_drawdown_pct": float(dd.min() * 100), "sharpe": float(sharpe), "sortino": float(sortino),
        "avg_bars_held": float(avg_hold),
        "outcome_mix": tdf["outcome"].value_counts(normalize=True).round(3).to_dict(),
    }


def buy_and_hold(df, capital=10000.0):
    r = df["close"].iloc[-1] / df["close"].iloc[0]
    eq = capital * (df["close"] / df["close"].iloc[0]).values
    peak = np.maximum.accumulate(eq); dd = (eq - peak)/peak
    return {"return_pct": float((r-1)*100), "max_drawdown_pct": float(dd.min()*100),
            "final_equity": float(capital*r)}


# --------------------------------------------------------------------------- #
# Baseline signal rules
# --------------------------------------------------------------------------- #
def sig_momentum(df, k=24):
    return np.sign(np.log(df["close"] / df["close"].shift(k)).fillna(0)).values

def sig_meanrev(df, col="zscore_48", z=1.5):
    s = np.zeros(len(df)); zc = df[col].fillna(0).values
    s[zc > z] = -1; s[zc < -z] = 1          # fade extremes
    return s

def sig_ma_cross(df, fast=24, slow=96):
    f = df["close"].rolling(fast).mean(); sl = df["close"].rolling(slow).mean()
    return np.sign((f - sl).fillna(0)).values


def main():
    ap = argparse.ArgumentParser(description="Phase 4: baselines + backtest engine")
    ap.add_argument("--root", default=".")
    ap.add_argument("--capital", type=float, default=10000.0)
    ap.add_argument("--fee", type=float, default=0.0004)
    ap.add_argument("--slippage", type=float, default=0.0002)
    ap.add_argument("--risk_frac", type=float, default=0.005)
    a = ap.parse_args()

    outdir = os.path.join(a.root, OUTDIR); os.makedirs(outdir, exist_ok=True)
    src = os.path.join(a.root, "phase3_targets", "dataset.csv")
    if not os.path.exists(src): raise SystemExit(f"Missing {src}. Run phase3 first.")
    df = pd.read_csv(src, parse_dates=["timestamp"]).reset_index(drop=True)
    meta = json.load(open(os.path.join(a.root,"phase3_targets","targets_meta.json")))
    H, k_tp, k_sl, sigma_col = meta["horizon_bars"], meta["k_tp"], meta["k_sl"], meta["sigma_col"]

    rules = {"momentum": sig_momentum(df), "mean_reversion": sig_meanrev(df),
             "ma_crossover": sig_ma_cross(df)}
    all_metrics = {"buy_and_hold": buy_and_hold(df, a.capital)}
    all_trades = []; curves = {}
    kw = dict(k_tp=k_tp, k_sl=k_sl, sigma_col=sigma_col, H=H, fee=a.fee,
              slippage=a.slippage, risk_frac=a.risk_frac, capital=a.capital)
    for name, sig in rules.items():
        tdf, eq, m = backtest(df, sig, **kw)
        all_metrics[name] = m; curves[name] = eq
        if len(tdf):
            tdf.insert(0, "strategy", name); all_trades.append(tdf)

    if all_trades:
        pd.concat(all_trades, ignore_index=True).to_csv(os.path.join(outdir,"baseline_trades.csv"), index=False)
    json.dump(all_metrics, open(os.path.join(outdir,"baseline_metrics.json"), "w", encoding="utf-8"), indent=2, default=str)

    fig, ax = plt.subplots(figsize=(11,5))
    for name, eq in curves.items():
        ax.plot(eq, label=f"{name} ({all_metrics[name].get('return_pct',0):.0f}%)")
    ax.axhline(a.capital, color="k", lw=.7, ls="--")
    ax.set_title("Phase 4 -- baseline equity curves (per-trade, net of costs)")
    ax.set_xlabel("trade #"); ax.set_ylabel("equity"); ax.legend(); ax.grid(alpha=.3)
    fig.tight_layout(); fig.savefig(os.path.join(outdir,"baseline_equity.png"), dpi=120); plt.close(fig)

    lines = ["# Phase 4 -- Baselines & Backtest Engine", "",
             f"Capital ₹{a.capital:,.0f} | fee {a.fee*1e4:.1f}bps | slippage {a.slippage*1e4:.1f}bps "
             f"| risk/trade {a.risk_frac*100:.2f}% | TP/SL {k_tp}/{k_sl}σ | H={H}", "",
             f"- Buy & hold: return {all_metrics['buy_and_hold']['return_pct']:.1f}%, "
             f"maxDD {all_metrics['buy_and_hold']['max_drawdown_pct']:.1f}%", "",
             "| Strategy | Trades | Win% | Realized RR | Net% | PF | MaxDD% | Sharpe |",
             "|---|--:|--:|--:|--:|--:|--:|--:|"]
    for name in rules:
        m = all_metrics[name]
        if m.get("trades",0)==0: lines.append(f"| {name} | 0 | - | - | - | - | - | - |"); continue
        lines.append(f"| {name} | {m['trades']} | {m['win_rate']*100:.1f} | "
                     f"{(m['realized_rr'] or 0):.2f} | {m['return_pct']:.1f} | "
                     f"{(m['profit_factor'] or 0):.2f} | {m['max_drawdown_pct']:.1f} | {m['sharpe']:.2f} |")
    lines += ["", "## Reading this",
              "- These are the hurdle. A learned model that cannot beat the best baseline AND buy&hold "
              "after costs is not worth deploying.",
              "- Costs are charged on entry+exit; same-bar TP&SL counts as a stop. Funding not modelled "
              "(documented limitation for perpetuals)."]
    open(os.path.join(outdir,"baseline_report.md"), "w", encoding="utf-8").write("\n".join(lines))
    print(f"[phase4] baselines done -> {outdir}")


if __name__ == "__main__":
    main()
