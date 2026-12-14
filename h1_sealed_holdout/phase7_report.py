#!/usr/bin/env python3
"""
PHASE 7 -- RISK, ROBUSTNESS & SEALED HOLDOUT (FINAL)
====================================================
Freeze the procedure chosen through Phases 5-6 and (1) stress it, (2) quantify its
uncertainty, (3) evaluate it ONCE on the sealed H4 holdout. H4 is touched exactly
once here and never used to choose anything.

Robustness battery:
  * Cost stress      : re-price the walk-forward trades at higher fee+slippage.
  * Block bootstrap  : resample contiguous blocks of per-trade PnL (preserves
                       dependence -- Prob&Stats compendium "Block bootstrap for
                       dependent series") -> CIs for net return & win rate.
  * Deflated Sharpe  : discount the Sharpe for the number of configurations tried
                       (multiplicity / "integrity of backtests") -> P(skill>0).
  * Sanity           : compare against buy&hold and the best Phase-4 baseline.

Sealed H4 evaluation:
  * Train once on everything strictly before H4 (minus purge+embargo), predict H4,
    trade through the SAME engine, report the single number -- good or bad.

Inputs  : all prior phase outputs.
Outputs (-> phase7_report/):
    holdout_metrics.json    the single sealed-H4 result
    robustness.json         cost stress + bootstrap CIs + deflated Sharpe
    final_metrics.json      consolidated scoreboard
    summary.csv             one-row-per-stage metrics (csv)
    final_report.md         full write-up + limitations (md)
    equity_drawdown.png     H4 equity & drawdown (png)
    cost_stress.png         net return vs cost multiplier (png)
"""
import argparse, json, os, warnings
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
warnings.filterwarnings("ignore")

from sklearn.calibration import CalibratedClassifierCV
from phase4_baseline import backtest, trade_metrics, buy_and_hold
from phase5_models import make_model, feature_cols

OUTDIR = "phase7_report"


def block_bootstrap_pnl(pnl, capital, n_boot=2000, block=10, seed=0):
    rng = np.random.default_rng(seed); n = len(pnl)
    if n < 5: return None
    nb = int(np.ceil(n / block))
    nets, wrs = [], []
    for _ in range(n_boot):
        starts = rng.integers(0, n, nb)
        samp = np.concatenate([pnl[s:s+block] for s in starts])[:n]
        nets.append(samp.sum() / capital * 100)
        wrs.append((samp > 0).mean())
    return {"net_pct_ci": [float(np.percentile(nets,2.5)), float(np.percentile(nets,97.5))],
            "net_pct_median": float(np.median(nets)),
            "win_rate_ci": [float(np.percentile(wrs,2.5)), float(np.percentile(wrs,97.5))],
            "p_net_positive": float((np.array(nets) > 0).mean())}


def deflated_sharpe(sharpe, n_trials, n_obs):
    """Approx. deflated Sharpe ratio probability (Bailey & Lopez de Prado).
    Discounts an observed Sharpe for the number of configurations tried."""
    from scipy.stats import norm
    if n_obs < 5 or n_trials < 1: return None
    emc = 0.5772156649
    # expected max Sharpe under the null of N independent trials
    z = norm.ppf(1 - 1.0/max(n_trials,2))
    sr0 = (z * (1 - emc) + emc * norm.ppf(1 - 1.0/(max(n_trials,2)*np.e))) / np.sqrt(n_obs)
    dsr = norm.cdf((sharpe - sr0) * np.sqrt(n_obs - 1))
    return {"sr0_null": float(sr0), "deflated_prob_skill": float(dsr), "n_trials": int(n_trials)}


def sealed_holdout(df, Xcols, target, chosen, splits, bt_kwargs):
    purge = splits["purge_bars"]; embargo = splits["embargo_bars"]
    h4 = splits["eval_blocks"]["H4"]; s, e = h4
    tr_end = s - purge - embargo
    Xtr = df[Xcols].iloc[:tr_end].values; ytr = df[target].iloc[:tr_end].values
    base = make_model(chosen if chosen in {"logreg","hgb","lgbm","xgb","mlp"} else "hgb")
    try:
        clf = CalibratedClassifierCV(base, method="isotonic", cv=3).fit(Xtr, ytr)
    except Exception:
        clf = base.fit(Xtr, ytr)
    p = clf.predict_proba(df[Xcols].iloc[s:e].values)[:, 1]
    band = 0.08
    sig = np.where(p > 0.5+band, 1, np.where(p < 0.5-band, -1, 0))
    sub = df.iloc[s:e].reset_index(drop=True)
    tdf, eq, m = backtest(sub, sig, **bt_kwargs)
    return tdf, eq, m, p, sub


def main():
    ap = argparse.ArgumentParser(description="Phase 7: risk, robustness, sealed holdout")
    ap.add_argument("--root", default=".")
    ap.add_argument("--target", default="y_tb_bin")
    ap.add_argument("--capital", type=float, default=10000.0)
    a = ap.parse_args()

    root = a.root; outdir = os.path.join(root, OUTDIR); os.makedirs(outdir, exist_ok=True)
    base = os.path.join(root,"phase3_targets")
    df = pd.read_csv(os.path.join(base,"dataset.csv"), parse_dates=["timestamp"]).reset_index(drop=True)
    splits = json.load(open(os.path.join(base,"splits.json")))
    meta = json.load(open(os.path.join(base,"targets_meta.json")))
    try:
        tour = json.load(open(os.path.join(root,"phase5_models","model_tournament.json")))
        chosen = tour["chosen_model"] or "hgb"; n_trials = max(len(tour.get("scores",[]))+len(tour.get("activation_tournament",[])),3)
    except Exception:
        chosen, n_trials = "hgb", 6
    bt_kwargs = dict(k_tp=meta["k_tp"], k_sl=meta["k_sl"], sigma_col=meta["sigma_col"],
                     H=meta["horizon_bars"], capital=a.capital)
    Xcols = feature_cols(df)
    print(f"[phase7] model={chosen}, sealed H4 single evaluation")

    # ---- sealed holdout (once) ----
    tdf, eq, m, p, sub = sealed_holdout(df, Xcols, a.target, chosen, splits, bt_kwargs)
    bh = buy_and_hold(sub, a.capital)
    json.dump({"model": chosen, "holdout": "H4", "metrics": m, "buy_and_hold": bh},
              open(os.path.join(outdir,"holdout_metrics.json"), "w", encoding="utf-8"), indent=2, default=str)
    print(f"  H4: trades={m.get('trades',0)} net={m.get('return_pct',0):.1f}% "
          f"win={m.get('win_rate',0)*100:.1f}% sharpe={m.get('sharpe',0):.2f} | B&H {bh['return_pct']:.1f}%")

    # ---- cost stress (reprice H4 under harsher costs) ----
    stress = []
    for mult in [1,2,3,5]:
        k2 = dict(bt_kwargs); k2["fee"]=0.0004*mult; k2["slippage"]=0.0002*mult
        _,_,ms = backtest(sub, np.where(p>0.58,1,np.where(p<0.42,-1,0)), **k2)
        stress.append({"cost_mult": mult, "net_pct": ms.get("return_pct",0),
                       "trades": ms.get("trades",0), "win_rate": ms.get("win_rate",0)})

    # ---- block bootstrap CIs on H4 trade PnL ----
    boot = block_bootstrap_pnl(tdf["pnl"].values, a.capital) if len(tdf) else None
    # ---- deflated Sharpe ----
    dsr = deflated_sharpe(m.get("sharpe",0), n_trials, m.get("trades",0)) if m.get("trades",0) else None

    robustness = {"cost_stress": stress, "block_bootstrap_H4": boot,
                  "deflated_sharpe": dsr, "n_configs_tried": n_trials}
    json.dump(robustness, open(os.path.join(outdir,"robustness.json"), "w", encoding="utf-8"), indent=2, default=str)

    # ---- consolidated scoreboard across stages ----
    rows = [{"stage":"H4_holdout","trades":m.get("trades",0),"win_rate":m.get("win_rate"),
             "net_pct":m.get("return_pct"),"sharpe":m.get("sharpe"),"max_dd_pct":m.get("max_drawdown_pct")},
            {"stage":"H4_buy_hold","trades":None,"win_rate":None,
             "net_pct":bh["return_pct"],"sharpe":None,"max_dd_pct":bh["max_drawdown_pct"]}]
    try:
        wf = json.load(open(os.path.join(root,"phase6_walkforward","wf_metrics.json")))["policies"]
        for pol,mm in wf.items():
            rows.append({"stage":f"WF_{pol}","trades":mm.get("trades"),"win_rate":mm.get("win_rate"),
                         "net_pct":mm.get("return_pct"),"sharpe":mm.get("sharpe"),
                         "max_dd_pct":mm.get("max_drawdown_pct")})
    except Exception: pass
    try:
        b4 = json.load(open(os.path.join(root,"phase4_baseline","baseline_metrics.json")))
        for name in ["momentum","mean_reversion","ma_crossover"]:
            if name in b4 and b4[name].get("trades",0):
                mm=b4[name]; rows.append({"stage":f"baseline_{name}","trades":mm.get("trades"),
                    "win_rate":mm.get("win_rate"),"net_pct":mm.get("return_pct"),
                    "sharpe":mm.get("sharpe"),"max_dd_pct":mm.get("max_drawdown_pct")})
    except Exception: pass
    sb = pd.DataFrame(rows); sb.to_csv(os.path.join(outdir,"summary.csv"), index=False)
    json.dump({"model":chosen,"scoreboard":rows,"robustness":robustness,
               "holdout":m,"buy_and_hold":bh}, open(os.path.join(outdir,"final_metrics.json"), "w", encoding="utf-8"),
              indent=2, default=str)

    # ---- plots ----
    peak = np.maximum.accumulate(eq); dd = (eq-peak)/peak*100
    fig, ax = plt.subplots(2,1, figsize=(11,6), sharex=True, gridspec_kw={"height_ratios":[2,1]})
    ax[0].plot(eq, color="#1f4e79"); ax[0].axhline(a.capital,color="k",ls="--",lw=.7)
    ax[0].set_title(f"Sealed H4 equity -- {chosen} (net {m.get('return_pct',0):.1f}%)"); ax[0].grid(alpha=.3)
    ax[1].fill_between(range(len(dd)), dd, color="#a33", alpha=.5); ax[1].set_ylabel("DD %"); ax[1].grid(alpha=.3)
    fig.tight_layout(); fig.savefig(os.path.join(outdir,"equity_drawdown.png"), dpi=120); plt.close(fig)

    fig, ax = plt.subplots(figsize=(7,4))
    ax.plot([s["cost_mult"] for s in stress], [s["net_pct"] for s in stress], "o-", color="#b5651d")
    ax.axhline(0,color="k",lw=.7); ax.set_xlabel("cost multiplier"); ax.set_ylabel("net %")
    ax.set_title("H4 net return vs transaction-cost stress"); ax.grid(alpha=.3)
    fig.tight_layout(); fig.savefig(os.path.join(outdir,"cost_stress.png"), dpi=120); plt.close(fig)

    # ---- final report ----
    beat_bh = (m.get("return_pct",0) or 0) > bh["return_pct"]
    survives = stress[-1]["net_pct"] > 0 if stress else False
    pskill = (dsr or {}).get("deflated_prob_skill")
    lines = ["# Phase 7 -- Final Risk, Robustness & Sealed Holdout", "",
        f"**Model:** `{chosen}`  |  **Configs tried (multiplicity):** {n_trials}", "",
        "## Sealed H4 holdout (evaluated once)",
        f"- Trades: {m.get('trades',0)} | Win rate: {(m.get('win_rate') or 0)*100:.1f}% | "
        f"Realized RR: {m.get('realized_rr')}",
        f"- Net: **{m.get('return_pct',0):.2f}%** vs buy&hold {bh['return_pct']:.2f}% "
        f"-> {'BEATS' if beat_bh else 'does NOT beat'} buy&hold",
        f"- Max drawdown: {m.get('max_drawdown_pct',0):.1f}% | Sharpe: {m.get('sharpe',0):.2f} | "
        f"Profit factor: {m.get('profit_factor')}",
        "", "## Robustness",
        f"- Cost stress (1x..5x): net% = {[round(s['net_pct'],1) for s in stress]} "
        f"-> {'survives 5x' if survives else 'breaks down under higher costs'}",
    ]
    if boot:
        lines += [f"- Block-bootstrap 95% CI net%: [{boot['net_pct_ci'][0]:.1f}, {boot['net_pct_ci'][1]:.1f}], "
                  f"P(net>0) = {boot['p_net_positive']:.2f}",
                  f"- Win-rate 95% CI: [{boot['win_rate_ci'][0]*100:.1f}%, {boot['win_rate_ci'][1]*100:.1f}%]"]
    if dsr:
        lines += [f"- Deflated Sharpe P(skill>0) after {n_trials} trials: **{pskill:.2f}** "
                  f"(null SR0={dsr['sr0_null']:.3f})"]
    lines += ["", "## Verdict",
        ("- The procedure shows out-of-sample net profit that beats buy&hold and survives cost stress; "
         "this is *evidence of*, not *proof of*, a durable edge -- proceed to paper trading."
         if (beat_bh and survives and (pskill or 0) > 0.6) else
         "- The sealed-holdout evidence is **not strong enough** to claim a durable edge "
         "(fails to beat buy&hold, or breaks under costs, or deflated-Sharpe skill probability is low). "
         "This is the honest and expected outcome for 1h BTCUSD from OHLCV alone; do NOT deploy."),
        "", "## Hard limitations (read before risking money)",
        "- OHLCV cannot resolve intrabar TP/SL order; same-bar hits counted as stops (conservative).",
        "- No funding, no order-book depth, no exchange-wide volume -- not modelled, not fabricated.",
        "- ₹10,000 at up to 10x: leverage amplifies the SAME edge and the SAME drawdown; it does not create edge.",
        "- A high win rate on few trades is not proof; trust the bootstrap CI and deflated Sharpe.",
        "- India VDA tax (30% + applicable TDS/surcharge) is NOT assumed exempt for any INR-settled BTC future; "
        "get a written opinion from a qualified CA before live trading.",
        "- Live execution stays disabled. Paper-trade on fresh data and reconcile with these numbers first.",
    ]
    open(os.path.join(outdir,"final_report.md"), "w", encoding="utf-8").write("\n".join(lines))
    print(f"[phase7] done -> {outdir}")


if __name__ == "__main__":
    main()
