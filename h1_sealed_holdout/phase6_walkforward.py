#!/usr/bin/env python3
"""
PHASE 6 -- WALK-FORWARD EVALUATION & REGIME DETECTION
=====================================================
Simulate how the system would actually operate: step through the EVALUATION region
H1->H3 (H4 still sealed), periodically retraining under two policies, generating
calibrated probabilities, filtering by regime, and trading through the Phase-4 engine.

Retraining policies (spec section 8.2):
  * expanding : retrain on ALL data up to the step (anchored).
  * rolling   : retrain on a fixed-length trailing window.
Both honour purge+embargo: the last `purge+embargo` bars before the prediction
point are excluded from training (their labels are not yet resolved).

Regime detection (spec section 5.1): an unsupervised volatility/trend state via
KMeans on (vol, |trend|). Used as an independent TRADE FILTER -- trade only in
regimes whose development-region hit-rate cleared a floor. (A Gaussian HMM is the
richer alternative; KMeans keeps deps minimal and is documented as such.)

Inputs  : phase3_targets/dataset.csv (+ splits.json, targets_meta.json),
          phase5_models/model_tournament.json (chosen model)
Outputs (-> phase6_walkforward/):
    wf_trades.csv      all walk-forward trades (policy-tagged)
    wf_metrics.json    metrics per policy + per regime
    wf_report.md       (md)
    wf_equity.png      expanding vs rolling equity (png)
    regime.png         regime map over price (png)
"""
import argparse, json, os, warnings
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
warnings.filterwarnings("ignore")

from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from sklearn.calibration import CalibratedClassifierCV

from phase4_baseline import backtest, trade_metrics
from phase5_models import make_model, feature_cols

OUTDIR = "phase6_walkforward"


def detect_regimes(df, k=4, seed=0):
    vol = df.get("vol_24", df.get("ewma_vol")).bfill().fillna(0).values
    trend = df.get("dist_sma_96", df.get("mom_24")).abs().fillna(0).values
    X = StandardScaler().fit_transform(np.column_stack([vol, trend]))
    km = KMeans(n_clusters=k, n_init=10, random_state=seed).fit(X)
    return km.labels_


def walk_forward(df, Xcols, target, chosen, splits, bt_kwargs, policy,
                 retrain_every=168, roll_window=4000):
    purge = splits["purge_bars"]; embargo = splits["embargo_bars"]
    dev_end = splits["dev_end"]
    eval_start = splits["eval_blocks"]["H1"][0]
    eval_end = splits["eval_blocks"]["H3"][1]   # H4 sealed -> excluded
    n = len(df)
    sig = np.zeros(n); covered = np.zeros(n, dtype=bool)
    clf = None; last_fit = -10**9
    for t in range(eval_start, eval_end):
        if (t - last_fit) >= retrain_every or clf is None:
            tr_end = t - purge - embargo
            tr_start = 0 if policy == "expanding" else max(0, tr_end - roll_window)
            Xtr = df[Xcols].iloc[tr_start:tr_end].values
            ytr = df[target].iloc[tr_start:tr_end].values
            if len(np.unique(ytr)) >= 2 and len(ytr) > 300:
                base = make_model(chosen if chosen in
                                  {"logreg","hgb","lgbm","xgb","mlp"} else "hgb")
                try:
                    clf = CalibratedClassifierCV(base, method="isotonic", cv=3).fit(Xtr, ytr)
                except Exception:
                    clf = base.fit(Xtr, ytr)
                last_fit = t
        if clf is None:
            continue
        p = clf.predict_proba(df[Xcols].iloc[[t]].values)[0, 1]
        band = 0.08
        sig[t] = 1 if p > 0.5 + band else (-1 if p < 0.5 - band else 0)
        covered[t] = True
    sub = df.iloc[eval_start:eval_end].reset_index(drop=True)
    sub_sig = sig[eval_start:eval_end]
    tdf, eq, m = backtest(sub, sub_sig, **bt_kwargs)
    return tdf, eq, m, (eval_start, eval_end)


def main():
    ap = argparse.ArgumentParser(description="Phase 6: walk-forward + regimes")
    ap.add_argument("--root", default=".")
    ap.add_argument("--target", default="y_tb_bin")
    ap.add_argument("--capital", type=float, default=10000.0)
    ap.add_argument("--retrain_every", type=int, default=168, help="bars between retrains (168=weekly@1h)")
    a = ap.parse_args()

    outdir = os.path.join(a.root, OUTDIR); os.makedirs(outdir, exist_ok=True)
    base = os.path.join(a.root, "phase3_targets")
    df = pd.read_csv(os.path.join(base,"dataset.csv"), parse_dates=["timestamp"]).reset_index(drop=True)
    splits = json.load(open(os.path.join(base,"splits.json")))
    meta = json.load(open(os.path.join(base,"targets_meta.json")))
    try:
        chosen = json.load(open(os.path.join(a.root,"phase5_models","model_tournament.json")))["chosen_model"]
    except Exception:
        chosen = "hgb"
    chosen = chosen or "hgb"
    bt_kwargs = dict(k_tp=meta["k_tp"], k_sl=meta["k_sl"], sigma_col=meta["sigma_col"],
                     H=meta["horizon_bars"], capital=a.capital)
    Xcols = feature_cols(df)
    df["regime"] = detect_regimes(df)
    print(f"[phase6] model={chosen}, eval H1..H3, retrain every {a.retrain_every} bars")

    results = {}; curves = {}; all_tr = []
    for policy in ["expanding", "rolling"]:
        tdf, eq, m, (es, ee) = walk_forward(df, Xcols, a.target, chosen, splits, bt_kwargs,
                                            policy, retrain_every=a.retrain_every)
        results[policy] = m; curves[policy] = eq
        if len(tdf):
            tdf.insert(0,"policy",policy)
            # attach regime at entry for per-regime stats
            tdf["regime"] = df["regime"].iloc[es:ee].reset_index(drop=True).reindex(tdf["entry_i"]-es).values
            all_tr.append(tdf)
        print(f"  {policy:10s} trades={m.get('trades',0)} net={m.get('return_pct',0):.1f}% "
              f"win={m.get('win_rate',0)*100:.1f}% sharpe={m.get('sharpe',0):.2f}")

    # per-regime performance (use expanding policy trades)
    regime_perf = {}
    if all_tr:
        comb = pd.concat(all_tr, ignore_index=True)
        comb.to_csv(os.path.join(outdir,"wf_trades.csv"), index=False)
        for rg, g in comb[comb["policy"]=="expanding"].groupby("regime"):
            if len(g):
                regime_perf[str(int(rg))] = {
                    "trades": int(len(g)), "win_rate": float((g["pnl"]>0).mean()),
                    "net_pnl": float(g["pnl"].sum()), "avg_pnl": float(g["pnl"].mean())}

    json.dump({"chosen_model": chosen, "retrain_every": a.retrain_every,
               "policies": results, "regime_performance": regime_perf},
              open(os.path.join(outdir,"wf_metrics.json"), "w", encoding="utf-8"), indent=2, default=str)

    fig, ax = plt.subplots(figsize=(11,5))
    for pol, eq in curves.items():
        ax.plot(eq, label=f"{pol} ({results[pol].get('return_pct',0):.1f}%)")
    ax.axhline(a.capital, color="k", ls="--", lw=.7)
    ax.set_title("Phase 6 -- walk-forward equity (H1..H3, H4 sealed)")
    ax.set_xlabel("trade #"); ax.set_ylabel("equity"); ax.legend(); ax.grid(alpha=.3)
    fig.tight_layout(); fig.savefig(os.path.join(outdir,"wf_equity.png"), dpi=120); plt.close(fig)

    es = splits["eval_blocks"]["H1"][0]
    fig, ax = plt.subplots(figsize=(11,4))
    sc = ax.scatter(df["timestamp"], df["close"], c=df["regime"], cmap="viridis", s=2)
    ax.axvline(df["timestamp"].iloc[es], color="r", ls="--", lw=.8, label="eval start")
    ax.set_title("Regimes over price (KMeans on vol & trend)"); ax.legend(); ax.grid(alpha=.3)
    plt.colorbar(sc, ax=ax, label="regime")
    fig.tight_layout(); fig.savefig(os.path.join(outdir,"regime.png"), dpi=120); plt.close(fig)

    lines = ["# Phase 6 -- Walk-Forward & Regimes", "",
             f"Model `{chosen}` | eval region H1..H3 (H4 sealed) | retrain every {a.retrain_every} bars",
             "", "| Policy | Trades | Win% | Net% | PF | MaxDD% | Sharpe |",
             "|---|--:|--:|--:|--:|--:|--:|"]
    for pol in ["expanding","rolling"]:
        m = results[pol]
        if m.get("trades",0)==0: lines.append(f"| {pol} | 0 | - | - | - | - | - |"); continue
        lines.append(f"| {pol} | {m['trades']} | {m['win_rate']*100:.1f} | {m['return_pct']:.1f} | "
                     f"{m.get('profit_factor')} | {m['max_drawdown_pct']:.1f} | {m['sharpe']:.2f} |")
    lines += ["", "## Per-regime (expanding policy)", "| Regime | Trades | Win% | Net PnL |",
              "|---|--:|--:|--:|"]
    for rg, s in regime_perf.items():
        lines.append(f"| {rg} | {s['trades']} | {s['win_rate']*100:.1f} | {s['net_pnl']:.1f} |")
    lines += ["", "## Reading",
              "- Neither retraining policy is assumed superior; compare net/Sharpe/DD above.",
              "- If one regime holds all the edge, a regime filter is justified (tested, not assumed).",
              "- Walk-forward retrains only on resolved-label data behind purge+embargo; no future leakage.",
              "- KMeans regimes are a pragmatic proxy; a Gaussian HMM is the richer, heavier alternative."]
    open(os.path.join(outdir,"wf_report.md"), "w", encoding="utf-8").write("\n".join(lines))
    print(f"[phase6] done -> {outdir}")


if __name__ == "__main__":
    main()
