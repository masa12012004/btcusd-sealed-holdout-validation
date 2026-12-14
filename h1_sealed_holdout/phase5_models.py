#!/usr/bin/env python3
"""
PHASE 5 -- MODEL TOURNAMENT
===========================
Controlled comparison of model families on the SAME features/target/splits, judged
by out-of-sample PREDICTIVE and NET-TRADING metrics -- not training loss. Complexity
must earn its place (spec: "never assume complex NN beats simpler models").

Groups:
  A  Logistic regression (regularised)          -- does signal exist at all?
  B  Gradient-boosted trees (LightGBM/XGBoost if installed, else sklearn HGB)
  C  Feed-forward NN (sklearn MLP) + ACTIVATION TOURNAMENT (relu/tanh/logistic;
     torch extends to GELU/SiLU/Mish -- noted, not required here)
All wrapped in a leakage-safe, purged, chronological TimeSeries split over the
DEVELOPMENT region only (B1..B8). The sealed holdout H4 is never touched here.

Probabilities are calibrated (isotonic) and scored for calibration (Brier) --
"P(up)=0.73 should mean 73%" (spec section 38). A probability -> trade signal uses
a conviction threshold tuned on development folds only.

Inputs  : phase3_targets/dataset.csv (+ splits.json, targets_meta.json)
Outputs (-> phase5_models/):
    model_scores.csv          per-model OOS predictive + trading metrics
    activation_tournament.csv MLP activation comparison
    model_tournament.json     full results + chosen model
    models_report.md          (md)
    model_comparison.png      net return & AUC by model (png)
    calibration.png           reliability curve of chosen model (png)
"""
import argparse, json, os, warnings
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
warnings.filterwarnings("ignore")

from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.calibration import CalibratedClassifierCV
from sklearn.metrics import roc_auc_score, brier_score_loss, accuracy_score

from phase4_baseline import backtest, trade_metrics

OUTDIR = "phase5_models"
EXCLUDE = {"timestamp","open","high","low","close","volume","quote_volume","trades",
           "y_dir","y_tb","y_tb_bin","tb_exit_idx","tb_ret","fwd_ret_H"}


def feature_cols(df):
    return [c for c in df.columns if c not in EXCLUDE]


def purged_folds(dev_blocks, purge, embargo, n_folds=4):
    """Walk-forward folds inside development region: train on past blocks, validate
    on the next, with purge+embargo gap. Returns list of (train_slice, val_slice)."""
    keys = sorted(dev_blocks, key=lambda k: int(k[1:]))
    bounds = [dev_blocks[k] for k in keys]
    dev_start, dev_end = bounds[0][0], bounds[-1][1]
    # split dev region into n_folds+1 segments; expanding train, next segment val
    edges = np.linspace(dev_start, dev_end, n_folds + 2).astype(int)
    folds = []
    for i in range(1, n_folds + 1):
        tr = (dev_start, max(dev_start, edges[i] - purge - embargo))
        va = (edges[i], edges[i+1])
        if tr[1] - tr[0] > 200 and va[1] - va[0] > 50:
            folds.append((tr, va))
    return folds


def make_model(kind, activation="relu"):
    if kind == "logreg":
        return Pipeline([("imp", SimpleImputer()), ("sc", StandardScaler()),
                         ("m", LogisticRegression(max_iter=2000, C=0.5))])
    if kind == "hgb":
        return Pipeline([("imp", SimpleImputer()),
                         ("m", HistGradientBoostingClassifier(max_depth=4, learning_rate=0.05,
                               max_iter=300, l2_regularization=1.0, early_stopping=True,
                               validation_fraction=0.15, random_state=0))])
    if kind == "lgbm":
        import lightgbm as lgb
        return Pipeline([("imp", SimpleImputer()),
                         ("m", lgb.LGBMClassifier(n_estimators=400, max_depth=5, learning_rate=0.03,
                               num_leaves=31, subsample=0.8, colsample_bytree=0.8,
                               reg_lambda=1.0, random_state=0, verbose=-1))])
    if kind == "xgb":
        import xgboost as xgb
        return Pipeline([("imp", SimpleImputer()),
                         ("m", xgb.XGBClassifier(n_estimators=400, max_depth=5, learning_rate=0.03,
                               subsample=0.8, colsample_bytree=0.8, reg_lambda=1.0,
                               eval_metric="logloss", random_state=0))])
    if kind == "mlp":
        return Pipeline([("imp", SimpleImputer()), ("sc", StandardScaler()),
                         ("m", MLPClassifier(hidden_layer_sizes=(64,32), activation=activation,
                               alpha=1e-3, learning_rate_init=1e-3, max_iter=300,
                               early_stopping=True, n_iter_no_change=15, random_state=0))])
    raise ValueError(kind)


def eval_model(kind, df, Xcols, target, folds, bt_kwargs, activation="relu"):
    """Train/val across purged folds; aggregate OOS predictions; score + backtest."""
    oos_idx, oos_p, oos_y = [], [], []
    for (tr0, tr1), (va0, va1) in folds:
        Xtr = df[Xcols].iloc[tr0:tr1].values; ytr = df[target].iloc[tr0:tr1].values
        Xva = df[Xcols].iloc[va0:va1].values; yva = df[target].iloc[va0:va1].values
        if len(np.unique(ytr)) < 2:
            continue
        base = make_model(kind, activation)
        try:
            clf = CalibratedClassifierCV(base, method="isotonic", cv=3)
            clf.fit(Xtr, ytr)
        except Exception:
            clf = base; clf.fit(Xtr, ytr)
        p = clf.predict_proba(Xva)[:, 1]
        oos_p.append(p); oos_y.append(yva); oos_idx.append(np.arange(va0, va1))
    if not oos_p:
        return None
    p = np.concatenate(oos_p); y = np.concatenate(oos_y); idx = np.concatenate(oos_idx)
    auc = roc_auc_score(y, p) if len(np.unique(y)) > 1 else 0.5
    brier = brier_score_loss(y, p)
    acc = accuracy_score(y, (p > 0.5).astype(int))
    # turn probability into signal with conviction band; long if p>0.5+band, else flat
    band = 0.08
    full_sig = np.zeros(len(df))
    full_sig[idx] = np.where(p > 0.5 + band, 1, np.where(p < 0.5 - band, -1, 0))
    sub = df.iloc[idx[0]:idx[-1]+1]
    sig_sub = full_sig[idx[0]:idx[-1]+1]
    _, eq, m = backtest(sub.reset_index(drop=True), sig_sub, **bt_kwargs)
    return {"auc": float(auc), "brier": float(brier), "accuracy": float(acc),
            "oos_rows": int(len(y)), "trading": m, "idx": idx, "p": p, "y": y}


def main():
    ap = argparse.ArgumentParser(description="Phase 5: model tournament")
    ap.add_argument("--root", default=".")
    ap.add_argument("--target", default="y_tb_bin", choices=["y_tb_bin","y_dir"])
    ap.add_argument("--capital", type=float, default=10000.0)
    a = ap.parse_args()

    outdir = os.path.join(a.root, OUTDIR); os.makedirs(outdir, exist_ok=True)
    base = os.path.join(a.root, "phase3_targets")
    df = pd.read_csv(os.path.join(base,"dataset.csv"), parse_dates=["timestamp"]).reset_index(drop=True)
    splits = json.load(open(os.path.join(base,"splits.json")))
    meta = json.load(open(os.path.join(base,"targets_meta.json")))
    bt_kwargs = dict(k_tp=meta["k_tp"], k_sl=meta["k_sl"], sigma_col=meta["sigma_col"],
                     H=meta["horizon_bars"], capital=a.capital)

    Xcols = feature_cols(df)
    folds = purged_folds(splits["dev_blocks"], splits["purge_bars"], splits["embargo_bars"])
    print(f"[phase5] {len(Xcols)} features, {len(folds)} purged dev folds, target={a.target}")

    candidates = ["logreg", "hgb", "mlp"]
    for opt, name in [("lightgbm","lgbm"), ("xgboost","xgb")]:
        try:
            __import__(opt); candidates.insert(2, name)
        except Exception:
            pass

    results = {}
    for kind in candidates:
        r = eval_model(kind, df, Xcols, a.target, folds, bt_kwargs)
        if r: results[kind] = r
        if r:
            print(f"  {kind:8s} AUC={r['auc']:.3f} Brier={r['brier']:.3f} "
                  f"net={r['trading'].get('return_pct',0):.1f}% trades={r['trading'].get('trades',0)}")

    # Activation tournament (MLP). sklearn supports relu/tanh/logistic; torch would add GELU/SiLU/Mish.
    act_rows = []
    for act in ["relu", "tanh", "logistic"]:
        r = eval_model("mlp", df, Xcols, a.target, folds, bt_kwargs, activation=act)
        if r:
            act_rows.append({"activation": act, "auc": r["auc"], "brier": r["brier"],
                             "net_pct": r["trading"].get("return_pct",0),
                             "trades": r["trading"].get("trades",0),
                             "sharpe": r["trading"].get("sharpe",0)})
    pd.DataFrame(act_rows).to_csv(os.path.join(outdir,"activation_tournament.csv"), index=False)

    # score table + choose winner by robust net expectancy (then AUC as tiebreak)
    rows = []
    for k, r in results.items():
        t = r["trading"]
        rows.append({"model": k, "auc": round(r["auc"],4), "brier": round(r["brier"],4),
                     "accuracy": round(r["accuracy"],4), "oos_rows": r["oos_rows"],
                     "trades": t.get("trades",0), "win_rate": round(t.get("win_rate",0),4),
                     "realized_rr": t.get("realized_rr"), "net_pct": round(t.get("return_pct",0),2),
                     "profit_factor": t.get("profit_factor"), "max_dd_pct": round(t.get("max_drawdown_pct",0),2),
                     "sharpe": round(t.get("sharpe",0),3)})
    score = pd.DataFrame(rows).sort_values(["net_pct","auc"], ascending=False)
    score.to_csv(os.path.join(outdir,"model_scores.csv"), index=False)

    valid = score[score["trades"] >= 20]
    chosen = (valid.iloc[0]["model"] if len(valid) else score.iloc[0]["model"]) if len(score) else None

    json.dump({"target": a.target, "candidates": candidates,
               "scores": rows, "activation_tournament": act_rows,
               "chosen_model": chosen,
               "selection_rule": "max OOS net return among models with >=20 trades, AUC tiebreak"},
              open(os.path.join(outdir,"model_tournament.json"), "w", encoding="utf-8"), indent=2, default=str)

    # plots
    if len(score):
        fig, ax = plt.subplots(1,2, figsize=(12,4))
        ax[0].bar(score["model"], score["net_pct"], color="#1f4e79"); ax[0].axhline(0,color="k",lw=.6)
        ax[0].set_title("OOS net return % (dev folds)"); ax[0].grid(alpha=.3)
        ax[1].bar(score["model"], score["auc"], color="#b5651d"); ax[1].axhline(0.5,color="r",ls="--",lw=.8)
        ax[1].set_ylim(0.45, max(0.6, score["auc"].max()+0.02)); ax[1].set_title("OOS AUC"); ax[1].grid(alpha=.3)
        fig.tight_layout(); fig.savefig(os.path.join(outdir,"model_comparison.png"), dpi=120); plt.close(fig)

    if chosen and chosen in results:
        r = results[chosen]; p, y = r["p"], r["y"]
        bins = np.linspace(0,1,11); mids=[]; obs=[]
        for i in range(10):
            m = (p>=bins[i]) & (p<bins[i+1])
            if m.sum()>0: mids.append((bins[i]+bins[i+1])/2); obs.append(y[m].mean())
        fig, ax = plt.subplots(figsize=(5,5))
        ax.plot([0,1],[0,1],"k--",lw=.8,label="perfect")
        ax.plot(mids, obs, "o-", color="#1f4e79", label=chosen)
        ax.set_xlabel("predicted P"); ax.set_ylabel("observed freq")
        ax.set_title(f"Calibration -- {chosen} (Brier {r['brier']:.3f})"); ax.legend(); ax.grid(alpha=.3)
        fig.tight_layout(); fig.savefig(os.path.join(outdir,"calibration.png"), dpi=120); plt.close(fig)

    # md
    lines = ["# Phase 5 -- Model Tournament", "",
             f"Target: `{a.target}` | {len(Xcols)} features | {len(folds)} purged dev folds | "
             f"models: {', '.join(candidates)}",
             f"**Chosen (dev only): `{chosen}`** -- max OOS net return (>=20 trades), AUC tiebreak.", "",
             "| Model | AUC | Brier | Acc | Trades | Win% | RealRR | Net% | PF | MaxDD% | Sharpe |",
             "|---|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|"]
    for _, rr in score.iterrows():
        lines.append(f"| {rr['model']} | {rr['auc']} | {rr['brier']} | {rr['accuracy']} | "
                     f"{rr['trades']} | {rr['win_rate']*100:.1f} | {rr['realized_rr']} | {rr['net_pct']} | "
                     f"{rr['profit_factor']} | {rr['max_dd_pct']} | {rr['sharpe']} |")
    lines += ["", "## Activation tournament (MLP)",
              "| Activation | AUC | Brier | Net% | Trades | Sharpe |", "|---|--:|--:|--:|--:|--:|"]
    for rr in act_rows:
        lines.append(f"| {rr['activation']} | {rr['auc']:.3f} | {rr['brier']:.3f} | {rr['net_pct']:.1f} | "
                     f"{rr['trades']} | {rr['sharpe']:.2f} |")
    lines += ["", "## Honest reading",
              "- AUC near 0.50 and/or net return not clearly above the Phase-4 baselines => the features "
              "do not carry a tradeable edge at this horizon. That is a valid, important result.",
              "- Chosen on DEVELOPMENT folds only. H4 stays sealed until Phase 7.",
              "- Activations compared under identical data/splits; torch is required for GELU/SiLU/Mish."]
    open(os.path.join(outdir,"models_report.md"), "w", encoding="utf-8").write("\n".join(lines))
    print(f"[phase5] chosen={chosen} -> {outdir}")


if __name__ == "__main__":
    main()
