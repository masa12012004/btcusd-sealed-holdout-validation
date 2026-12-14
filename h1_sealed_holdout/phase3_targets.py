#!/usr/bin/env python3
"""
PHASE 3 -- PREDICTION TARGETS & CHRONOLOGICAL SPLITS
====================================================
Two target families (compared later), plus the exact data-partitioning the spec
mandates, plus purge+embargo bookkeeping to prevent label-overlap leakage.

Target A (directional): y_dir = 1[ log(close_{t+H}/close_t) > 0 ].
Target B (triple-barrier, Lopez de Prado style): from the close of bar t, set
    TP = +k_tp * sigma_t,  SL = -k_sl * sigma_t,  vertical barrier = H bars,
    sigma_t = EWMA vol (known at t). Label = +1 if TP hit first, -1 if SL first,
    0 if the time barrier is hit first. Barriers are scanned on NEXT-bar highs/
    lows (entry fills at t+1 open) so no same-bar look-ahead.
Same-bar ambiguity (both barriers inside one candle): resolved CONSERVATIVELY as
    the STOP (worst case) -- never pick the favourable outcome.

Splits (spec section 8):
    - chronological, no shuffling
    - first 80% = development -> 8 sequential blocks B1..B8 (~10% each)
    - last 20% = evaluation -> 4 blocks H1..H4 (5% each); H4 = SEALED holdout
Purge/embargo: training labels that look H bars into the future are dropped near
    a validation boundary; an extra embargo of `embargo` bars is removed after.

Inputs  : phase2_features/features.csv
Outputs (-> phase3_targets/):
    dataset.csv            features + y_dir + y_tb + meta (entry/exit/ret)
    targets_meta.json      label params + class balance
    splits.json            index boundaries for B1..B8, H1..H4 (+purge/embargo)
    targets_report.md      (md)
    label_balance.png      class balance per target (png)
    split_diagram.png      the partition timeline (png)
"""
import argparse, json, os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUTDIR = "phase3_targets"


def triple_barrier(df, H, k_tp, k_sl, sigma_col):
    """Return arrays: label(-1/0/1), exit_idx, ret_at_exit. Entry at t+1 open."""
    n = len(df)
    hi = df["high"].values; lo = df["low"].values; op = df["open"].values; cl = df["close"].values
    sig = df[sigma_col].values
    label = np.zeros(n, dtype=float); exit_idx = np.full(n, -1); ret = np.full(n, np.nan)
    for t in range(n - 1):
        entry_i = t + 1
        if entry_i >= n: break
        entry = op[entry_i]
        s = sig[t]
        if not np.isfinite(s) or s <= 0 or not np.isfinite(entry):
            continue
        tp = entry * np.exp(k_tp * s); sl = entry * np.exp(-k_sl * s)
        last = min(entry_i + H - 1, n - 1)
        lab, ex = 0, last
        for j in range(entry_i, last + 1):
            hit_tp = hi[j] >= tp; hit_sl = lo[j] <= sl
            if hit_tp and hit_sl:
                lab, ex = -1, j; break           # conservative: assume stop first
            if hit_sl:
                lab, ex = -1, j; break
            if hit_tp:
                lab, ex = 1, j; break
        label[t] = lab; exit_idx[t] = ex
        ret[t] = np.log(cl[ex] / entry)
    return label, exit_idx, ret


def make_splits(n, H, embargo):
    """Index boundaries. Development = first 80% -> 8 blocks; eval = last 20% -> 4."""
    dev_end = int(n * 0.80)
    block = dev_end // 8
    B = {}
    for i in range(8):
        a = i * block
        b = (i + 1) * block if i < 7 else dev_end
        B[f"B{i+1}"] = [int(a), int(b)]
    evn = n - dev_end
    hblock = evn // 4
    Hb = {}
    for i in range(4):
        a = dev_end + i * hblock
        b = dev_end + (i + 1) * hblock if i < 3 else n
        Hb[f"H{i+1}"] = [int(a), int(b)]
    return {"n": int(n), "dev_end": int(dev_end),
            "dev_blocks": B, "eval_blocks": Hb,
            "purge_bars": int(H), "embargo_bars": int(embargo),
            "note": "Train labels within (purge+embargo) of a val start are dropped. "
                    "H4 is the SEALED holdout: no tuning/selection/threshold use."}


def main():
    ap = argparse.ArgumentParser(description="Phase 3: targets + splits")
    ap.add_argument("--root", default=".")
    ap.add_argument("--horizon", type=int, default=24, help="bars to barrier/forward return")
    ap.add_argument("--k_tp", type=float, default=2.0, help="TP in sigma units (1:2 plan => tp=2,sl=1)")
    ap.add_argument("--k_sl", type=float, default=1.0, help="SL in sigma units")
    ap.add_argument("--embargo", type=int, default=12)
    a = ap.parse_args()

    outdir = os.path.join(a.root, OUTDIR); os.makedirs(outdir, exist_ok=True)
    src = os.path.join(a.root, "phase2_features", "features.csv")
    if not os.path.exists(src): raise SystemExit(f"Missing {src}. Run phase2 first.")
    df = pd.read_csv(src, parse_dates=["timestamp"]).reset_index(drop=True)

    sigma_col = "ewma_vol" if "ewma_vol" in df else "vol_24"
    # Target A: directional over H
    fwd = np.log(df["close"].shift(-a.horizon) / df["close"])
    df["y_dir"] = (fwd > 0).astype(float)
    df.loc[fwd.isna(), "y_dir"] = np.nan
    df["fwd_ret_H"] = fwd

    # Target B: triple barrier
    lab, ex, ret = triple_barrier(df, a.horizon, a.k_tp, a.k_sl, sigma_col)
    df["y_tb"] = lab            # -1/0/1
    df["tb_exit_idx"] = ex
    df["tb_ret"] = ret
    # binary version for classifiers: 1 if TP-first else 0 (SL-first or timeout)
    df["y_tb_bin"] = (df["y_tb"] == 1).astype(float)

    # rows where labels cannot be resolved (near the end) -> drop for modelling
    usable = df[(~df["y_dir"].isna()) & (df["tb_exit_idx"] >= 0)].reset_index(drop=True)

    splits = make_splits(len(usable), a.horizon, a.embargo)

    meta = {
        "horizon_bars": a.horizon, "k_tp": a.k_tp, "k_sl": a.k_sl,
        "sigma_col": sigma_col, "planned_rr": a.k_tp / a.k_sl,
        "rows_usable": int(len(usable)),
        "y_dir_balance": {"up": float((usable["y_dir"]==1).mean()),
                          "down": float((usable["y_dir"]==0).mean())},
        "y_tb_balance": {"tp": float((usable["y_tb"]==1).mean()),
                         "sl": float((usable["y_tb"]==-1).mean()),
                         "timeout": float((usable["y_tb"]==0).mean())},
        "same_bar_rule": "conservative STOP-first",
        "entry": "next-bar open (t+1)",
    }

    usable.to_csv(os.path.join(outdir, "dataset.csv"), index=False)
    json.dump(meta, open(os.path.join(outdir,"targets_meta.json"), "w", encoding="utf-8"), indent=2)
    json.dump(splits, open(os.path.join(outdir,"splits.json"), "w", encoding="utf-8"), indent=2)

    # plots
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    ax[0].bar(["up","down"], [meta["y_dir_balance"]["up"], meta["y_dir_balance"]["down"]],
              color=["#2a7","#a33"]); ax[0].set_title("Target A: directional balance"); ax[0].set_ylim(0,1)
    ax[1].bar(["TP","timeout","SL"], [meta["y_tb_balance"]["tp"], meta["y_tb_balance"]["timeout"],
              meta["y_tb_balance"]["sl"]], color=["#2a7","#888","#a33"])
    ax[1].set_title("Target B: triple-barrier balance"); ax[1].set_ylim(0,1)
    fig.tight_layout(); fig.savefig(os.path.join(outdir,"label_balance.png"), dpi=120); plt.close(fig)

    # split diagram
    fig, ax = plt.subplots(figsize=(12, 2.4))
    for name,(s,e) in splits["dev_blocks"].items():
        ax.barh(0, e-s, left=s, color="#1f4e79", edgecolor="w"); ax.text((s+e)/2,0,name,
                ha="center",va="center",color="w",fontsize=8)
    cols = {"H1":"#5a8f3c","H2":"#8a7f2c","H3":"#b5651d","H4":"#a33"}
    for name,(s,e) in splits["eval_blocks"].items():
        ax.barh(0, e-s, left=s, color=cols[name], edgecolor="w")
        ax.text((s+e)/2,0,name,ha="center",va="center",color="w",fontsize=8)
    ax.axvline(splits["dev_end"], color="k", ls="--", lw=1)
    ax.text(splits["dev_end"], 0.6, "80% dev | 20% eval", fontsize=8)
    ax.text(splits["eval_blocks"]["H4"][0], -0.65, "H4 = SEALED holdout", color="#a33", fontsize=8)
    ax.set_yticks([]); ax.set_xlabel("row index (chronological)")
    ax.set_title("Phase 3 -- chronological partition (B1..B8 dev, H1..H4 eval)")
    fig.tight_layout(); fig.savefig(os.path.join(outdir,"split_diagram.png"), dpi=120); plt.close(fig)

    lines = [
        "# Phase 3 -- Targets & Chronological Splits", "",
        f"- Horizon H = **{a.horizon} bars**; barriers TP=+{a.k_tp}σ, SL=-{a.k_sl}σ "
        f"(planned RR **{a.k_tp/a.k_sl:.1f}:1**).",
        f"- σ from `{sigma_col}` (known at decision time). Entry = next-bar open. "
        "Same-bar TP&SL => **stop** (conservative).",
        f"- Usable rows: **{len(usable)}**.", "",
        "## Class balance",
        f"- Directional: up {meta['y_dir_balance']['up']*100:.1f}% / down {meta['y_dir_balance']['down']*100:.1f}%",
        f"- Triple-barrier: TP {meta['y_tb_balance']['tp']*100:.1f}% / "
        f"timeout {meta['y_tb_balance']['timeout']*100:.1f}% / SL {meta['y_tb_balance']['sl']*100:.1f}%",
        "", "## Partition (no shuffling)",
        f"- Development (first 80%): B1..B8 end at row {splits['dev_end']}.",
        f"- Evaluation (last 20%): H1={splits['eval_blocks']['H1']}, H2={splits['eval_blocks']['H2']}, "
        f"H3={splits['eval_blocks']['H3']}, **H4(sealed)**={splits['eval_blocks']['H4']}.",
        f"- Purge = {a.horizon} bars (label horizon), embargo = {a.embargo} bars.",
        "", "## Leakage guards",
        "- Labels overlap up to H bars ahead; purge+embargo remove training rows whose label window "
        "crosses into the validation block (applied in Phase 5/6 split loaders).",
        "- A chronological split ALONE does not remove overlap leakage -- purge/embargo are mandatory.",
    ]
    open(os.path.join(outdir,"targets_report.md"), "w", encoding="utf-8").write("\n".join(lines))
    print(f"[phase3] usable={len(usable)}  TP%={meta['y_tb_balance']['tp']*100:.1f}  -> {outdir}")


if __name__ == "__main__":
    main()
