#!/usr/bin/env python3
"""
Code x month baselines, Precision@K head-to-head, and walk-forward (2019-01+) evaluation.

Usage:
  python src/evaluate_baselines_walkforward.py
"""
import argparse, datetime, os
import numpy as np
import pandas as pd

from evaluate_controlled import build_forward_hits, compute_all_stats

KS = [25, 50, 100, 250, 500, 1000]


def log(msg):
    ts = datetime.datetime.now().strftime("%H:%M:%S")
    print(f"[{ts}] {msg}", flush=True)


def code_boot_ci(code_idx, y_vals, n_codes, rng, n_boot=300):
    df = pd.DataFrame({"c": code_idx, "y": y_vals.astype(np.float64)}).groupby("c")["y"].agg(["count", "sum"])
    cnt = df["count"].to_numpy(dtype=np.float64)
    sm = df["sum"].to_numpy(dtype=np.float64)
    nc = len(df)
    if nc == 0:
        return np.nan, np.nan, np.nan
    pt = float(sm.sum() / cnt.sum())
    boots = np.empty(n_boot, dtype=np.float64)
    for b in range(n_boot):
        idx = rng.integers(0, nc, size=nc)
        boots[b] = sm[idx].sum() / cnt[idx].sum()
    lo, hi = np.quantile(boots, [0.025, 0.975])
    return pt, float(lo), float(hi)


def eval_split(split_name, t_start, t_end, code_tot, prior_6_code, prior_rec_24, prior_rec_6,
               code_scores, fwd_I, fwd_II, rng):
    # Evaluate on months t_start .. t_end (exclusive)
    n_codes = code_tot.shape[0]
    t_len = t_end - t_start
    c_grid = np.repeat(np.arange(n_codes), t_len)

    # Part 1a: Prior-recall baseline
    p1_rows = []
    for cls, fwd in [("I", fwd_I[:, t_start:t_end]), ("II", fwd_II[:, t_start:t_end])]:
        for win_name, pr_mat in [("prior_recall_24m", prior_rec_24[:, t_start:t_end]),
                                 ("prior_recall_6m", prior_rec_6[:, t_start:t_end])]:
            for val in [1, 0]:
                m = (pr_mat == (val == 1)).ravel()
                pt, lo, hi = code_boot_ci(c_grid[m], fwd.ravel()[m], n_codes, rng)
                p1_rows.append({
                    "split": split_name,
                    "recall_class": cls,
                    "baseline": win_name,
                    "value": val,
                    "code_months": int(m.sum()),
                    "rate": pt,
                    "ci95_lo": lo,
                    "ci95_hi": hi,
                })

    # Part 2: Precision@K head-to-head (detectors + volume baselines)
    methods = {
        "vol_curr": code_tot[:, t_start:t_end],
        "vol_6m": prior_6_code[:, t_start:t_end],
        **{k: v[:, t_start:t_end] for k, v in code_scores.items()},
    }

    p2_rows = []
    for cls, fwd in [("I", fwd_I[:, t_start:t_end]), ("II", fwd_II[:, t_start:t_end])]:
        for mname, mat in methods.items():
            for K in KS:
                k_eff = min(K, n_codes)
                # Top K per month
                sel_c = []
                sel_y = []
                for t in range(t_len):
                    col = mat[:, t]
                    top_idx = np.argpartition(col, -k_eff)[-k_eff:]
                    sel_c.append(top_idx)
                    sel_y.append(fwd[top_idx, t])
                c_arr = np.concatenate(sel_c)
                y_arr = np.concatenate(sel_y)
                pt, lo, hi = code_boot_ci(c_arr, y_arr, n_codes, rng)
                p2_rows.append({
                    "split": split_name,
                    "recall_class": cls,
                    "method": mname,
                    "K": K,
                    "code_months": int(len(y_arr)),
                    "precision": pt,
                    "ci95_lo": lo,
                    "ci95_hi": hi,
                })
    return pd.DataFrame(p1_rows), pd.DataFrame(p2_rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--panel", default="data/interim/panel.parquet")
    ap.add_argument("--recalls", default="data/interim/recalls.parquet")
    ap.add_argument("--out", default="data/interim/eval/baselines_walkforward")
    args = ap.parse_args()

    os.makedirs(args.out, exist_ok=True)
    rng = np.random.default_rng(42)

    log("Loading panel and computing detector matrices...")
    panel = pd.read_parquet(args.panel)
    recalls = pd.read_parquet(args.recalls)
    months, pair_code, N, alarms, scores = compute_all_stats(panel)
    n_months = len(months)
    log(f"Panel months: {months[0]} -> {months[-1]} ({n_months} months)")

    # Aggregate to code x month
    unique_codes, code_inv = np.unique(pair_code, return_inverse=True)
    n_codes = len(unique_codes)
    code_tot = np.zeros((n_codes, n_months), dtype=np.float64)
    np.add.at(code_tot, code_inv, N)

    code_scores = {}
    for det_name, sc in scores.items():
        # Replace -inf with -1e9 so max over terms works cleanly
        sc_clean = np.where(np.isfinite(sc), sc, -1e9)
        c_sc = np.full((n_codes, n_months), -1e9, dtype=np.float64)
        np.maximum.at(c_sc, code_inv, sc_clean)
        code_scores[det_name] = c_sc

    # Code-level forward hits (t+1..t+3)
    eval_end, fwd_I_pair = build_forward_hits(months, pair_code, recalls, "I", 1, 3)
    _, fwd_II_pair = build_forward_hits(months, pair_code, recalls, "II", 1, 3)
    # Map back to code x eval_end
    first_pair_for_code = np.array([np.where(code_inv == ci)[0][0] for ci in range(n_codes)])
    fwd_I = fwd_I_pair[first_pair_for_code, :]
    fwd_II = fwd_II_pair[first_pair_for_code, :]

    # Prior 6m volume & prior 24m/6m recalls at code level
    prior_6_code = np.zeros((n_codes, eval_end), dtype=np.float64)
    for t in range(eval_end):
        prior_6_code[:, t] = code_tot[:, max(0, t - 6):t].sum(axis=1)

    month_to_idx = {m: i for i, m in enumerate(months)}
    code_to_ci = {c: i for i, c in enumerate(unique_codes)}
    rec = recalls.copy()
    rec["rec_month"] = pd.to_datetime(rec["event_date_initiated"], errors="coerce").dt.to_period("M").astype("string")
    rec = rec[rec["rec_month"].isin(month_to_idx)].copy()
    rec["m_idx"] = rec["rec_month"].map(month_to_idx)

    code_has_any_rec = np.zeros((n_codes, n_months), dtype=bool)
    for c, mi in zip(rec["product_code"], rec["m_idx"]):
        if c in code_to_ci:
            code_has_any_rec[code_to_ci[c], int(mi)] = True

    prior_rec_24 = np.zeros((n_codes, eval_end), dtype=bool)
    prior_rec_6 = np.zeros((n_codes, eval_end), dtype=bool)
    for t in range(eval_end):
        prior_rec_24[:, t] = code_has_any_rec[:, max(0, t - 24):t].any(axis=1)
        prior_rec_6[:, t] = code_has_any_rec[:, max(0, t - 6):t].any(axis=1)

    # In-sample (full evaluable window 0..eval_end)
    log("Evaluating in-sample (2010-01 to 2025-03)...")
    p1_in, p2_in = eval_split(
        "in_sample", 0, eval_end, code_tot, prior_6_code, prior_rec_24, prior_rec_6,
        code_scores, fwd_I, fwd_II, rng,
    )

    # Walk-forward: 2019-01 to 2025-03
    wf_start = month_to_idx.get("2019-01", eval_end // 2)
    log(f"Evaluating walk-forward ({months[wf_start]} to {months[eval_end - 1]})...")
    p1_wf, p2_wf = eval_split(
        "walk_forward_2019+", wf_start, eval_end, code_tot, prior_6_code, prior_rec_24, prior_rec_6,
        code_scores, fwd_I, fwd_II, rng,
    )

    p1_all = pd.concat([p1_in, p1_wf], ignore_index=True)
    p2_all = pd.concat([p2_in, p2_wf], ignore_index=True)

    p1_all.to_csv(os.path.join(args.out, "prior_recall_baselines.csv"), index=False)
    p2_all.to_csv(os.path.join(args.out, "precision_at_k.csv"), index=False)
    log("Saved results.")

    print("\n=== Part 1a: Prior-Recall Baselines (t+1..t+3) ===")
    print(p1_all.to_string(index=False))
    print("\n=== Part 2 & 3: Precision@K Head-to-Head (Class I) ===")
    print(p2_all[p2_all["recall_class"] == "I"].pivot(index=["split", "K"], columns="method", values="precision").round(4).to_string())
    print("\n=== Part 2 & 3: Precision@K Head-to-Head (Class II) ===")
    print(p2_all[p2_all["recall_class"] == "II"].pivot(index=["split", "K"], columns="method", values="precision").round(4).to_string())


if __name__ == "__main__":
    main()
