#!/usr/bin/env python3
"""
Fast controlled evaluation:
1. Aggregate volume-matched lift vs raw global-base lift.
2. Logistic regression AUC (log1p(n), +flag, +stat) with Hanley-McNeil CI (no bootstrap).
3. Report cessation analysis restricted to n == 0.

Usage:
  python src/evaluate_fast_controlled.py
"""
import argparse, datetime, os
import numpy as np
import pandas as pd

from evaluate_controlled import BINS, build_forward_hits, compute_all_stats


def log(msg):
    ts = datetime.datetime.now().strftime("%H:%M:%S")
    print(f"[{ts}] {msg}", flush=True)


def fit_logistic_2d(X, y, lr=0.5, steps=60):
    # Fast vectorized Newton/IRLS or GD for 1-2 features + intercept
    n = len(y)
    Xb = np.column_stack([np.ones(n), X])
    w = np.zeros(Xb.shape[1], dtype=np.float64)
    for _ in range(15):
        z = np.clip(Xb @ w, -20.0, 20.0)
        p = 1.0 / (1.0 + np.exp(-z))
        wt = np.maximum(p * (1.0 - p), 1e-8)
        H = (Xb.T * wt) @ Xb + 1e-4 * np.eye(Xb.shape[1])
        g = Xb.T @ (y - p)
        step = np.linalg.solve(H, g)
        w += step
        if np.max(np.abs(step)) < 1e-5:
            break
    z = np.clip(Xb @ w, -20.0, 20.0)
    return 1.0 / (1.0 + np.exp(-z))


def fast_auc(y, scores):
    order = np.argsort(scores, kind="mergesort")
    y_sorted = y[order]
    n1 = float(y_sorted.sum())
    n0 = float(len(y_sorted) - n1)
    if n1 == 0 or n0 == 0:
        return np.nan, np.nan
    ranks = np.arange(1, len(y_sorted) + 1, dtype=np.float64)
    auc = (ranks[y_sorted == 1].sum() - n1 * (n1 + 1) / 2.0) / (n0 * n1)
    # Hanley-McNeil SE
    q1 = auc / (2.0 - auc)
    q2 = (2.0 * auc * auc) / (1.0 + auc)
    se = np.sqrt((auc * (1.0 - auc) + (n1 - 1.0) * (q1 - auc * auc) + (n0 - 1.0) * (q2 - auc * auc)) / (n0 * n1))
    return float(auc), float(se)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--panel", default="data/interim/panel.parquet")
    ap.add_argument("--recalls", default="data/interim/recalls.parquet")
    ap.add_argument("--out", default="data/interim/eval/controlled")
    args = ap.parse_args()

    os.makedirs(args.out, exist_ok=True)
    log("Loading panel and computing monthly detector matrices...")
    panel = pd.read_parquet(args.panel)
    recalls = pd.read_parquet(args.recalls)
    months, pair_code, N, alarms, scores = compute_all_stats(panel)
    log("Matrices ready.")

    # Step 1: Aggregate volume-matched lift
    log("Step 1: Computing aggregate volume-matched lift...")
    agg_rows = []
    for cls in ["I", "II"]:
        eval_end, fwd_0_3 = build_forward_hits(months, pair_code, recalls, cls, 0, 3)
        N_eval = N[:, :eval_end]
        global_base = float(fwd_0_3.mean())

        bin_bases = {}
        bin_masks = {}
        for bname, bfn in BINS:
            bm = bfn(N_eval)
            bin_masks[bname] = bm
            bin_bases[bname] = float(fwd_0_3[bm].mean()) if bm.any() else 0.0

        for det_name, amask in alarms.items():
            m_eval = amask[:, :eval_end]
            total_al = int(m_eval.sum())
            total_hits = int((m_eval & fwd_0_3).sum())
            actual_prec = total_hits / total_al if total_al else 0.0
            exp_hits = sum(int((m_eval & bin_masks[b]).sum()) * bin_bases[b] for b, _ in BINS)
            exp_prec = exp_hits / total_al if total_al else 0.0
            agg_rows.append({
                "recall_class": cls,
                "detector": det_name,
                "total_alarms": total_al,
                "actual_precision": actual_prec,
                "expected_precision": exp_prec,
                "vol_matched_lift": actual_prec / exp_prec if exp_prec > 0 else np.nan,
                "raw_global_lift": actual_prec / global_base if global_base > 0 else np.nan,
            })
    agg_df = pd.DataFrame(agg_rows)
    agg_df.to_csv(os.path.join(args.out, "agg_volume_matched_lift.csv"), index=False)
    log("Step 1 complete.")

    # Step 2: Logistic test without bootstrap (10% stratified sample)
    log("Step 2: Fitting logistic models on 10% stratified sample (Hanley-McNeil CI)...")
    rng = np.random.default_rng(42)
    log_rows = []
    for cls in ["I", "II"]:
        eval_end, fwd_0_3 = build_forward_hits(months, pair_code, recalls, cls, 0, 3)
        y_all = fwd_0_3.ravel().astype(np.float64)
        pos_idx = np.where(y_all == 1)[0]
        neg_idx = np.where(y_all == 0)[0]
        samp_idx = np.concatenate([
            rng.choice(pos_idx, size=max(1, len(pos_idx) // 10), replace=False),
            rng.choice(neg_idx, size=max(1, len(neg_idx) // 10), replace=False),
        ])
        y_s = y_all[samp_idx]
        x_vol = np.log1p(N[:, :eval_end].ravel()[samp_idx])

        p_base = fit_logistic_2d(x_vol[:, None], y_s)
        auc_base, se_base = fast_auc(y_s, p_base)
        log_rows.append({
            "recall_class": cls,
            "model": "log1p(n)_alone",
            "auc": auc_base,
            "se": se_base,
            "delta_auc": 0.0,
            "delta_ci95": 0.0,
        })

        for det_name in ["cusum_alarm", "ewma_alarm"]:
            x_flag = alarms[det_name][:, :eval_end].ravel()[samp_idx].astype(np.float64)
            x_stat = scores[det_name][:, :eval_end].ravel()[samp_idx]
            x_stat = np.where(np.isfinite(x_stat), x_stat, 0.0)

            for label, x_extra in [(f"log1p(n)+{det_name}_flag", x_flag), (f"log1p(n)+{det_name}_stat", x_stat)]:
                X = np.column_stack([x_vol, x_extra])
                p_m = fit_logistic_2d(X, y_s)
                auc_m, se_m = fast_auc(y_s, p_m)
                d_auc = auc_m - auc_base
                d_se = np.sqrt(se_m ** 2 + se_base ** 2)
                log_rows.append({
                    "recall_class": cls,
                    "model": label,
                    "auc": auc_m,
                    "se": se_m,
                    "delta_auc": d_auc,
                    "delta_ci95": 1.96 * d_se,
                })
    log_df = pd.DataFrame(log_rows)
    log_df.to_csv(os.path.join(args.out, "logistic_auc.csv"), index=False)
    log("Step 2 complete.")

    # Step 3: Report cessation (n == 0)
    log("Step 3: Computing report cessation (n == 0) metrics...")
    eval_end, fwd_I = build_forward_hits(months, pair_code, recalls, "I", 0, 3)
    _, fwd_II = build_forward_hits(months, pair_code, recalls, "II", 0, 3)
    N_eval = N[:, :eval_end]
    n0_mask = N_eval == 0

    # Code-level monthly totals for cessation context
    unique_codes, code_inv = np.unique(pair_code, return_inverse=True)
    code_tot_mat = np.zeros((len(unique_codes), eval_end), dtype=np.float64)
    np.add.at(code_tot_mat, code_inv, N_eval)

    # Months since code's last nonzero month & prior 6m sum > median
    months_since = np.full((len(unique_codes), eval_end), np.nan)
    prior_6m_sum = np.zeros((len(unique_codes), eval_end), dtype=np.float64)
    for ci in range(len(unique_codes)):
        last_nz = -1
        for t in range(eval_end):
            if code_tot_mat[ci, t] > 0:
                last_nz = t
                months_since[ci, t] = 0.0
            elif last_nz >= 0:
                months_since[ci, t] = float(t - last_nz)
            lo = max(0, t - 6)
            prior_6m_sum[ci, t] = code_tot_mat[ci, lo:t].sum()

    med_6m = float(np.median(prior_6m_sum[prior_6m_sum > 0])) if (prior_6m_sum > 0).any() else 0.0
    above_med_code = prior_6m_sum > med_6m

    ms_pair = months_since[code_inv, :]
    ab_pair = above_med_code[code_inv, :]

    cess_rows = []
    base_I_n0 = float(fwd_I[n0_mask].mean())
    base_II_n0 = float(fwd_II[n0_mask].mean())

    for det_name, amask in alarms.items():
        m0 = amask[:, :eval_end] & n0_mask
        nm0 = (~amask[:, :eval_end]) & n0_mask
        n_al = int(m0.sum())
        u_codes = int(len(np.unique(pair_code[m0.any(axis=1)])))
        ms_al = ms_pair[m0]
        ms_non = ms_pair[nm0]
        cess_rows.append({
            "detector": det_name,
            "n0_alarms": n_al,
            "unique_codes": u_codes,
            "hits_I": int((m0 & fwd_I).sum()),
            "prec_I": float((m0 & fwd_I).sum() / n_al) if n_al else 0.0,
            "base_I_n0": base_I_n0,
            "hits_II": int((m0 & fwd_II).sum()),
            "prec_II": float((m0 & fwd_II).sum() / n_al) if n_al else 0.0,
            "base_II_n0": base_II_n0,
            "med_months_since_nz_alarmed": float(np.nanmedian(ms_al)) if ms_al.size else np.nan,
            "med_months_since_nz_nonalarmed": float(np.nanmedian(ms_non)) if ms_non.size else np.nan,
            "share_above_med_6m_alarmed": float(ab_pair[m0].mean()) if n_al else np.nan,
            "share_above_med_6m_nonalarmed": float(ab_pair[nm0].mean()) if nm0.any() else np.nan,
        })
    cess_df = pd.DataFrame(cess_rows)
    cess_df.to_csv(os.path.join(args.out, "cessation_n0.csv"), index=False)
    log("Step 3 complete.")

    print("\n=== 1. Aggregate Volume-Matched Lift ===")
    print(agg_df.to_string(index=False))
    print("\n=== 2. Logistic AUC (10% stratified sample, Hanley-McNeil CI) ===")
    print(log_df.to_string(index=False))
    print("\n=== 3. Report Cessation (n == 0) ===")
    print(cess_df.to_string(index=False))


if __name__ == "__main__":
    main()
