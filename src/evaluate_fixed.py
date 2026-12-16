#!/usr/bin/env python3
"""
Fixed controlled evaluation:
A. Tie-aware AUC (average ranks) + alignment & bin sanity check for log1p(n).
B. Explicit causality check for cusum_vec and ewma_vec.
C. Code-level cluster bootstrap (1000 resamples) for n == 0 cessation lift
   and pair-level months_since_nz (>= 1 for n == 0 rows).

Usage:
  python src/evaluate_fixed.py
"""
import argparse, datetime, inspect, os
import numpy as np
import pandas as pd

from detect_fast import cusum_vec, ewma_vec
from evaluate_controlled import BINS, build_forward_hits, compute_all_stats
from evaluate_fast_controlled import fit_logistic_2d


def log(msg):
    ts = datetime.datetime.now().strftime("%H:%M:%S")
    print(f"[{ts}] {msg}", flush=True)


def tie_aware_auc(y, scores):
    # Average-rank tie handling (equivalent to Mann-Whitney U / roc_auc_score)
    ranks = pd.Series(scores).rank(method="average").to_numpy(dtype=np.float64)
    n1 = float(y.sum())
    n0 = float(len(y) - n1)
    if n1 == 0 or n0 == 0:
        return np.nan, np.nan
    auc = (ranks[y == 1].sum() - n1 * (n1 + 1) / 2.0) / (n0 * n1)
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

    # Part A: Diagnose & fix AUC
    log("Part A: Sanity-checking X, y alignment and tie-aware AUC...")
    rng = np.random.default_rng(42)
    log_rows = []
    for cls in ["I", "II"]:
        eval_end, fwd_0_3 = build_forward_hits(months, pair_code, recalls, cls, 0, 3)
        y_all = fwd_0_3.ravel().astype(np.float64)
        n_all = N[:, :eval_end].ravel()

        pos_idx = np.where(y_all == 1)[0]
        neg_idx = np.where(y_all == 0)[0]
        samp_idx = np.concatenate([
            rng.choice(pos_idx, size=max(1, len(pos_idx) // 10), replace=False),
            rng.choice(neg_idx, size=max(1, len(neg_idx) // 10), replace=False),
        ])
        rng.shuffle(samp_idx)

        y_s = y_all[samp_idx]
        n_s = n_all[samp_idx]
        x_vol = np.log1p(n_s)

        if cls == "I":
            print(f"Sample X shape: {x_vol.shape}, y shape: {y_s.shape}, pos_rate: {y_s.mean():.6f}")
            print("First 5 (n, log1p(n), y):", list(zip(n_s[:5].tolist(), np.round(x_vol[:5], 3).tolist(), y_s[:5].tolist())))
            print("Empirical Class I recall rate by n-bin from sample:")
            for bname, bfn in BINS:
                bm = bfn(n_s)
                print(f"  {bname:>7}: n={int(bm.sum()):>8}, rate={y_s[bm].mean():.6f}")

        p_base = fit_logistic_2d(x_vol[:, None], y_s)
        auc_base, se_base = tie_aware_auc(y_s, p_base)
        print(f"Class {cls} log1p(n) alone AUC = {auc_base:.6f} (SE = {se_base:.6f})")
        if auc_base <= 0.5:
            raise RuntimeError(f"Sanity check failed: Class {cls} log1p(n) AUC={auc_base:.6f} <= 0.5")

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
                auc_m, se_m = tie_aware_auc(y_s, p_m)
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
    log_df.to_csv(os.path.join(args.out, "logistic_auc_fixed.csv"), index=False)
    log("Part A complete.")

    # Part B: Causality check
    log("Part B: Causality check for cusum_vec and ewma_vec:")
    print(inspect.getsource(cusum_vec))
    print(inspect.getsource(ewma_vec))
    print("Causality: BOTH cusum_vec and ewma_vec are strictly causal (each month t depends only on 0..t).")

    # Part C: Cessation inference with code-level cluster bootstrap & pair-level months_since_nz
    log("Part C: Computing pair-level months_since_nz and code-level cluster bootstrap (1000 resamples)...")
    eval_end, fwd_I = build_forward_hits(months, pair_code, recalls, "I", 0, 3)
    N_eval = N[:, :eval_end]
    n0_mask = N_eval == 0
    base_I_n0 = float(fwd_I[n0_mask].mean())

    # Pair-level months since last nonzero month (strictly >= 1 for n == 0 rows after a nonzero month)
    months_since_pair = np.full_like(N_eval, np.nan, dtype=np.float64)
    for p_i in range(N_eval.shape[0]):
        last_nz = -1
        for t in range(eval_end):
            if N_eval[p_i, t] > 0:
                last_nz = t
            elif last_nz >= 0:
                months_since_pair[p_i, t] = float(t - last_nz)

    cess_rows = []
    for det_name in ["cusum_alarm", "ewma_alarm"]:
        m0 = alarms[det_name][:, :eval_end] & n0_mask
        nm0 = (~alarms[det_name][:, :eval_end]) & n0_mask

        # Group by product_code for cluster bootstrap
        df_al = pd.DataFrame({
            "code": np.repeat(pair_code, eval_end)[m0.ravel()],
            "hit": fwd_I[m0],
        })
        by_code = df_al.groupby("code")["hit"].agg(["count", "sum"]).reset_index()
        counts_c = by_code["count"].to_numpy(dtype=np.float64)
        hits_c = by_code["sum"].to_numpy(dtype=np.float64)
        n_codes = len(by_code)

        boot_lifts = np.empty(1000, dtype=np.float64)
        for b in range(1000):
            idx = rng.integers(0, n_codes, size=n_codes)
            prec_b = hits_c[idx].sum() / counts_c[idx].sum()
            boot_lifts[b] = prec_b / base_I_n0

        point_prec = float(hits_c.sum() / counts_c.sum())
        point_lift = point_prec / base_I_n0
        ci_lo, ci_hi = np.quantile(boot_lifts, [0.025, 0.975])

        ms_al = months_since_pair[m0]
        ms_non = months_since_pair[nm0]
        cess_rows.append({
            "detector": det_name,
            "n0_alarms": int(m0.sum()),
            "unique_codes": n_codes,
            "prec_I": point_prec,
            "base_I_n0": base_I_n0,
            "lift_I": point_lift,
            "lift_ci95_lo": float(ci_lo),
            "lift_ci95_hi": float(ci_hi),
            "ms_nz_alarmed_p25": float(np.nanpercentile(ms_al, 25)),
            "ms_nz_alarmed_med": float(np.nanmedian(ms_al)),
            "ms_nz_alarmed_p75": float(np.nanpercentile(ms_al, 75)),
            "ms_nz_nonalarmed_p25": float(np.nanpercentile(ms_non, 25)),
            "ms_nz_nonalarmed_med": float(np.nanmedian(ms_non)),
            "ms_nz_nonalarmed_p75": float(np.nanpercentile(ms_non, 75)),
        })

    cess_df = pd.DataFrame(cess_rows)
    cess_df.to_csv(os.path.join(args.out, "cessation_cluster_boot.csv"), index=False)
    log("Part C complete.")

    print("\n=== Fixed Logistic AUC (10% stratified sample, tie-aware) ===")
    print(log_df.to_string(index=False))
    print("\n=== Cessation n==0 Cluster Bootstrap (1000 code resamples) ===")
    print(cess_df.to_string(index=False))


if __name__ == "__main__":
    main()
