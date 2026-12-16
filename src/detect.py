#!/usr/bin/env python3
"""
Run baseline disproportionality methods (PRR, ROR) and sequential detectors
(CUSUM, EWMA) on the monthly panel.

Usage:
  python src/detect.py --panel data/interim/panel.parquet --out data/interim
"""
import argparse, os
import numpy as np
import pandas as pd


def first_alarm_month(mask_2d, months):
    has_alarm = mask_2d.any(axis=1)
    idx = np.argmax(mask_2d, axis=1)
    return [months[i] if ok else None for ok, i in zip(has_alarm, idx)]


def calibrate_threshold(series_2d, control_mask, grid, target_arl=60.0):
    ctrl = series_2d[control_mask]
    if len(ctrl) == 0:
        return float(grid[len(grid) // 2])
    n_months = ctrl.shape[1]
    best_h = float(grid[0])
    best_diff = float("inf")
    for h in grid:
        crossed = ctrl >= h
        has_cross = crossed.any(axis=1)
        first_idx = np.where(has_cross, np.argmax(crossed, axis=1) + 1, n_months)
        arl = float(first_idx.mean())
        diff = abs(arl - target_arl)
        if diff < best_diff:
            best_diff = diff
            best_h = float(h)
    return best_h


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--panel", default="data/interim/panel.parquet")
    ap.add_argument("--out", default="data/interim")
    args = ap.parse_args()

    panel = pd.read_parquet(args.panel)
    panel = panel.sort_values(["product_code", "term", "month"]).reset_index(drop=True)

    months = sorted(panel["month"].unique())
    n_months = len(months)
    month_idx = {m: i for i, m in enumerate(months)}

    pairs = (
        panel[["product_code", "term", "dominant_recall_class"]]
        .drop_duplicates(subset=["product_code", "term"])
        .sort_values(["product_code", "term"])
        .reset_index(drop=True)
    )
    n_pairs = len(pairs)
    pair_idx = {(pc, t): i for i, (pc, t) in enumerate(zip(pairs["product_code"], pairs["term"]))}

    # Build (n_pairs, n_months) count matrix
    n_mat = np.zeros((n_pairs, n_months), dtype=np.float64)
    p_i = [pair_idx[(pc, t)] for pc, t in zip(panel["product_code"], panel["term"])]
    m_i = [month_idx[m] for m in panel["month"]]
    n_mat[p_i, m_i] = panel["n"].to_numpy(dtype=np.float64)

    # Marginals per month
    # code_total: sum of n over terms for each product_code
    df_n = pd.DataFrame(n_mat)
    df_n["product_code"] = pairs["product_code"].values
    code_total_per_pc = df_n.groupby("product_code").transform("sum").to_numpy(dtype=np.float64)

    df_t = pd.DataFrame(n_mat)
    df_t["term"] = pairs["term"].values
    term_total_per_term = df_t.groupby("term").transform("sum").to_numpy(dtype=np.float64)

    all_total = n_mat.sum(axis=0, keepdims=True)

    # Expected count and standardized residual
    with np.errstate(divide="ignore", invalid="ignore"):
        e_mat = np.where(all_total > 0, (code_total_per_pc * term_total_per_term) / all_total, 0.0)
    z_mat = (n_mat - e_mat) / np.sqrt(np.maximum(e_mat, 1.0))

    # Cumulative 2x2 table for PRR and ROR
    a = np.cumsum(n_mat, axis=1)
    cum_code = np.cumsum(code_total_per_pc, axis=1)
    cum_term = np.cumsum(term_total_per_term, axis=1)
    cum_all = np.cumsum(all_total, axis=1)

    b = cum_code - a
    c = cum_term - a
    d = cum_all - cum_code - cum_term + a
    N = a + b + c + d

    # B1: Cumulative PRR with Evans criteria (PRR >= 2, chi2 >= 4, a >= 3)
    with np.errstate(divide="ignore", invalid="ignore"):
        prr = (a / (a + b)) / (c / (c + d))
        denom_chi2 = (a + b) * (c + d) * (a + c) * (b + d)
        chi2 = np.where(denom_chi2 > 0, N * ((a * d - b * c) ** 2) / denom_chi2, 0.0)
    prr_alarm = (prr >= 2.0) & (chi2 >= 4.0) & (a >= 3.0)

    # B2: Cumulative ROR lower bound > 1
    valid_ror = (a > 0) & (b > 0) & (c > 0) & (d > 0)
    with np.errstate(divide="ignore", invalid="ignore"):
        ror = np.where(valid_ror, (a * d) / (b * c), np.nan)
        se = np.where(valid_ror, np.sqrt(1.0 / a + 1.0 / b + 1.0 / c + 1.0 / d), np.nan)
        ror_lb = np.exp(np.log(ror) - 1.96 * se)
    ror_alarm = valid_ror & (ror_lb > 1.0)

    # D1: CUSUM (k = 0.5)
    k = 0.5
    cusum = np.zeros_like(z_mat)
    for t in range(n_months):
        prev = cusum[:, t - 1] if t > 0 else 0.0
        cusum[:, t] = np.maximum(0.0, prev + z_mat[:, t] - k)

    # D2: EWMA (lam = 0.2)
    lam = 0.2
    ewma = np.zeros_like(z_mat)
    for t in range(n_months):
        prev = ewma[:, t - 1] if t > 0 else 0.0
        ewma[:, t] = lam * z_mat[:, t] + (1.0 - lam) * prev

    # Calibrate thresholds to ARL0 = 60 months on control pairs (no recall class)
    control_mask = pairs["dominant_recall_class"].isna().to_numpy()
    h_cusum = calibrate_threshold(cusum, control_mask, np.linspace(0.5, 25.0, 491), target_arl=60.0)
    h_ewma = calibrate_threshold(ewma, control_mask, np.linspace(0.2, 10.0, 491), target_arl=60.0)

    cusum_alarm = cusum >= h_cusum
    ewma_alarm = ewma >= h_ewma

    out_df = pd.DataFrame({
        "product_code": pairs["product_code"],
        "term": pairs["term"],
        "dominant_recall_class": pairs["dominant_recall_class"],
        "first_alarm_prr": first_alarm_month(prr_alarm, months),
        "first_alarm_ror": first_alarm_month(ror_alarm, months),
        "cusum_max": cusum.max(axis=1),
        "ewma_max": ewma.max(axis=1),
        "first_alarm_cusum": first_alarm_month(cusum_alarm, months),
        "first_alarm_ewma": first_alarm_month(ewma_alarm, months),
    })

    os.makedirs(args.out, exist_ok=True)
    out_path = os.path.join(args.out, "detector_stats.parquet")
    out_df.to_parquet(out_path, index=False)

    print(f"pairs: {n_pairs}")
    print(f"months: {n_months}")
    print(f"alarms PRR: {int(out_df['first_alarm_prr'].notna().sum())}")
    print(f"alarms ROR: {int(out_df['first_alarm_ror'].notna().sum())}")
    print(f"alarms CUSUM: {int(out_df['first_alarm_cusum'].notna().sum())}")
    print(f"alarms EWMA: {int(out_df['first_alarm_ewma'].notna().sum())}")
    print(f"calibrated CUSUM threshold: {h_cusum:.4f}")
    print(f"calibrated EWMA threshold: {h_ewma:.4f}")
    print("wrote", out_path)


if __name__ == "__main__":
    main()
