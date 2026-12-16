import json
import os
import time
from datetime import datetime
import numpy as np
import pandas as pd


def ts(msg: str) -> None:
    print(f"[{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}] {msg}", flush=True)


def main() -> None:
    t0 = time.time()
    out_dir = "maude-signals/data/interim/eval/casecrossover"
    os.makedirs(out_dir, exist_ok=True)

    ts("Step 1: Loading panel.parquet and recalls.parquet...")
    panel = pd.read_parquet(
        "maude-signals/data/interim/panel.parquet",
        columns=["product_code", "month", "n"],
    )
    recalls = pd.read_parquet(
        "maude-signals/data/interim/recalls.parquet",
        columns=["product_code", "recall_initiation_date", "event_date_initiated", "recall_class"],
    )
    ts(f"Loaded panel ({len(panel):,} rows) and recalls ({len(recalls):,} rows).")

    ts("Step 2: Building code x month pivot matrix...")
    code_month = panel.groupby(["product_code", "month"], as_index=False)["n"].sum()
    pivot = code_month.pivot(index="product_code", columns="month", values="n").fillna(0.0)
    pivot = pivot.reindex(sorted(pivot.columns), axis=1)
    months = list(pivot.columns)
    month_to_idx = {m: i for i, m in enumerate(months)}
    n_codes, n_months = pivot.shape
    mat = pivot.to_numpy(dtype=np.float64)
    code_to_row = {c: i for i, c in enumerate(pivot.index)}
    ts(f"Pivot matrix built: {n_codes} codes x {n_months} months ({months[0]} to {months[-1]}).")

    ts("Step 3: Processing recall events (Class I and Class II)...")
    recalls["r_date"] = recalls["recall_initiation_date"].fillna(recalls["event_date_initiated"])
    recalls["r_month"] = pd.to_datetime(recalls["r_date"], errors="coerce").dt.to_period("M").astype(str)
    recalls = recalls[recalls["recall_class"].isin(["I", "II"])].copy()
    recalls = recalls[recalls["product_code"].isin(code_to_row) & recalls["r_month"].isin(month_to_idx)]
    recall_events = recalls[["product_code", "r_month", "recall_class"]].drop_duplicates()
    ts(f"Filtered to {len(recall_events):,} unique (code, month, class) recall events.")

    # Map each code to all its recall month indices (any class) for control exclusion
    code_all_recall_idxs = {}
    for c, m in zip(recall_events["product_code"], recall_events["r_month"]):
        code_all_recall_idxs.setdefault(c, set()).add(month_to_idx[m])

    ts("Step 4: Computing baselines, recall lag ratios (k=1..6), and control ratios...")
    # Precompute 24-month rolling median ending at t - 7 for each code?
    # Since we only need it for codes with recalls, let's compute per recall-code.
    recall_rows = []
    control_rows = []
    codes_with_recalls = sorted(recall_events["product_code"].unique())

    # Precompute within-code percentile ranks for Step 6 (volume-free comparison)
    # Using average rank / n_months * 100
    pct_mat = np.zeros_like(mat)
    for r in range(n_codes):
        s = pd.Series(mat[r])
        pct_mat[r] = s.rank(method="average").to_numpy() / n_months * 100.0

    # Cache baselines for codes with recalls: baseline[r, t] = median(mat[r, t-30 : t-6])
    # Require full 24 months (t >= 30)
    for c in codes_with_recalls:
        r = code_to_row[c]
        row_vals = mat[r]
        r_idxs = code_all_recall_idxs[c]

        # Control months: t >= 30 and not within 6 months of any recall for code c
        for t in range(30, n_months):
            if any(abs(t - r_idx) <= 6 for r_idx in r_idxs):
                continue
            base = np.median(row_vals[t - 30 : t - 6])
            ratio = row_vals[t] / (base + 1.0)
            control_rows.append((c, t, ratio))

    for c, m, r_cls in zip(
        recall_events["product_code"], recall_events["r_month"], recall_events["recall_class"]
    ):
        r = code_to_row[c]
        t_r = month_to_idx[m]
        row_vals = mat[r]
        # Baseline: 24 months ending at t_r - 7 -> indices [t_r - 30, t_r - 7] inclusive -> slice [t_r - 30 : t_r - 6]
        if t_r < 30:
            continue
        base = np.median(row_vals[t_r - 30 : t_r - 6])
        for k in range(1, 7):
            t_k = t_r - k
            ratio = row_vals[t_k] / (base + 1.0)
            pct = pct_mat[r, t_k]
            recall_rows.append((c, r_cls, m, k, row_vals[t_k], base, ratio, pct))

    df_rec = pd.DataFrame(
        recall_rows,
        columns=["product_code", "recall_class", "recall_month", "k", "n", "baseline", "ratio", "pct_rank"],
    )
    df_ctrl = pd.DataFrame(control_rows, columns=["product_code", "t_idx", "ratio"])
    ts(f"Computed {len(df_rec):,} recall lag observations and {len(df_ctrl):,} control observations.")

    ts("Step 5: Running code-level bootstrap (1000 resamples) and computing summary metrics...")
    rng = np.random.default_rng(42)
    n_boot = 1000
    summary_rows = []

    for r_cls in ["I", "II"]:
        sub_rec = df_rec[df_rec["recall_class"] == r_cls]
        cls_codes = sub_rec["product_code"].unique()
        sub_ctrl = df_ctrl[df_ctrl["product_code"].isin(cls_codes)]

        ctrl_med = float(sub_ctrl["ratio"].median())
        ctrl_gt2 = float((sub_ctrl["ratio"] > 2.0).mean())

        # Group by code for fast bootstrap
        ctrl_by_code = {c: g["ratio"].to_numpy() for c, g in sub_ctrl.groupby("product_code")}

        for k in range(1, 7):
            sub_k = sub_rec[sub_rec["k"] == k]
            rec_med = float(sub_k["ratio"].median())
            rec_gt2 = float((sub_k["ratio"] > 2.0).mean())
            ratio_of_meds = rec_med / ctrl_med if ctrl_med > 0 else np.nan
            pct_med = float(sub_k["pct_rank"].median())
            pct_mean = float(sub_k["pct_rank"].mean())

            rec_by_code = {c: g["ratio"].to_numpy() for c, g in sub_k.groupby("product_code")}
            boot_ratios = []
            n_c = len(cls_codes)
            for _ in range(n_boot):
                sampled = rng.choice(cls_codes, size=n_c, replace=True)
                r_vals = np.concatenate([rec_by_code[c] for c in sampled if c in rec_by_code])
                c_vals = np.concatenate([ctrl_by_code[c] for c in sampled if c in ctrl_by_code])
                cm = np.median(c_vals)
                if cm > 0:
                    boot_ratios.append(np.median(r_vals) / cm)
            ci_low, ci_high = np.percentile(boot_ratios, [2.5, 97.5])

            summary_rows.append(
                {
                    "recall_class": r_cls,
                    "k": k,
                    "n_recall_obs": len(sub_k),
                    "n_codes": n_c,
                    "recall_median_ratio": rec_med,
                    "control_median_ratio": ctrl_med,
                    "ratio_of_medians": ratio_of_meds,
                    "ci_95_low": float(ci_low),
                    "ci_95_high": float(ci_high),
                    "recall_share_gt2": rec_gt2,
                    "control_share_gt2": ctrl_gt2,
                    "recall_median_pct_rank": pct_med,
                    "recall_mean_pct_rank": pct_mean,
                }
            )

    df_summary = pd.DataFrame(summary_rows)
    df_summary.to_csv(os.path.join(out_dir, "summary.csv"), index=False)
    df_summary.to_json(os.path.join(out_dir, "summary.json"), orient="records", indent=2)
    df_rec.to_parquet(os.path.join(out_dir, "recall_lag_obs.parquet"), index=False)
    ts(f"Saved results to {out_dir}. Total elapsed: {time.time() - t0:.1f}s.")
    print("\n=== SUMMARY ===")
    print(df_summary.to_string(index=False))


if __name__ == "__main__":
    main()
