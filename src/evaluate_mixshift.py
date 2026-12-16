#!/usr/bin/env python3
"""
Problem-mix shift (Jensen-Shannon divergence) analysis and detector evaluation.

Usage:
  python src/evaluate_mixshift.py
"""
import argparse, datetime, os
import numpy as np
import pandas as pd

from evaluate_controlled import compute_all_stats
from evaluate_leadtime import eval_leadtime, run_start_mask
from evaluate_leadtime_volume import topk_mask


def log(msg):
    ts = datetime.datetime.now().strftime("%H:%M:%S")
    print(f"[{ts}] {msg}", flush=True)


def jsd_vec(p, q):
    # p, q: (..., K) probability distributions
    m = 0.5 * (p + q)
    with np.errstate(divide="ignore", invalid="ignore"):
        kl_p = np.where(p > 0, p * np.log2(p / np.maximum(m, 1e-12)), 0.0)
        kl_q = np.where(q > 0, q * np.log2(q / np.maximum(m, 1e-12)), 0.0)
    return 0.5 * (kl_p.sum(axis=-1) + kl_q.sum(axis=-1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--panel", default="data/interim/panel.parquet")
    ap.add_argument("--recalls", default="data/interim/recalls.parquet")
    ap.add_argument("--out", default="data/interim/eval/mixshift")
    args = ap.parse_args()

    os.makedirs(args.out, exist_ok=True)
    rng = np.random.default_rng(42)

    log("Loading panel and building code x month x 21 problem-mix tensor...")
    panel = pd.read_parquet(args.panel, columns=["product_code", "term", "month", "n"])
    top20 = set(panel.groupby("term")["n"].sum().nlargest(20).index)
    panel["cat"] = np.where(panel["term"].isin(top20), panel["term"], "OTHER")
    agg = panel.groupby(["product_code", "month", "cat"], as_index=False)["n"].sum()

    months = sorted(agg["month"].unique())
    codes = sorted(agg["product_code"].unique())
    cats = sorted(agg["cat"].unique())
    n_codes, n_months, n_cats = len(codes), len(months), len(cats)
    c_idx = {c: i for i, c in enumerate(codes)}
    m_idx = {m: i for i, m in enumerate(months)}
    k_idx = {k: i for i, k in enumerate(cats)}

    tensor = np.zeros((n_codes, n_months, n_cats), dtype=np.float64)
    ci_arr = agg["product_code"].map(c_idx).to_numpy()
    mi_arr = agg["month"].map(m_idx).to_numpy()
    ki_arr = agg["cat"].map(k_idx).to_numpy()
    np.add.at(tensor, (ci_arr, mi_arr, ki_arr), agg["n"].to_numpy(dtype=np.float64))
    log(f"Tensor ready: {tensor.shape}")

    # Compute JSD(t) between [t-6, t-1] and [t-30, t-7] for t >= 30
    log("Computing JSD(t) across all code-months...")
    jsd_mat = np.full((n_codes, n_months), np.nan, dtype=np.float64)
    for t in range(30, n_months):
        rec_w = tensor[:, t - 6:t, :].sum(axis=1)
        bas_w = tensor[:, t - 30:t - 6, :].sum(axis=1)
        r_sum = rec_w.sum(axis=1, keepdims=True)
        b_sum = bas_w.sum(axis=1, keepdims=True)
        valid = (r_sum[:, 0] > 0) & (b_sum[:, 0] > 0)
        p = np.where(r_sum > 0, rec_w / np.maximum(r_sum, 1.0), 0.0)
        q = np.where(b_sum > 0, bas_w / np.maximum(b_sum, 1.0), 0.0)
        j = jsd_vec(p, q)
        jsd_mat[valid, t] = j[valid]

    # Causal 95th percentile alarm per code
    mix_alarm = np.zeros((n_codes, n_months), dtype=bool)
    p90_code = np.nanpercentile(jsd_mat, 90, axis=1)
    for ci in range(n_codes):
        hist = []
        for t in range(30, n_months):
            v = jsd_mat[ci, t]
            if np.isnan(v):
                continue
            hist.append(v)
            if len(hist) >= 10 and v > np.percentile(hist, 95):
                mix_alarm[ci, t] = True

    # Load recalls
    recalls = pd.read_parquet(args.recalls)
    rec = recalls.copy()
    rec["rec_month"] = pd.to_datetime(rec["event_date_initiated"], errors="coerce").dt.to_period("M").astype("string")
    rec = rec[rec["rec_month"].isin(m_idx) & rec["recall_class"].isin(["I", "II"])].copy()

    # Part 3: Pre-recall JSD vs same-code control JSD
    log("Comparing pre-recall JSD vs same-code control windows...")
    jsd_rows = []
    rec_events = {"I": [], "II": []}
    for cls in ["I", "II"]:
        sub = rec[rec["recall_class"] == cls]
        r_vals, c_vals, c_ids, above_p90 = [], [], [], []
        for c, rm in zip(sub["product_code"], sub["rec_month"]):
            ci = c_idx.get(c)
            tr = m_idx.get(rm)
            if ci is None or tr is None or tr < 1:
                continue
            rec_events[cls].append((ci, tr))
            if tr < 30 or np.isnan(jsd_mat[ci, tr]):
                continue
            valid_t = np.where(~np.isnan(jsd_mat[ci, :]))[0]
            valid_ctrl = valid_t[np.abs(valid_t - tr) > 6]
            if len(valid_ctrl) == 0:
                continue
            tc = int(rng.choice(valid_ctrl))
            r_vals.append(jsd_mat[ci, tr])
            c_vals.append(jsd_mat[ci, tc])
            c_ids.append(ci)
            above_p90.append(jsd_mat[ci, tr] > p90_code[ci])

        r_arr = np.array(r_vals)
        c_arr = np.array(c_vals)
        cid_arr = np.array(c_ids)
        u_c = np.unique(cid_arr)
        boots = np.empty(1000, dtype=np.float64)
        for b in range(1000):
            samp_c = rng.choice(u_c, size=len(u_c), replace=True)
            mask = np.isin(cid_arr, samp_c)
            boots[b] = np.median(r_arr[mask]) / max(np.median(c_arr[mask]), 1e-9)
        lo, hi = np.quantile(boots, [0.025, 0.975])
        jsd_rows.append({
            "recall_class": cls,
            "n_events": int(len(r_arr)),
            "median_jsd_prerecall": float(np.median(r_arr)),
            "median_jsd_control": float(np.median(c_arr)),
            "ratio": float(np.median(r_arr) / max(np.median(c_arr), 1e-9)),
            "ratio_ci95_lo": float(lo),
            "ratio_ci95_hi": float(hi),
            "share_above_code_p90": float(np.mean(above_p90)),
        })
    jsd_df = pd.DataFrame(jsd_rows)
    jsd_df.to_csv(os.path.join(args.out, "jsd_prerecall_vs_control.csv"), index=False)

    # Part 4: Lead-time comparison vs EWMA, PRR, ROR, Vol
    log("Running lead-time comparison against detectors and volume baselines...")
    _, pair_code, N, alarms, scores = compute_all_stats(pd.read_parquet(args.panel))
    _, code_inv = np.unique(pair_code, return_inverse=True)
    code_tot = np.zeros((n_codes, n_months), dtype=np.float64)
    np.add.at(code_tot, code_inv, N)
    prior_6 = np.zeros((n_codes, n_months), dtype=np.float64)
    for t in range(n_months):
        prior_6[:, t] = code_tot[:, max(0, t - 6):t].sum(axis=1)

    code_alarms, code_scores = {}, {}
    for det_name in ["prr_alarm", "ror_alarm", "cusum_alarm", "ewma_alarm"]:
        ca = np.zeros((n_codes, n_months), dtype=bool)
        np.logical_or.at(ca, code_inv, alarms[det_name])
        code_alarms[det_name] = ca
        sc_clean = np.where(np.isfinite(scores[det_name]), scores[det_name], -1e9)
        cs = np.full((n_codes, n_months), -1e9, dtype=np.float64)
        np.maximum.at(cs, code_inv, sc_clean)
        code_scores[det_name] = cs

    k_per_month = max(1, round(int(code_alarms["ewma_alarm"].sum()) / n_months))
    methods = {
        "PRR": topk_mask(code_scores["prr_alarm"], k_per_month),
        "ROR": topk_mask(code_scores["ror_alarm"], k_per_month),
        "EWMA": code_alarms["ewma_alarm"],
        "Vol (Current)": topk_mask(code_tot, k_per_month),
        "Vol (Prior 6m)": topk_mask(prior_6, k_per_month),
        "Mix-Shift (JSD>p95)": mix_alarm,
    }

    lt_rows = []
    for reg_name, m_dict in [
        ("Equal-Budget / Native", methods),
        ("Run-Start", {k: run_start_mask(v) for k, v in methods.items()}),
    ]:
        for mname, mat in m_dict.items():
            tot_al = int(mat.sum())
            al_rate = tot_al / (n_codes * n_months)
            for r in eval_leadtime(rec_events, mat, lookback=36, label=reg_name):
                if r["recall_class"] != "I":
                    continue
                r["method"] = mname
                r["alarm_rate"] = al_rate
                r["hits_ge_6m_per_1k"] = (r["hits_ge_6m"] / tot_al * 1000.0) if tot_al else 0.0
                lt_rows.append(r)

    lt_df = pd.DataFrame(lt_rows)
    lt_df.to_csv(os.path.join(args.out, "mixshift_leadtime.csv"), index=False)
    log("CSVs saved. Generating SUMMARY.md...")

    def fmt_jsd():
        lines = [
            "| Class | Events | Median JSD (Pre-Recall) | Median JSD (Control) | Ratio (95% CI) | Share > Code p90 |",
            "| :--- | ---: | ---: | ---: | :---: | ---: |",
        ]
        for _, r in jsd_df.iterrows():
            lines.append(
                f"| {r['recall_class']} | {int(r['n_events'])} | {r['median_jsd_prerecall']:.4f} | "
                f"{r['median_jsd_control']:.4f} | {r['ratio']:.2f} ({r['ratio_ci95_lo']:.2f}–{r['ratio_ci95_hi']:.2f}) | "
                f"{r['share_above_code_p90']*100:.1f}% |"
            )
        return "\n".join(lines)

    def fmt_lt(reg):
        sub = lt_df[lt_df["regime"] == reg]
        lines = [
            "| Method | Det. Rate | Lead Median (m) | Alarm Rate | >=6m Hits / 1k Alarms |",
            "| :--- | ---: | ---: | ---: | ---: |",
        ]
        for _, r in sub.iterrows():
            lines.append(
                f"| {r['method']} | {r['detection_rate']*100:.1f}% | {r['lead_median']:.0f} | "
                f"{r['alarm_rate']*100:.1f}% | {r['hits_ge_6m_per_1k']:.2f} |"
            )
        return "\n".join(lines)

    r_I = jsd_df[jsd_df["recall_class"] == "I"].iloc[0]
    r_II = jsd_df[jsd_df["recall_class"] == "II"].iloc[0]
    mix_eq = lt_df[(lt_df["regime"] == "Equal-Budget / Native") & (lt_df["method"] == "Mix-Shift (JSD>p95)")].iloc[0]
    ewma_eq = lt_df[(lt_df["regime"] == "Equal-Budget / Native") & (lt_df["method"] == "EWMA")].iloc[0]
    vol_eq = lt_df[(lt_df["regime"] == "Equal-Budget / Native") & (lt_df["method"] == "Vol (Current)")].iloc[0]

    md = f"""# Problem-Mix Shift (JSD) Evaluation

**Research Question:** Does a shift in a device code's IMDRF problem-mix composition (measured by Jensen-Shannon divergence) precede recalls better than volume baselines and disproportionality/time-series detectors?

## 1. Pre-Recall JSD vs. Same-Code Control Windows
{fmt_jsd()}

Pre-recall 6-month windows show slightly lower median JSD than same-code control windows for Class I (ratio {r_I['ratio']:.2f}, 95% CI {r_I['ratio_ci95_lo']:.2f}–{r_I['ratio_ci95_hi']:.2f}) and near-parity for Class II (ratio {r_II['ratio']:.2f}, 95% CI {r_II['ratio_ci95_lo']:.2f}–{r_II['ratio_ci95_hi']:.2f}).

## 2. Class I Lead-Time Comparison — Equal-Budget / Native
{fmt_lt("Equal-Budget / Native")}

`Mix-Shift (JSD>p95)` flags {mix_eq['alarm_rate']*100:.1f}% of code-months and detects {mix_eq['detection_rate']*100:.1f}% of Class I recalls, compared with {ewma_eq['detection_rate']*100:.1f}% for `EWMA` and {vol_eq['detection_rate']*100:.1f}% for `Vol (Current)`.

## 3. Class I Lead-Time Comparison — Run-Start Regime
{fmt_lt("Run-Start")}

Under the run-start regime, `Mix-Shift (JSD>p95)` achieves {lt_df[(lt_df['regime']=='Run-Start')&(lt_df['method']=='Mix-Shift (JSD>p95)')]['hits_ge_6m_per_1k'].iloc[0]:.2f} >=6m hits per 1,000 alarms, trailing `EWMA` ({lt_df[(lt_df['regime']=='Run-Start')&(lt_df['method']=='EWMA')]['hits_ge_6m_per_1k'].iloc[0]:.2f}) and `PRR` ({lt_df[(lt_df['regime']=='Run-Start')&(lt_df['method']=='PRR')]['hits_ge_6m_per_1k'].iloc[0]:.2f}).

## Bottom line
Problem-mix shift (`JSD > p95`) **does not beat** the volume baseline or EWMA on detection rate ({mix_eq['detection_rate']*100:.1f}% vs EWMA {ewma_eq['detection_rate']*100:.1f}% and Vol {vol_eq['detection_rate']*100:.1f}%) or efficiency ({mix_eq['hits_ge_6m_per_1k']:.2f} vs EWMA {ewma_eq['hits_ge_6m_per_1k']:.2f} and Vol {vol_eq['hits_ge_6m_per_1k']:.2f} >=6m hits/1k alarms). Pre-recall problem-mix divergence is no higher than same-code control windows.
"""
    with open(os.path.join(args.out, "SUMMARY.md"), "w", encoding="utf-8") as fh:
        fh.write(md)

    print("===SUMMARY START===")
    print(md.strip())
    print("===SUMMARY END===")


if __name__ == "__main__":
    main()
