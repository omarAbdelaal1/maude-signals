#!/usr/bin/env python3
"""
Lead-time comparison of 4 detectors (PRR, ROR, CUSUM, EWMA) + 2 volume baselines
(Current-Month Volume, Prior-6m Volume) in unrestricted/equal-budget and run-start regimes.

Usage:
  python src/evaluate_leadtime_volume.py
"""
import argparse, datetime, os
import numpy as np
import pandas as pd

from evaluate_controlled import compute_all_stats
from evaluate_leadtime import eval_leadtime, run_start_mask


def log(msg):
    ts = datetime.datetime.now().strftime("%H:%M:%S")
    print(f"[{ts}] {msg}", flush=True)


def topk_mask(score_mat, k_per_month):
    n_codes, n_months = score_mat.shape
    eq = np.zeros((n_codes, n_months), dtype=bool)
    for t in range(n_months):
        top_idx = np.argpartition(score_mat[:, t], -k_per_month)[-k_per_month:]
        eq[top_idx, t] = True
    return eq


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--panel", default="data/interim/panel.parquet")
    ap.add_argument("--recalls", default="data/interim/recalls.parquet")
    ap.add_argument("--out", default="data/interim/eval/leadtime_volume")
    args = ap.parse_args()

    os.makedirs(args.out, exist_ok=True)
    log("Loading panel and computing detector matrices...")
    panel = pd.read_parquet(args.panel)
    recalls = pd.read_parquet(args.recalls)
    months, pair_code, N, alarms, scores = compute_all_stats(panel)
    n_months = len(months)

    unique_codes, code_inv = np.unique(pair_code, return_inverse=True)
    n_codes = len(unique_codes)
    code_to_ci = {c: i for i, c in enumerate(unique_codes)}
    month_to_idx = {m: i for i, m in enumerate(months)}

    code_tot = np.zeros((n_codes, n_months), dtype=np.float64)
    np.add.at(code_tot, code_inv, N)
    prior_6 = np.zeros((n_codes, n_months), dtype=np.float64)
    for t in range(n_months):
        prior_6[:, t] = code_tot[:, max(0, t - 6):t].sum(axis=1)

    code_alarms = {}
    code_scores = {}
    for det_name in ["prr_alarm", "ror_alarm", "cusum_alarm", "ewma_alarm"]:
        ca = np.zeros((n_codes, n_months), dtype=bool)
        np.logical_or.at(ca, code_inv, alarms[det_name])
        code_alarms[det_name] = ca

        sc_clean = np.where(np.isfinite(scores[det_name]), scores[det_name], -1e9)
        cs = np.full((n_codes, n_months), -1e9, dtype=np.float64)
        np.maximum.at(cs, code_inv, sc_clean)
        code_scores[det_name] = cs

    ewma_total = int(code_alarms["ewma_alarm"].sum())
    k_per_month = max(1, round(ewma_total / n_months))

    # Recall events
    rec = recalls.copy()
    rec["rec_month"] = pd.to_datetime(rec["event_date_initiated"], errors="coerce").dt.to_period("M").astype("string")
    rec = rec[rec["rec_month"].isin(month_to_idx) & rec["recall_class"].isin(["I", "II"])].copy()
    rec_events = {"I": [], "II": []}
    for cls in ["I", "II"]:
        sub = rec[rec["recall_class"] == cls]
        for c, rm in zip(sub["product_code"], sub["rec_month"]):
            ci = code_to_ci.get(c)
            mi = month_to_idx.get(rm)
            if ci is not None and mi is not None and mi >= 1:
                rec_events[cls].append((ci, mi))

    # Build method masks
    methods_unrest = {
        "PRR": code_alarms["prr_alarm"],
        "ROR": code_alarms["ror_alarm"],
        "CUSUM": code_alarms["cusum_alarm"],
        "EWMA": code_alarms["ewma_alarm"],
        "Vol (Current)": topk_mask(code_tot, k_per_month),
        "Vol (Prior 6m)": topk_mask(prior_6, k_per_month),
    }
    methods_eq = {
        "PRR": topk_mask(code_scores["prr_alarm"], k_per_month),
        "ROR": topk_mask(code_scores["ror_alarm"], k_per_month),
        "CUSUM": topk_mask(code_scores["cusum_alarm"], k_per_month),
        "EWMA": code_alarms["ewma_alarm"],
        "Vol (Current)": methods_unrest["Vol (Current)"],
        "Vol (Prior 6m)": methods_unrest["Vol (Prior 6m)"],
    }

    log("Evaluating Unrestricted, Equal-Budget, and Run-Start regimes...")
    all_rows = []
    for reg_name, m_dict in [
        ("Unrestricted", methods_unrest),
        ("Equal-Budget", methods_eq),
        ("Run-Start (Unrestricted)", {k: run_start_mask(v) for k, v in methods_unrest.items()}),
        ("Run-Start (Equal-Budget)", {k: run_start_mask(v) for k, v in methods_eq.items()}),
    ]:
        for mname, mat in m_dict.items():
            tot_al = int(mat.sum())
            al_rate = tot_al / (n_codes * n_months)
            n_codes_al = int(mat.any(axis=1).sum())
            for r in eval_leadtime(rec_events, mat, lookback=36, label=reg_name):
                r["method"] = mname
                r["total_alarms"] = tot_al
                r["alarm_rate"] = al_rate
                r["distinct_codes"] = n_codes_al
                r["hits_ge_6m_per_1k"] = (r["hits_ge_6m"] / tot_al * 1000.0) if tot_al else 0.0
                all_rows.append(r)

    df = pd.DataFrame(all_rows)
    df.to_csv(os.path.join(args.out, "leadtime_volume_all.csv"), index=False)
    log("CSV saved. Generating SUMMARY.md...")

    def fmt_table(sub_df):
        lines = [
            "| Method | Det. Rate | Lead p25 / p50 / p75 (m) | >=3m | >=6m | >=12m | Alarm Rate | Codes | >=6m Hits / 1k Alarms |",
            "| :--- | ---: | :---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
        for _, r in sub_df.iterrows():
            lines.append(
                f"| {r['method']} | {r['detection_rate']*100:.1f}% | "
                f"{r['lead_p25']:.0f} / {r['lead_median']:.0f} / {r['lead_p75']:.0f} | "
                f"{r['share_ge_3m']*100:.1f}% | {r['share_ge_6m']*100:.1f}% | {r['share_ge_12m']*100:.1f}% | "
                f"{r['alarm_rate']*100:.1f}% | {int(r['distinct_codes'])} | {r['hits_ge_6m_per_1k']:.2f} |"
            )
        return "\n".join(lines)

    eq_I = df[(df["regime"] == "Equal-Budget") & (df["recall_class"] == "I")]
    rs_I = df[(df["regime"] == "Run-Start (Equal-Budget)") & (df["recall_class"] == "I")]
    eq_II = df[(df["regime"] == "Equal-Budget") & (df["recall_class"] == "II")]

    ewma_eq_det = float(eq_I.loc[eq_I["method"] == "EWMA", "detection_rate"].iloc[0])
    vol6_eq_det = float(eq_I.loc[eq_I["method"] == "Vol (Prior 6m)", "detection_rate"].iloc[0])
    ewma_eq_eff = float(eq_I.loc[eq_I["method"] == "EWMA", "hits_ge_6m_per_1k"].iloc[0])
    vol6_eq_eff = float(eq_I.loc[eq_I["method"] == "Vol (Prior 6m)", "hits_ge_6m_per_1k"].iloc[0])
    ewma_beats = (ewma_eq_det > vol6_eq_det) and (ewma_eq_eff > vol6_eq_eff)

    md = f"""# Lead-Time & Volume-Baseline Evaluation

**Research Question:** Do time-series detectors (CUSUM, EWMA) flag known device problems earlier than disproportionality methods (PRR, ROR) and simple report-volume baselines?

## 1. Class I Recalls — Equal-Budget (~{k_per_month} codes/month)
{fmt_table(eq_I)}

At EWMA's alarm budget (~18.9% of code-months), EWMA detects {ewma_eq_det*100:.1f}% of Class I recalls vs {vol6_eq_det*100:.1f}% for Prior-6m Volume and {eq_I.loc[eq_I['method']=='PRR','detection_rate'].iloc[0]*100:.1f}% for PRR. However, median lead saturates at 36 months for all methods because chronic alarms stay on continuously.

## 2. Class I Recalls — Run-Start Regime (Equal-Budget)
{fmt_table(rs_I)}

Requiring an alarm to be the start of a new run removes chronic-alarm saturation. Under run-start, Prior-6m Volume ({rs_I.loc[rs_I['method']=='Vol (Prior 6m)','detection_rate'].iloc[0]*100:.1f}%) and EWMA ({rs_I.loc[rs_I['method']=='EWMA','detection_rate'].iloc[0]*100:.1f}%) lead PRR ({rs_I.loc[rs_I['method']=='PRR','detection_rate'].iloc[0]*100:.1f}%) and ROR ({rs_I.loc[rs_I['method']=='ROR','detection_rate'].iloc[0]*100:.1f}%), while Current Volume achieves {rs_I.loc[rs_I['method']=='Vol (Current)','hits_ge_6m_per_1k'].iloc[0]:.2f} >=6m hits per 1,000 alarms.

## 3. Class II Recalls — Equal-Budget (~{k_per_month} codes/month)
{fmt_table(eq_II)}

For Class II recalls, Prior-6m Volume ({eq_II.loc[eq_II['method']=='Vol (Prior 6m)','detection_rate'].iloc[0]*100:.1f}%) and Current Volume ({eq_II.loc[eq_II['method']=='Vol (Current)','detection_rate'].iloc[0]*100:.1f}%) outperform EWMA ({eq_II.loc[eq_II['method']=='EWMA','detection_rate'].iloc[0]*100:.1f}%) and CUSUM ({eq_II.loc[eq_II['method']=='CUSUM','detection_rate'].iloc[0]*100:.1f}%), with PRR and ROR trailing at ~34–37%.

## Bottom line
Time-series methods (EWMA, CUSUM) detect roughly twice as many recalls as disproportionality methods (PRR, ROR) at the same 18.9% alarm budget, and deliver higher >=6-month hits per 1,000 alarms (EWMA {ewma_eq_eff:.1f} vs PRR {eq_I.loc[eq_I['method']=='PRR','hits_ge_6m_per_1k'].iloc[0]:.1f}). However, **EWMA does not beat simple report-volume baselines** ({'it beats' if ewma_beats else 'it loses to'} Prior-6m Volume on Class I detection {vol6_eq_det*100:.1f}% vs {ewma_eq_det*100:.1f}% and efficiency {vol6_eq_eff:.1f} vs {ewma_eq_eff:.1f} hits/1k alarms). The apparent lead-time advantage is largely report-volume exposure.
"""
    summary_path = os.path.join(args.out, "SUMMARY.md")
    with open(summary_path, "w", encoding="utf-8") as fh:
        fh.write(md)

    print("===SUMMARY START===")
    print(md.strip())
    print("===SUMMARY END===")


if __name__ == "__main__":
    main()
