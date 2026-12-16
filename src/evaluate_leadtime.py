#!/usr/bin/env python3
"""
Lead-time comparison: disproportionality (PRR, ROR) vs time-series (CUSUM, EWMA)
on code x month matrices.

Usage:
  python src/evaluate_leadtime.py
"""
import argparse, datetime, os
import numpy as np
import pandas as pd

from evaluate_controlled import compute_all_stats


def log(msg):
    ts = datetime.datetime.now().strftime("%H:%M:%S")
    print(f"[{ts}] {msg}", flush=True)


def run_start_mask(mask):
    out = mask.copy()
    out[:, 1:] = mask[:, 1:] & (~mask[:, :-1])
    return out


def eval_leadtime(rec_events, alarm_mat, lookback=36, label="unrestricted"):
    rows = []
    for cls in ["I", "II"]:
        evs = rec_events[cls]
        leads = []
        for ci, tr in evs:
            lo = max(0, tr - lookback)
            hi = tr
            if hi <= lo:
                continue
            window = alarm_mat[ci, lo:hi]
            if window.any():
                first_off = int(np.argmax(window))
                m = lo + first_off
                leads.append(tr - m)
        n_ev = len(evs)
        arr = np.array(leads, dtype=np.float64)
        rows.append({
            "regime": label,
            "lookback": lookback,
            "recall_class": cls,
            "recalls": n_ev,
            "detected": int(len(arr)),
            "detection_rate": len(arr) / n_ev if n_ev else np.nan,
            "lead_p25": float(np.percentile(arr, 25)) if len(arr) else np.nan,
            "lead_median": float(np.median(arr)) if len(arr) else np.nan,
            "lead_p75": float(np.percentile(arr, 75)) if len(arr) else np.nan,
            "share_ge_3m": float((arr >= 3).mean()) if len(arr) else np.nan,
            "share_ge_6m": float((arr >= 6).mean()) if len(arr) else np.nan,
            "share_ge_12m": float((arr >= 12).mean()) if len(arr) else np.nan,
            "hits_ge_6m": int((arr >= 6).sum()) if len(arr) else 0,
        })
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--panel", default="data/interim/panel.parquet")
    ap.add_argument("--recalls", default="data/interim/recalls.parquet")
    ap.add_argument("--out", default="data/interim/eval/leadtime")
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

    # Aggregate alarms (any) and scores (max) to code x month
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

    # Recall events (code_idx, month_idx) for tr >= 1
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
    log(f"Recall events: Class I={len(rec_events['I'])}, Class II={len(rec_events['II'])}")

    # Equal-budget masks: match EWMA's total code-month alarms
    ewma_total = int(code_alarms["ewma_alarm"].sum())
    k_per_month = max(1, round(ewma_total / n_months))
    eq_alarms = {"ewma_alarm": code_alarms["ewma_alarm"]}
    for det_name in ["prr_alarm", "ror_alarm", "cusum_alarm"]:
        cs = code_scores[det_name]
        eq = np.zeros((n_codes, n_months), dtype=bool)
        for t in range(n_months):
            top_idx = np.argpartition(cs[:, t], -k_per_month)[-k_per_month:]
            eq[top_idx, t] = True
        eq_alarms[det_name] = eq

    # 1 & 2. Unrestricted vs Equal-Budget (36m lookback) + 3. Cost side
    log("Computing 36m unrestricted, equal-budget, and cost metrics...")
    lt_rows = []
    cost_rows = []
    for det_name in ["prr_alarm", "ror_alarm", "cusum_alarm", "ewma_alarm"]:
        for regime, mat in [("unrestricted", code_alarms[det_name]), ("equal_budget", eq_alarms[det_name])]:
            res = eval_leadtime(rec_events, mat, lookback=36, label=regime)
            for r in res:
                r["detector"] = det_name
                lt_rows.append(r)
                if r["recall_class"] == "I":
                    tot_al = int(mat.sum())
                    cost_rows.append({
                        "regime": regime,
                        "detector": det_name,
                        "total_alarms": tot_al,
                        "alarm_rate": tot_al / (n_codes * n_months),
                        "distinct_codes_flagged": int(mat.any(axis=1).sum()),
                        "class_I_hits_ge_6m": r["hits_ge_6m"],
                        "class_I_ge_6m_per_1000_alarms": (r["hits_ge_6m"] / tot_al * 1000.0) if tot_al else 0.0,
                    })

    # 4. Sensitivity: 24m lookback & run-start requirement
    log("Computing 24m and run-start sensitivity...")
    sens_rows = []
    for det_name in ["prr_alarm", "ror_alarm", "cusum_alarm", "ewma_alarm"]:
        for regime, mat in [
            ("unrestricted_24m", code_alarms[det_name]),
            ("equal_budget_24m", eq_alarms[det_name]),
            ("run_start_36m", run_start_mask(code_alarms[det_name])),
            ("run_start_24m", run_start_mask(code_alarms[det_name])),
        ]:
            lb = 24 if "24m" in regime else 36
            for r in eval_leadtime(rec_events, mat, lookback=lb, label=regime):
                r["detector"] = det_name
                sens_rows.append(r)

    lt_df = pd.DataFrame(lt_rows)
    cost_df = pd.DataFrame(cost_rows)
    sens_df = pd.DataFrame(sens_rows)

    lt_df.to_csv(os.path.join(args.out, "leadtime_36m.csv"), index=False)
    cost_df.to_csv(os.path.join(args.out, "cost_burden.csv"), index=False)
    sens_df.to_csv(os.path.join(args.out, "sensitivity.csv"), index=False)
    log("All lead-time tables saved.")

    print("\n=== 1 & 2. Detection & Lead Time (36m Lookback) ===")
    print(lt_df[["regime", "recall_class", "detector", "detection_rate", "lead_p25", "lead_median", "lead_p75", "share_ge_3m", "share_ge_6m", "share_ge_12m"]].to_string(index=False))
    print("\n=== 3. Cost Side & Class I >=6m Hits per 1,000 Alarms ===")
    print(cost_df.to_string(index=False))
    print("\n=== 4. Sensitivity (24m Lookback & Run-Start) - Class I ===")
    print(sens_df[sens_df["recall_class"] == "I"][["regime", "detector", "detection_rate", "lead_median", "share_ge_6m"]].to_string(index=False))


if __name__ == "__main__":
    main()
