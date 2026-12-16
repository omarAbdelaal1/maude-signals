#!/usr/bin/env python3
"""
Test whether the n == 0 cessation signal reflects transient pauses or market withdrawals:
A. Resumption test (code reports again within 12 months) with code-level bootstrap 95% CI.
B. Lead time from silent-run start to recall (Class I vs Class II) & t+1..t+3 vs no-recall fractions.
C. Split alarmed n == 0 rows into resumed_12m vs never_resumed_12m and report Class I lift.

Usage:
  python src/evaluate_cessation_mechanisms.py
"""
import argparse, datetime, os
import numpy as np
import pandas as pd

from evaluate_controlled import build_forward_hits, compute_all_stats


def log(msg):
    ts = datetime.datetime.now().strftime("%H:%M:%S")
    print(f"[{ts}] {msg}", flush=True)


def code_cluster_boot_rate(codes, values, rng, n_boot=1000):
    df = pd.DataFrame({"code": codes, "val": values.astype(np.float64)})
    by_c = df.groupby("code")["val"].agg(["count", "sum"]).reset_index()
    cnt = by_c["count"].to_numpy(dtype=np.float64)
    sm = by_c["sum"].to_numpy(dtype=np.float64)
    n_c = len(by_c)
    if n_c == 0:
        return np.nan, np.nan, np.nan, 0
    pt = float(sm.sum() / cnt.sum())
    boots = np.empty(n_boot, dtype=np.float64)
    for b in range(n_boot):
        idx = rng.integers(0, n_c, size=n_c)
        boots[b] = sm[idx].sum() / cnt[idx].sum()
    lo, hi = np.quantile(boots, [0.025, 0.975])
    return pt, float(lo), float(hi), n_c


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--panel", default="data/interim/panel.parquet")
    ap.add_argument("--recalls", default="data/interim/recalls.parquet")
    ap.add_argument("--out", default="data/interim/eval/controlled")
    args = ap.parse_args()

    os.makedirs(args.out, exist_ok=True)
    rng = np.random.default_rng(42)

    log("Loading panel and computing monthly detector matrices...")
    panel = pd.read_parquet(args.panel)
    recalls = pd.read_parquet(args.recalls)
    months, pair_code, N, alarms, _ = compute_all_stats(panel)
    n_months = len(months)
    log("Matrices ready.")

    # Code-level monthly totals
    unique_codes, code_inv = np.unique(pair_code, return_inverse=True)
    code_tot = np.zeros((len(unique_codes), n_months), dtype=np.float64)
    np.add.at(code_tot, code_inv, N)

    # A. Resumption within 12 months (t+1..t+12), evaluable for t in 0..n_months-13
    log("Part A: Computing 12-month code resumption rates with code-level bootstrap...")
    eval_12 = n_months - 12
    resumed_code_12 = np.zeros((len(unique_codes), eval_12), dtype=bool)
    for off in range(1, 13):
        resumed_code_12 |= code_tot[:, off:eval_12 + off] > 0
    resumed_pair_12 = resumed_code_12[code_inv, :]
    n0_12 = N[:, :eval_12] == 0
    codes_grid_12 = np.repeat(pair_code, eval_12)

    res_rows = []
    for det_name in ["ewma_alarm", "cusum_alarm"]:
        al = alarms[det_name][:, :eval_12] & n0_12
        non = (~alarms[det_name][:, :eval_12]) & n0_12
        for grp, m in [("alarmed_n0", al), ("nonalarmed_n0", non)]:
            pt, lo, hi, nc = code_cluster_boot_rate(codes_grid_12[m.ravel()], resumed_pair_12[m], rng)
            res_rows.append({
                "detector": det_name,
                "group": grp,
                "rows": int(m.sum()),
                "unique_codes": nc,
                "resumption_rate_12m": pt,
                "ci95_lo": lo,
                "ci95_hi": hi,
            })
    res_df = pd.DataFrame(res_rows)
    res_df.to_csv(os.path.join(args.out, "cessation_resumption.csv"), index=False)
    log("Part A complete.")

    # B. Lead time from silent-run start to recall (Class I vs Class II) & t+1..t+3 vs no recall
    log("Part B: Computing lead time from silent-run start to recall...")
    month_to_idx = {m: i for i, m in enumerate(months)}
    rec = recalls.copy()
    rec["rec_month"] = pd.to_datetime(rec["event_date_initiated"], errors="coerce").dt.to_period("M").astype("string")
    rec = rec[rec["rec_month"].isin(month_to_idx) & rec["recall_class"].isin(["I", "II"])].copy()
    rec["m_idx"] = rec["rec_month"].map(month_to_idx)

    code_rec_months = {"I": {}, "II": {}}
    for cls in ["I", "II"]:
        sub = rec[rec["recall_class"] == cls]
        for c, mi in zip(sub["product_code"], sub["m_idx"]):
            code_rec_months[cls].setdefault(c, []).append(int(mi))
        for c in code_rec_months[cls]:
            code_rec_months[cls][c] = sorted(set(code_rec_months[cls][c]))

    # Identify silent runs on code_tot == 0 followed by a recall
    lead_rows = []
    for cls in ["I", "II"]:
        leads = []
        for ci, c in enumerate(unique_codes):
            rec_ms = code_rec_months[cls].get(c, [])
            if not rec_ms:
                continue
            in_run = False
            run_start = 0
            for t in range(n_months):
                if code_tot[ci, t] == 0:
                    if not in_run:
                        in_run = True
                        run_start = t
                else:
                    if in_run:
                        # check first recall >= run_start
                        for rm in rec_ms:
                            if rm >= run_start:
                                leads.append(rm - run_start)
                                break
                        in_run = False
            if in_run:
                for rm in rec_ms:
                    if rm >= run_start:
                        leads.append(rm - run_start)
                        break
        arr = np.array(leads, dtype=np.float64)
        lead_rows.append({
            "recall_class": cls,
            "silent_runs_with_recall": int(len(arr)),
            "lead_p25": float(np.percentile(arr, 25)) if len(arr) else np.nan,
            "lead_median": float(np.median(arr)) if len(arr) else np.nan,
            "lead_p75": float(np.percentile(arr, 75)) if len(arr) else np.nan,
            "share_ge_1m": float((arr >= 1).mean()) if len(arr) else np.nan,
            "share_ge_3m": float((arr >= 3).mean()) if len(arr) else np.nan,
            "share_ge_6m": float((arr >= 6).mean()) if len(arr) else np.nan,
            "share_ge_12m": float((arr >= 12).mean()) if len(arr) else np.nan,
        })

    # Fraction of alarmed n==0 rows with recall in t+1..t+3 vs no recall at all (t..end)
    eval_3, fwd_I_1_3 = build_forward_hits(months, pair_code, recalls, "I", 1, 3)
    _, fwd_I_any = build_forward_hits(months, pair_code, recalls, "I", 0, 3)
    # Any future recall in t..n_months-1
    code_any_future = np.zeros((len(unique_codes), eval_3), dtype=bool)
    for ci, c in enumerate(unique_codes):
        rec_ms = code_rec_months["I"].get(c, [])
        if rec_ms:
            max_rm = max(rec_ms)
            code_any_future[ci, :min(eval_3, max_rm + 1)] = True
    pair_any_future_I = code_any_future[code_inv, :]

    frac_rows = []
    for det_name in ["ewma_alarm", "cusum_alarm"]:
        m0 = alarms[det_name][:, :eval_3] & (N[:, :eval_3] == 0)
        n_al = int(m0.sum())
        frac_1_3 = float((m0 & fwd_I_1_3).sum() / n_al) if n_al else 0.0
        frac_no_rec = float((m0 & (~pair_any_future_I)).sum() / n_al) if n_al else 0.0
        frac_rows.append({
            "detector": det_name,
            "n0_alarms": n_al,
            "frac_recall_I_t1_t3": frac_1_3,
            "frac_no_recall_I_ever": frac_no_rec,
        })

    lead_df = pd.DataFrame(lead_rows)
    frac_df = pd.DataFrame(frac_rows)
    lead_df.to_csv(os.path.join(args.out, "cessation_lead_time.csv"), index=False)
    frac_df.to_csv(os.path.join(args.out, "cessation_recall_fractions.csv"), index=False)
    log("Part B complete.")

    # C. Separate mechanisms: resumed_12m vs never_resumed_12m
    log("Part C: Splitting alarmed n == 0 rows by 12m resumption and computing Class I lift...")
    _, fwd_I_0_3 = build_forward_hits(months, pair_code, recalls, "I", 0, 3)
    fwd_I_12 = fwd_I_0_3[:, :eval_12]
    base_I_n0 = float(fwd_I_12[n0_12].mean())

    mech_rows = []
    for det_name in ["ewma_alarm", "cusum_alarm"]:
        m0 = alarms[det_name][:, :eval_12] & n0_12
        for sub_name, smask in [("resumed_12m", m0 & resumed_pair_12), ("never_resumed_12m", m0 & (~resumed_pair_12))]:
            pt, lo, hi, nc = code_cluster_boot_rate(codes_grid_12[smask.ravel()], fwd_I_12[smask], rng)
            mech_rows.append({
                "detector": det_name,
                "subgroup": sub_name,
                "n0_alarms": int(smask.sum()),
                "unique_codes": nc,
                "prec_I": pt,
                "base_I_n0": base_I_n0,
                "lift_I": pt / base_I_n0 if base_I_n0 > 0 else np.nan,
                "lift_ci95_lo": lo / base_I_n0 if base_I_n0 > 0 else np.nan,
                "lift_ci95_hi": hi / base_I_n0 if base_I_n0 > 0 else np.nan,
            })
    mech_df = pd.DataFrame(mech_rows)
    mech_df.to_csv(os.path.join(args.out, "cessation_mechanisms.csv"), index=False)
    log("Part C complete.")

    print("\n=== A. 12-Month Resumption Rate (n == 0) ===")
    print(res_df.to_string(index=False))
    print("\n=== B1. Lead Time from Silent-Run Start to Recall ===")
    print(lead_df.to_string(index=False))
    print("\n=== B2. Alarmed n == 0 Recall Fractions (Class I) ===")
    print(frac_df.to_string(index=False))
    print("\n=== C. Mechanism Split: Resumed 12m vs Never Resumed 12m (Class I Lift) ===")
    print(mech_df.to_string(index=False))


if __name__ == "__main__":
    main()
