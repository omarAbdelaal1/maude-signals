#!/usr/bin/env python3
"""
Evaluate detector alarm volume, persistence, overlap, and recall ground-truth
precision/lift on data/interim/panel.parquet and data/interim/recalls.parquet.

Usage:
  python src/evaluate.py --panel data/interim/panel.parquet --recalls data/interim/recalls.parquet --out data/interim/eval
"""
import argparse, os
import numpy as np
import pandas as pd

from detect_fast import cusum_vec, ewma_vec


def compute_monthly_alarms(panel):
    panel = panel.copy()
    panel["pair"] = panel["product_code"].astype(str) + "|" + panel["term"].astype(str)
    months = sorted(panel["month"].unique())
    wide = panel.pivot_table(index="pair", columns="month", values="n", aggfunc="sum")
    wide = wide.reindex(columns=months).fillna(0)
    pairs = wide.index.to_numpy()
    N = wide.to_numpy(dtype=np.float64)

    first = panel.drop_duplicates("pair").set_index("pair").loc[pairs]
    pair_code = first["product_code"].astype(str).to_numpy()
    pair_term = first["term"].astype(str).to_numpy()

    df = pd.DataFrame({
        "pair": panel["pair"],
        "code": panel["product_code"].astype(str),
        "term": panel["term"].astype(str),
        "month": panel["month"],
        "n": panel["n"],
    })
    code_tot = df.groupby(["month", "code"])["n"].sum().unstack(fill_value=0).reindex(index=months).fillna(0)
    term_tot = df.groupby(["month", "term"])["n"].sum().unstack(fill_value=0).reindex(index=months).fillna(0)
    all_tot = df.groupby("month")["n"].sum().reindex(months).fillna(0).to_numpy(dtype=float)

    C = code_tot.T.loc[pair_code].to_numpy(dtype=float)
    T = term_tot.T.loc[pair_term].to_numpy(dtype=float)
    E = C * T / np.maximum(all_tot, 1)
    Z = (N - E) / np.sqrt(np.maximum(E, 1))

    a = np.cumsum(N, axis=1)
    b = np.cumsum(C, axis=1) - a
    c = np.cumsum(T, axis=1) - a
    d = np.cumsum(all_tot)[None, :] - np.cumsum(C, axis=1) - np.cumsum(T, axis=1) + a
    with np.errstate(divide="ignore", invalid="ignore"):
        prr = (a / np.maximum(a + b, 1)) / (c / np.maximum(c + d, 1))
        chi2 = (a + b + c + d) * (a * d - b * c) ** 2 / np.maximum((a + b) * (c + d) * (a + c) * (b + d), 1)
        ror = (a * d) / np.maximum(b * c, 1e-9)
        se = np.sqrt(1 / np.maximum(a, 1) + 1 / np.maximum(b, 1) + 1 / np.maximum(c, 1) + 1 / np.maximum(d, 1))
    ror_lo = np.exp(np.log(np.maximum(ror, 1e-9)) - 1.96 * se)

    prr_alarm = (prr >= 2) & (chi2 >= 4) & (a >= 3)
    ror_alarm = ror_lo > 1

    S = cusum_vec(Z, 0.5)
    W = np.abs(ewma_vec(Z, 0.2))
    h_cusum = float(np.quantile(S.max(axis=1), 0.95))
    h_ewma = float(np.quantile(W.max(axis=1), 0.95))
    cusum_alarm = S >= h_cusum
    ewma_alarm = W >= h_ewma

    alarms = {
        "prr_alarm": prr_alarm,
        "ror_alarm": ror_alarm,
        "cusum_alarm": cusum_alarm,
        "ewma_alarm": ewma_alarm,
    }
    return months, pairs, pair_code, N, alarms


def eval_q1_volume(N, alarms):
    rows = []
    for name, mask in alarms.items():
        for group, m in [("alarmed", mask), ("non_alarmed", ~mask)]:
            vals = N[m]
            rows.append({
                "detector": name,
                "group": group,
                "count": int(vals.size),
                "median": float(np.median(vals)) if vals.size else np.nan,
                "p10": float(np.quantile(vals, 0.10)) if vals.size else np.nan,
                "p90": float(np.quantile(vals, 0.90)) if vals.size else np.nan,
                "share_n_lt_5": float((vals < 5).mean()) if vals.size else np.nan,
            })
    return pd.DataFrame(rows)


def eval_q2_persistence(alarms):
    rows = []
    for name, mask in alarms.items():
        counts = mask.sum(axis=1)
        rows.append({
            "detector": name,
            "1_month": int((counts == 1).sum()),
            "2_to_5": int(((counts >= 2) & (counts <= 5)).sum()),
            "6_to_24": int(((counts >= 6) & (counts <= 24)).sum()),
            "25_to_60": int(((counts >= 25) & (counts <= 60)).sum()),
            "60_plus": int((counts > 60).sum()),
            "flagged_latest_month": int(mask[:, -1].sum()),
        })
    return pd.DataFrame(rows)


def eval_q3_overlap(alarms):
    prr = alarms["prr_alarm"]
    ror = alarms["ror_alarm"]
    cus = alarms["cusum_alarm"]
    ewm = alarms["ewma_alarm"]

    combos = [
        ("PRR_and_CUSUM", prr & cus),
        ("PRR_and_EWMA", prr & ewm),
        ("all_four", prr & ror & cus & ewm),
    ]
    rows = []
    for label, m in combos:
        rows.append({
            "overlap": label,
            "pair_months": int(m.sum()),
            "unique_pairs": int(m.any(axis=1).sum()),
        })
    return pd.DataFrame(rows)


def eval_q4_ground_truth(months, pair_code, alarms, recalls):
    n_months = len(months)
    month_to_idx = {m: i for i, m in enumerate(months)}
    rec = recalls.copy()
    rec["rec_month"] = pd.to_datetime(rec["event_date_initiated"], errors="coerce").dt.to_period("M").astype("string")
    rec = rec[rec["rec_month"].isin(month_to_idx) & rec["recall_class"].isin(["I", "II"])].copy()
    rec["m_idx"] = rec["rec_month"].map(month_to_idx)

    unique_codes = np.unique(pair_code)
    code_to_row = {c: i for i, c in enumerate(unique_codes)}
    pair_to_code_row = np.array([code_to_row[c] for c in pair_code])

    # Evaluable window: t in 0 .. n_months - 4 so t..t+3 is fully observed
    eval_end = n_months - 3
    rows = []
    for cls in ["I", "II"]:
        sub = rec[rec["recall_class"] == cls]
        code_month_has_rec = np.zeros((len(unique_codes), n_months), dtype=bool)
        for c, mi in zip(sub["product_code"], sub["m_idx"]):
            if c in code_to_row:
                code_month_has_rec[code_to_row[c], mi] = True

        # For each code and month t, is there a recall in t..t+3?
        fwd_hit_code = np.zeros((len(unique_codes), eval_end), dtype=bool)
        for offset in range(4):
            fwd_hit_code |= code_month_has_rec[:, offset:eval_end + offset]

        base_rate = float(fwd_hit_code.mean())
        fwd_hit_pair = fwd_hit_code[pair_to_code_row, :]

        for name, mask in alarms.items():
            m_eval = mask[:, :eval_end]
            n_alarms = int(m_eval.sum())
            hits = int((m_eval & fwd_hit_pair).sum())
            prec = hits / n_alarms if n_alarms else 0.0
            lift = prec / base_rate if base_rate > 0 else np.nan
            rows.append({
                "recall_class": cls,
                "detector": name,
                "alarms_evaluated": n_alarms,
                "hits": hits,
                "precision": prec,
                "base_rate": base_rate,
                "lift": lift,
            })
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--panel", default="data/interim/panel.parquet")
    ap.add_argument("--recalls", default="data/interim/recalls.parquet")
    ap.add_argument("--out", default="data/interim/eval")
    args = ap.parse_args()

    panel = pd.read_parquet(args.panel)
    recalls = pd.read_parquet(args.recalls)

    months, pairs, pair_code, N, alarms = compute_monthly_alarms(panel)

    q1 = eval_q1_volume(N, alarms)
    q2 = eval_q2_persistence(alarms)
    q3 = eval_q3_overlap(alarms)
    q4 = eval_q4_ground_truth(months, pair_code, alarms, recalls)

    os.makedirs(args.out, exist_ok=True)
    q1.to_csv(os.path.join(args.out, "q1_volume.csv"), index=False)
    q2.to_csv(os.path.join(args.out, "q2_persistence.csv"), index=False)
    q3.to_csv(os.path.join(args.out, "q3_overlap.csv"), index=False)
    q4.to_csv(os.path.join(args.out, "q4_ground_truth.csv"), index=False)

    print("=== Q1: Alarm Quality by Volume ===")
    print(q1.to_string(index=False))
    print("\n=== Q2: Persistence ===")
    print(q2.to_string(index=False))
    print("\n=== Q3: Overlap ===")
    print(q3.to_string(index=False))
    print("\n=== Q4: Ground Truth (t..t+3 months) ===")
    print(q4.to_string(index=False))


if __name__ == "__main__":
    main()
