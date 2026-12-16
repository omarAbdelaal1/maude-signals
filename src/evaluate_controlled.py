#!/usr/bin/env python3
"""
Controlled evaluation removing volume confounding and same-month co-occurrence:
1. Volume-matched baseline by n-bin (0, 1-4, 5-19, 20-99, 100-499, 500+).
2. Strict temporal order (t+1..t+3) side-by-side with (t..t+3).
3. Volume-matched head-to-head at K = 159,451 top alarms per detector.
4. Repeated for Class I and Class II recalls.

Usage:
  python src/evaluate_controlled.py --panel data/interim/panel.parquet --recalls data/interim/recalls.parquet --out data/interim/eval/controlled
"""
import argparse, os
import numpy as np
import pandas as pd

from detect_fast import cusum_vec, ewma_vec

BINS = [
    ("0", lambda x: x == 0),
    ("1-4", lambda x: (x >= 1) & (x <= 4)),
    ("5-19", lambda x: (x >= 5) & (x <= 19)),
    ("20-99", lambda x: (x >= 20) & (x <= 99)),
    ("100-499", lambda x: (x >= 100) & (x <= 499)),
    ("500+", lambda x: x >= 500),
]


def compute_all_stats(panel):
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
    scores = {
        "prr_alarm": np.where(prr_alarm, prr, -np.inf),
        "ror_alarm": np.where(ror_alarm, ror_lo, -np.inf),
        "cusum_alarm": S,
        "ewma_alarm": W,
    }
    return months, pair_code, N, alarms, scores


def build_forward_hits(months, pair_code, recalls, cls, start_offset, end_offset):
    n_months = len(months)
    eval_end = n_months - end_offset
    month_to_idx = {m: i for i, m in enumerate(months)}

    rec = recalls.copy()
    rec["rec_month"] = pd.to_datetime(rec["event_date_initiated"], errors="coerce").dt.to_period("M").astype("string")
    rec = rec[rec["rec_month"].isin(month_to_idx) & (rec["recall_class"] == cls)].copy()
    rec["m_idx"] = rec["rec_month"].map(month_to_idx)

    unique_codes = np.unique(pair_code)
    code_to_row = {c: i for i, c in enumerate(unique_codes)}
    pair_to_code_row = np.array([code_to_row[c] for c in pair_code])

    code_month_has_rec = np.zeros((len(unique_codes), n_months), dtype=bool)
    for c, mi in zip(rec["product_code"], rec["m_idx"]):
        if c in code_to_row:
            code_month_has_rec[code_to_row[c], mi] = True

    fwd_hit_code = np.zeros((len(unique_codes), eval_end), dtype=bool)
    for offset in range(start_offset, end_offset + 1):
        fwd_hit_code |= code_month_has_rec[:, offset:eval_end + offset]

    return eval_end, fwd_hit_code[pair_to_code_row, :]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--panel", default="data/interim/panel.parquet")
    ap.add_argument("--recalls", default="data/interim/recalls.parquet")
    ap.add_argument("--out", default="data/interim/eval/controlled")
    ap.add_argument("--top-k", type=int, default=159451)
    args = ap.parse_args()

    panel = pd.read_parquet(args.panel)
    recalls = pd.read_parquet(args.recalls)
    months, pair_code, N, alarms, scores = compute_all_stats(panel)

    os.makedirs(args.out, exist_ok=True)

    vol_rows = []
    temp_rows = []
    topk_rows = []

    for cls in ["I", "II"]:
        eval_end, fwd_0_3 = build_forward_hits(months, pair_code, recalls, cls, 0, 3)
        _, fwd_1_3 = build_forward_hits(months, pair_code, recalls, cls, 1, 3)
        N_eval = N[:, :eval_end]

        # 1. Volume-matched baseline by n-bin (using t..t+3)
        for bin_name, bin_fn in BINS:
            bmask = bin_fn(N_eval)
            bin_base = float(fwd_0_3[bmask].mean()) if bmask.any() else np.nan
            for det_name, amask in alarms.items():
                m = amask[:, :eval_end] & bmask
                n_al = int(m.sum())
                hits = int((m & fwd_0_3).sum())
                prec = hits / n_al if n_al else np.nan
                adj_lift = (prec / bin_base) if (n_al and bin_base > 0) else np.nan
                vol_rows.append({
                    "recall_class": cls,
                    "n_bin": bin_name,
                    "detector": det_name,
                    "alarms": n_al,
                    "hits": hits,
                    "precision": prec,
                    "bin_base_rate": bin_base,
                    "adjusted_lift": adj_lift,
                })

        # 2. Strict temporal order (t..t+3 vs t+1..t+3)
        base_0_3 = float(fwd_0_3.mean())
        base_1_3 = float(fwd_1_3.mean())
        for det_name, amask in alarms.items():
            m = amask[:, :eval_end]
            n_al = int(m.sum())
            h_0_3 = int((m & fwd_0_3).sum())
            h_1_3 = int((m & fwd_1_3).sum())
            p_0_3 = h_0_3 / n_al if n_al else 0.0
            p_1_3 = h_1_3 / n_al if n_al else 0.0
            temp_rows.append({
                "recall_class": cls,
                "detector": det_name,
                "alarms": n_al,
                "prec_t0_t3": p_0_3,
                "lift_t0_t3": p_0_3 / base_0_3 if base_0_3 > 0 else np.nan,
                "prec_t1_t3": p_1_3,
                "lift_t1_t3": p_1_3 / base_1_3 if base_1_3 > 0 else np.nan,
                "base_t0_t3": base_0_3,
                "base_t1_t3": base_1_3,
            })

        # 3. Head-to-head top K = 159,451
        for det_name, sc in scores.items():
            flat_sc = sc[:, :eval_end].ravel()
            flat_hit0 = fwd_0_3.ravel()
            flat_hit1 = fwd_1_3.ravel()
            k = min(args.top_k, flat_sc.size)
            top_idx = np.argpartition(flat_sc, -k)[-k:]
            p0 = float(flat_hit0[top_idx].mean())
            p1 = float(flat_hit1[top_idx].mean())
            topk_rows.append({
                "recall_class": cls,
                "detector": det_name,
                "top_k": k,
                "prec_t0_t3": p0,
                "lift_t0_t3": p0 / base_0_3 if base_0_3 > 0 else np.nan,
                "prec_t1_t3": p1,
                "lift_t1_t3": p1 / base_1_3 if base_1_3 > 0 else np.nan,
            })

    vol_df = pd.DataFrame(vol_rows)
    temp_df = pd.DataFrame(temp_rows)
    topk_df = pd.DataFrame(topk_rows)

    vol_df.to_csv(os.path.join(args.out, "volume_matched_bins.csv"), index=False)
    temp_df.to_csv(os.path.join(args.out, "temporal_order.csv"), index=False)
    topk_df.to_csv(os.path.join(args.out, "head_to_head_topk.csv"), index=False)

    print("=== 1. Volume-Matched Baseline (by n-bin, t..t+3) ===")
    print(vol_df.to_string(index=False))
    print("\n=== 2. Strict Temporal Order (t..t+3 vs t+1..t+3) ===")
    print(temp_df.to_string(index=False))
    print(f"\n=== 3. Head-to-Head Top K={args.top_k} ===")
    print(topk_df.to_string(index=False))


if __name__ == "__main__":
    main()
