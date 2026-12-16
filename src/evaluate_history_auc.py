#!/usr/bin/env python3
"""
Compare 4 walk-forward ROC-AUCs (train <= 2018-12, test >= 2019-01) for Class I recall (t+1..t+3):
1. prior-12m report volume only
2. prior-12m recall history only (via one DuckDB query over recalls.parquet)
3. prior-12m volume + prior-12m recall history
4. existing 39-feature model (from ceiling_models.csv)
"""
import os
import duckdb
import numpy as np
import pandas as pd

from evaluate_ceiling_test import fit_predict
from evaluate_controlled import build_forward_hits, compute_all_stats
from evaluate_fixed import tie_aware_auc


def main():
    panel = pd.read_parquet("data/interim/panel.parquet")
    recalls = pd.read_parquet("data/interim/recalls.parquet")
    months, pair_code, N, _, _ = compute_all_stats(panel)
    n_months = len(months)

    unique_codes, code_inv = np.unique(pair_code, return_inverse=True)
    n_codes = len(unique_codes)
    month_to_idx = {m: i for i, m in enumerate(months)}

    code_tot = np.zeros((n_codes, n_months), dtype=np.float64)
    np.add.at(code_tot, code_inv, N)
    prior12 = np.zeros((n_codes, n_months), dtype=np.float64)
    for t in range(n_months):
        prior12[:, t] = code_tot[:, max(0, t - 12):t].sum(axis=1)

    # Build prior-12m unique recall event count per (product_code, month) in one DuckDB query
    con = duckdb.connect()
    cm_df = pd.MultiIndex.from_product([unique_codes, months], names=["product_code", "month"]).to_frame(index=False)
    cm_df["m_dt"] = pd.to_datetime(cm_df["month"] + "-01")
    con.register("cm_grid", cm_df)
    hist_df = con.execute("""
        WITH rec_clean AS (
            SELECT DISTINCT
                product_code,
                COALESCE(res_event_number, product_res_number) AS rec_id,
                TRY_CAST(event_date_initiated AS DATE) AS rec_dt
            FROM read_parquet('data/interim/recalls.parquet')
            WHERE product_code IS NOT NULL AND event_date_initiated IS NOT NULL
        )
        SELECT
            g.product_code,
            g.month,
            COUNT(DISTINCT r.rec_id) AS prior_rec_12m
        FROM cm_grid g
        LEFT JOIN rec_clean r
            ON g.product_code = r.product_code
            AND r.rec_dt >= g.m_dt - INTERVAL 12 MONTH
            AND r.rec_dt < g.m_dt
        GROUP BY g.product_code, g.month
        ORDER BY g.product_code, g.month
    """).df()
    con.close()

    prior_rec_12m = hist_df["prior_rec_12m"].to_numpy(dtype=np.float64).reshape(n_codes, n_months)

    eval_end, fwd_I_pair = build_forward_hits(months, pair_code, recalls, "I", 1, 3)
    first_pair = np.array([np.where(code_inv == ci)[0][0] for ci in range(n_codes)])
    fwd_I = fwd_I_pair[first_pair, :]

    wf_start = month_to_idx["2019-01"]
    tr_sl = slice(0, wf_start)
    te_sl = slice(wf_start, eval_end)

    y_tr = fwd_I[:, tr_sl].ravel().astype(np.float64)
    y_te = fwd_I[:, te_sl].ravel().astype(np.float64)

    x_vol_tr = np.log1p(prior12[:, tr_sl].ravel())[:, None]
    x_vol_te = np.log1p(prior12[:, te_sl].ravel())[:, None]

    x_his_tr = np.log1p(prior_rec_12m[:, tr_sl].ravel())[:, None]
    x_his_te = np.log1p(prior_rec_12m[:, te_sl].ravel())[:, None]

    p1 = fit_predict(x_vol_tr, y_tr, x_vol_te)
    p2 = fit_predict(x_his_tr, y_tr, x_his_te)
    p3 = fit_predict(np.hstack([x_vol_tr, x_his_tr]), y_tr, np.hstack([x_vol_te, x_his_te]))

    auc1, _ = tie_aware_auc(y_te, p1)
    auc2, _ = tie_aware_auc(y_te, p2)
    auc3, _ = tie_aware_auc(y_te, p3)
    ceil_df = pd.read_csv("data/interim/eval/ceiling_test/ceiling_models.csv")
    auc4 = float(ceil_df.loc[ceil_df["model"] == "D_full", "auc"].iloc[0])

    out = pd.DataFrame([
        {"model": "1. prior-12m report volume only", "test_auc": auc1},
        {"model": "2. prior-12m recall history only", "test_auc": auc2},
        {"model": "3. prior-12m volume + prior-12m recall history", "test_auc": auc3},
        {"model": "4. existing 39-feature model", "test_auc": auc4},
    ])
    print(out.to_string(index=False))


if __name__ == "__main__":
    main()
