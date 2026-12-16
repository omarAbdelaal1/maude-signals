#!/usr/bin/env python3
"""
Canonical 10,000-resample (seed=42) paired bootstrap over the 66 cutoffs
for all manuscript comparisons, plus Table IV ablation intervals.
"""
import duckdb
import numpy as np
import pandas as pd

from evaluate_ceiling_test import fit_predict
from evaluate_contagion import load_families
from evaluate_controlled import build_forward_hits, compute_all_stats
from evaluate_fixed import tie_aware_auc


def boot_10k(d, seed=42, n_boot=10000):
    rng = np.random.default_rng(seed)
    n = len(d)
    boots = np.array([d[rng.integers(0, n, size=n)].mean() for _ in range(n_boot)])
    lo, hi = np.quantile(boots, [0.025, 0.975])
    return float(d.mean()), float(lo), float(hi)


def main():
    panel = pd.read_parquet("data/interim/panel.parquet")
    recalls = pd.read_parquet("data/interim/recalls.parquet")
    months, pair_code, N, alarms, scores = compute_all_stats(panel)
    n_months = len(months)

    unique_codes, code_inv = np.unique(pair_code, return_inverse=True)
    n_codes = len(unique_codes)
    code_to_ci = {c: i for i, c in enumerate(unique_codes)}
    month_to_idx = {m: i for i, m in enumerate(months)}

    code_tot = np.zeros((n_codes, n_months), dtype=np.float64)
    np.add.at(code_tot, code_inv, N)

    prior12 = np.zeros((n_codes, n_months), dtype=np.float64)
    prior6 = np.zeros((n_codes, n_months), dtype=np.float64)
    nz12 = np.zeros((n_codes, n_months), dtype=np.float64)
    max12 = np.zeros((n_codes, n_months), dtype=np.float64)
    months_since_first = np.zeros((n_codes, n_months), dtype=np.float64)

    first_nz = np.full(n_codes, n_months, dtype=int)
    for ci in range(n_codes):
        nz = np.where(code_tot[ci, :] > 0)[0]
        if len(nz):
            first_nz[ci] = int(nz[0])

    for t in range(n_months):
        w12 = code_tot[:, max(0, t - 12):t]
        w6 = code_tot[:, max(0, t - 6):t]
        prior12[:, t] = w12.sum(axis=1)
        prior6[:, t] = w6.sum(axis=1)
        nz12[:, t] = (w12 > 0).sum(axis=1)
        max12[:, t] = w12.max(axis=1) if w12.shape[1] > 0 else 0.0
        months_since_first[:, t] = np.maximum(0, t - first_nz)

    trend = prior6 / (prior12 + 1.0)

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
        SELECT g.product_code, g.month, COUNT(DISTINCT r.rec_id) AS prior_rec_12m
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

    det_feats = {}
    for det_name in ["prr_alarm", "ror_alarm", "cusum_alarm", "ewma_alarm"]:
        ca = np.zeros((n_codes, n_months), dtype=bool)
        np.logical_or.at(ca, code_inv, alarms[det_name])
        det_feats[f"{det_name}_flag"] = ca.astype(np.float64)
        sc_clean = np.where(np.isfinite(scores[det_name]), scores[det_name], 0.0)
        cs = np.zeros((n_codes, n_months), dtype=np.float64)
        np.maximum.at(cs, code_inv, sc_clean)
        det_feats[f"{det_name}_stat"] = np.log1p(np.maximum(cs, 0.0))

    top20 = sorted(panel.groupby("term")["n"].sum().nlargest(20).index)
    p_top = panel[panel["term"].isin(top20)].copy()
    p_top["ci"] = p_top["product_code"].map(code_to_ci)
    p_top["mi"] = p_top["month"].map(month_to_idx)
    t_idx = {t: i for i, t in enumerate(top20)}
    p_top["ti"] = p_top["term"].map(t_idx)
    mix_tensor = np.zeros((n_codes, n_months, 20), dtype=np.float64)
    np.add.at(mix_tensor, (p_top["ci"].to_numpy(), p_top["mi"].to_numpy(), p_top["ti"].to_numpy()), p_top["n"].to_numpy(dtype=np.float64))
    mix_shares = np.zeros((n_codes, n_months, 20), dtype=np.float64)
    for t in range(n_months):
        w6_m = mix_tensor[:, max(0, t - 6):t, :].sum(axis=1)
        mix_shares[:, t, :] = w6_m / np.maximum(prior6[:, t:t + 1], 1.0)

    pc_to_reg = load_families("data/raw/classification")
    code_regs = [pc_to_reg.get(c) for c in unique_codes]
    rec = recalls.copy()
    rec["rec_month"] = pd.to_datetime(rec["event_date_initiated"], errors="coerce").dt.to_period("M").astype("string")
    rec = rec[rec["rec_month"].isin(month_to_idx)].copy()
    rec["m_idx"] = rec["rec_month"].map(month_to_idx)
    code_has_rec = np.zeros((n_codes, n_months), dtype=bool)
    for c, mi in zip(rec["product_code"], rec["m_idx"]):
        ci = code_to_ci.get(c)
        if ci is not None:
            code_has_rec[ci, int(mi)] = True
    code_rec_6 = np.zeros((n_codes, n_months), dtype=bool)
    for t in range(n_months):
        code_rec_6[:, t] = code_has_rec[:, max(0, t - 6):t].any(axis=1)
    fam_to_cis = {}
    for ci, r in enumerate(code_regs):
        if r is not None:
            fam_to_cis.setdefault(r, []).append(ci)
    sib_any_6 = np.zeros((n_codes, n_months), dtype=np.float64)
    for r, cis in fam_to_cis.items():
        if len(cis) < 2:
            continue
        tot6 = code_rec_6[np.array(cis), :].sum(axis=0)
        for ci in cis:
            sib_any_6[ci, :] = ((tot6 - code_rec_6[ci, :].astype(np.int32)) > 0).astype(np.float64)

    dom_cls = panel.drop_duplicates("product_code").set_index("product_code")["dominant_recall_class"].reindex(unique_codes)
    cls_I = np.repeat((dom_cls == "I").to_numpy(dtype=np.float64)[:, None], n_months, axis=1)
    cls_II = np.repeat((dom_cls == "II").to_numpy(dtype=np.float64)[:, None], n_months, axis=1)

    eval_end, fwd_I_pair = build_forward_hits(months, pair_code, recalls, "I", 1, 3)
    first_pair = np.array([np.where(code_inv == ci)[0][0] for ci in range(n_codes)])
    fwd_I = fwd_I_pair[first_pair, :]

    wf_start = month_to_idx["2019-01"]
    tr_sl = slice(0, wf_start)
    te_sl = slice(wf_start, eval_end)
    y_tr = fwd_I[:, tr_sl].ravel().astype(np.float64)
    y_te = fwd_I[:, te_sl].ravel().astype(np.float64)

    def stack(sl, flist):
        return np.column_stack([f[:, sl].ravel() for f in flist])

    f_vol = [np.log1p(prior12)]
    f_vh = [np.log1p(prior12), np.log1p(prior_rec_12m)]
    f_38 = (
        f_vol
        + [np.log1p(prior6), np.log1p(code_tot), months_since_first, nz12, trend, np.log1p(max12)]
        + [det_feats[k] for k in sorted(det_feats)]
        + [mix_shares[:, :, i] for i in range(20)]
        + [sib_any_6, cls_I, cls_II]
    )
    f_38h = f_38 + [np.log1p(prior_rec_12m)]

    tr_no_prior = prior_rec_12m[:, tr_sl].ravel() == 0
    te_no_prior = prior_rec_12m[:, te_sl].ravel() == 0

    X_tr_38 = stack(tr_sl, f_38)
    X_te_38 = stack(te_sl, f_38)

    p_vol = fit_predict(stack(tr_sl, f_vol), y_tr, stack(te_sl, f_vol))
    p_vh = fit_predict(stack(tr_sl, f_vh), y_tr, stack(te_sl, f_vh))
    p_38 = fit_predict(X_tr_38, y_tr, X_te_38)
    p_38h = fit_predict(stack(tr_sl, f_38h), y_tr, stack(te_sl, f_38h))
    p_strat_s = fit_predict(X_tr_38[tr_no_prior], y_tr[tr_no_prior], X_te_38[te_no_prior])

    c_te = np.repeat(unique_codes, eval_end - wf_start)[te_no_prior]
    m_te = np.tile(np.arange(wf_start, eval_end), n_codes)[te_no_prior]

    df_s = pd.DataFrame({
        "code": c_te,
        "mi": m_te,
        "vol": p_vol[te_no_prior],
        "prr": det_feats["prr_alarm_stat"][:, te_sl].ravel()[te_no_prior],
        "ror": det_feats["ror_alarm_stat"][:, te_sl].ravel()[te_no_prior],
        "cusum": det_feats["cusum_alarm_stat"][:, te_sl].ravel()[te_no_prior],
        "ewma": det_feats["ewma_alarm_stat"][:, te_sl].ravel()[te_no_prior],
        "feat38": p_38[te_no_prior],
        "strat": p_strat_s,
    })

    rec_I = rec[rec["recall_class"] == "I"].copy()
    rec_I["rec_id"] = rec_I["res_event_number"].fillna(rec_I["product_res_number"])

    max_mi = n_months - 13
    df_12 = df_s[df_s["mi"] <= max_mi]
    cutoffs = sorted(df_12["mi"].unique())

    def eval_ranker(col, k):
        hits = np.empty(len(cutoffs), dtype=np.float64)
        for idx_c, mi in enumerate(cutoffs):
            grp = df_12[df_12["mi"] == mi]
            top_c = set(grp.nlargest(k, col)["code"])
            sub = rec_I[(rec_I["product_code"].isin(top_c)) & (rec_I["m_idx"] >= mi + 1) & (rec_I["m_idx"] <= mi + 12)]
            hits[idx_c] = sub["rec_id"].dropna().nunique()
        return hits

    rows = []
    for k in [50, 100]:
        v_arr = eval_ranker("vol", k)
        for col, name in [("prr", "PRR"), ("ror", "ROR"), ("cusum", "CUSUM"), ("ewma", "EWMA"), ("feat38", "38-feature"), ("strat", "Stratum-trained")]:
            if k == 100 and col == "strat":
                continue
            d = eval_ranker(col, k) - v_arr
            obs, lo, hi = boot_10k(d)
            rows.append({"comparison": f"k={k}: {name} vs Volume", "obs_diff": f"{obs:+.2f}", "p2_5": f"{lo:+.2f}", "p97_5": f"{hi:+.2f}"})

    for k in [10, 25, 150, 200]:
        d = eval_ranker("feat38", k) - eval_ranker("vol", k)
        obs, lo, hi = boot_10k(d)
        rows.append({"comparison": f"k={k}: 38-feature vs Volume", "obs_diff": f"{obs:+.2f}", "p2_5": f"{lo:+.2f}", "p97_5": f"{hi:+.2f}"})

    # Table IV AUC ablations (1000 resamples, seed=42)
    rng = np.random.default_rng(42)
    n_te = len(y_te)
    d_vh_v, d_38h_vh, d_38h_38 = np.empty(1000), np.empty(1000), np.empty(1000)
    for b in range(1000):
        idx = rng.integers(0, n_te, size=n_te)
        yb = y_te[idx]
        av, _ = tie_aware_auc(yb, p_vol[idx])
        avh, _ = tie_aware_auc(yb, p_vh[idx])
        a38, _ = tie_aware_auc(yb, p_38[idx])
        a38h, _ = tie_aware_auc(yb, p_38h[idx])
        d_vh_v[b] = avh - av
        d_38h_vh[b] = a38h - avh
        d_38h_38[b] = a38h - a38

    for name, arr in [
        ("AUC: Vol+Hist vs Vol", d_vh_v),
        ("AUC: 38-feat+Hist vs Vol+Hist (0.8279 vs 0.8199)", d_38h_vh),
        ("AUC: 38-feat+Hist vs 38-feat (0.8279 vs 0.8003)", d_38h_38),
    ]:
        lo, hi = np.quantile(arr, [0.025, 0.975])
        rows.append({"comparison": name, "obs_diff": f"{arr.mean():+.4f}", "p2_5": f"{lo:+.4f}", "p97_5": f"{hi:+.4f}"})

    print(pd.DataFrame(rows).to_string(index=False))


if __name__ == "__main__":
    main()
