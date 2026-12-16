#!/usr/bin/env python3
"""
Code-level evaluation across all test cutoffs + 94-code bootstrap at k=100.
"""
import duckdb
import numpy as np
import pandas as pd

from evaluate_ceiling_test import fit_predict
from evaluate_contagion import load_families
from evaluate_controlled import build_forward_hits, compute_all_stats


def main():
    rng = np.random.default_rng(42)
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
    f_39 = (
        f_vol
        + [np.log1p(prior6), np.log1p(code_tot), months_since_first, nz12, trend, np.log1p(max12)]
        + [det_feats[k] for k in sorted(det_feats)]
        + [mix_shares[:, :, i] for i in range(20)]
        + [sib_any_6, cls_I, cls_II]
    )

    tr_no_prior = prior_rec_12m[:, tr_sl].ravel() == 0
    te_no_prior = prior_rec_12m[:, te_sl].ravel() == 0

    X_tr_39 = stack(tr_sl, f_39)
    X_te_39 = stack(te_sl, f_39)

    p_vol_s = fit_predict(stack(tr_sl, f_vol), y_tr, stack(te_sl, f_vol))[te_no_prior]
    p_pool_s = fit_predict(X_tr_39, y_tr, X_te_39)[te_no_prior]
    p_strat_s = fit_predict(X_tr_39[tr_no_prior], y_tr[tr_no_prior], X_te_39[te_no_prior])

    y_s = y_te[te_no_prior]
    c_te = np.repeat(unique_codes, eval_end - wf_start)[te_no_prior]
    m_te = np.tile(np.arange(wf_start, eval_end), n_codes)[te_no_prior]

    rec_I = rec[rec["recall_class"] == "I"].copy()
    rec_I["rec_id"] = rec_I["res_event_number"].fillna(rec_I["product_res_number"])

    df_s = pd.DataFrame({
        "code": c_te,
        "mi": m_te,
        "y": y_s,
        "p_vol": p_vol_s,
        "p_pool": p_pool_s,
        "p_strat": p_strat_s,
    })

    # Map (code, mi) -> events in mi+1..mi+3
    cm_events = {}
    code_events = {}
    for c, mi in zip(c_te[y_s == 1], m_te[y_s == 1]):
        sub = rec_I[(rec_I["product_code"] == c) & (rec_I["m_idx"] >= mi + 1) & (rec_I["m_idx"] <= mi + 3)]
        evs = set(sub["rec_id"].dropna().tolist())
        cm_events[(c, int(mi))] = evs
        code_events.setdefault(c, set()).update(evs)

    # 1. Range across all cutoffs in test period
    cutoffs = sorted(df_s["mi"].unique())
    print(f"Distinct test cutoffs: {len(cutoffs)}")
    cut_rows = []
    for k in [50, 100]:
        for mcol, mname in [("p_vol", "volume only"), ("p_pool", "pooled 39-feature"), ("p_strat", "stratum-trained")]:
            hits = []
            for mi, grp in df_s.groupby("mi"):
                top_c = grp.nlargest(k, mcol)["code"]
                evs = set().union(*(cm_events.get((c, int(mi)), set()) for c in top_c))
                hits.append(len(evs))
            arr = np.array(hits)
            cut_rows.append({
                "k": k,
                "model": mname,
                "min": int(arr.min()),
                "median": float(np.median(arr)),
                "max": int(arr.max()),
            })
    print(pd.DataFrame(cut_rows).to_string(index=False))

    # 2, 3, 4. Bootstrap resampling the 94 recall codes at k=100 (latest eligible month)
    latest = df_s.sort_values("mi").groupby("code", as_index=False).last()
    top_v = set(latest.nlargest(100, "p_vol")["code"])
    top_p = set(latest.nlargest(100, "p_pool")["code"])
    top_s = set(latest.nlargest(100, "p_strat")["code"])

    rec_codes_94 = sorted(code_events.keys())
    n_94 = len(rec_codes_94)

    # Disagreements among the 94 recall codes
    v_only_p = len((top_v & set(rec_codes_94)) - top_p)
    p_only_v = len((top_p & set(rec_codes_94)) - top_v)
    v_only_s = len((top_v & set(rec_codes_94)) - top_s)
    s_only_v = len((top_s & set(rec_codes_94)) - top_v)
    print(f"k=100 recall-code overlaps: vol_not_pooled={v_only_p}, pooled_not_vol={p_only_v}; vol_not_strat={v_only_s}, strat_not_vol={s_only_v}")

    d_pv = np.empty(1000, dtype=np.float64)
    d_sv = np.empty(1000, dtype=np.float64)
    for b in range(1000):
        samp = rng.choice(rec_codes_94, size=n_94, replace=True)
        ev_v = sum(len(code_events[c]) for c in samp if c in top_v)
        ev_p = sum(len(code_events[c]) for c in samp if c in top_p)
        ev_s = sum(len(code_events[c]) for c in samp if c in top_s)
        d_pv[b] = ev_p - ev_v
        d_sv[b] = ev_s - ev_v

    ci_pv = np.quantile(d_pv, [0.025, 0.975])
    ci_sv = np.quantile(d_sv, [0.025, 0.975])
    print(f"94-code bootstrap k=100 delta events (pooled vs vol): {np.mean(d_pv):+.1f} (95% CI: {ci_pv[0]:+.1f} to {ci_pv[1]:+.1f})")
    print(f"94-code bootstrap k=100 delta events (stratum vs vol): {np.mean(d_sv):+.1f} (95% CI: {ci_sv[0]:+.1f} to {ci_sv[1]:+.1f})")


if __name__ == "__main__":
    main()
