#!/usr/bin/env python3
"""
Robustness of the k=50 code-level gain (+3.71 events/cutoff) in the frozen harness:
1. Breakdown by recalling_firm (top 5 by gain and share of total gain).
2. Breakdown by code-volume decile (prior12 at cutoff).
3. Leave-one-manufacturer-out paired mean difference at k=50.
"""
import duckdb
import numpy as np
import pandas as pd

from evaluate_ceiling_test import fit_predict
from evaluate_contagion import load_families
from evaluate_controlled import build_forward_hits, compute_all_stats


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

    te_no_prior = prior_rec_12m[:, te_sl].ravel() == 0
    p_vol_s = fit_predict(stack(tr_sl, f_vol), y_tr, stack(te_sl, f_vol))[te_no_prior]
    p_pool_s = fit_predict(stack(tr_sl, f_39), y_tr, stack(te_sl, f_39))[te_no_prior]
    p12_s = prior12[:, te_sl].ravel()[te_no_prior]

    c_te = np.repeat(unique_codes, eval_end - wf_start)[te_no_prior]
    m_te = np.tile(np.arange(wf_start, eval_end), n_codes)[te_no_prior]
    df_s = pd.DataFrame({"code": c_te, "mi": m_te, "p_vol": p_vol_s, "p_pool": p_pool_s, "p12": p12_s})

    rec_I = rec[rec["recall_class"] == "I"].copy()
    rec_I["rec_id"] = rec_I["res_event_number"].fillna(rec_I["product_res_number"])

    max_mi = n_months - 13
    df_12 = df_s[df_s["mi"] <= max_mi].copy()
    cutoffs = sorted(df_12["mi"].unique())

    # Collect per-cutoff hits with manufacturer & volume decile
    ev_to_firm = rec_I.dropna(subset=["rec_id"]).drop_duplicates("rec_id").set_index("rec_id")["recalling_firm"].to_dict()

    firm_vol = {}
    firm_pool = {}
    dec_vol = np.zeros(10, dtype=np.float64)
    dec_pool = np.zeros(10, dtype=np.float64)
    cutoff_ev_sets = []  # (vol_evs, pool_evs)

    for mi in cutoffs:
        grp = df_12[df_12["mi"] == mi].copy()
        grp["dec"] = pd.qcut(grp["p12"].rank(method="first"), 10, labels=False)
        code_dec = grp.set_index("code")["dec"].to_dict()

        top_v = set(grp.nlargest(50, "p_vol")["code"])
        top_p = set(grp.nlargest(50, "p_pool")["code"])

        sub_v = rec_I[(rec_I["product_code"].isin(top_v)) & (rec_I["m_idx"] >= mi + 1) & (rec_I["m_idx"] <= mi + 12)]
        sub_p = rec_I[(rec_I["product_code"].isin(top_p)) & (rec_I["m_idx"] >= mi + 1) & (rec_I["m_idx"] <= mi + 12)]

        evs_v = set(sub_v["rec_id"].dropna())
        evs_p = set(sub_p["rec_id"].dropna())
        cutoff_ev_sets.append((evs_v, evs_p))

        for ev in evs_v:
            f = ev_to_firm.get(ev, "UNKNOWN")
            firm_vol[f] = firm_vol.get(f, 0) + 1
        for ev in evs_p:
            f = ev_to_firm.get(ev, "UNKNOWN")
            firm_pool[f] = firm_pool.get(f, 0) + 1

        for ev, pc in sub_v.dropna(subset=["rec_id"]).drop_duplicates("rec_id")[["rec_id", "product_code"]].itertuples(index=False):
            dec_vol[code_dec[pc]] += 1
        for ev, pc in sub_p.dropna(subset=["rec_id"]).drop_duplicates("rec_id")[["rec_id", "product_code"]].itertuples(index=False):
            dec_pool[code_dec[pc]] += 1

    # 1. Top 5 manufacturers by gain
    all_firms = sorted(set(firm_vol) | set(firm_pool))
    tot_gain = sum(firm_pool.values()) - sum(firm_vol.values())
    f_rows = []
    for f in all_firms:
        gv = firm_vol.get(f, 0)
        gp = firm_pool.get(f, 0)
        f_rows.append({
            "recalling_firm": f,
            "vol_hits": gv,
            "pool_hits": gp,
            "gain": gp - gv,
            "share_of_gain": (gp - gv) / tot_gain if tot_gain else 0.0,
        })
    f_df = pd.DataFrame(f_rows).sort_values("gain", ascending=False).head(5)
    print("=== 1. Top 5 Manufacturers by Gain (k=50, 66 cutoffs) ===")
    print(f_df.to_string(index=False))

    # 2. Volume decile breakdown
    dec_df = pd.DataFrame({
        "decile": np.arange(1, 11),
        "vol_hits": dec_vol.astype(int),
        "pool_hits": dec_pool.astype(int),
        "gain": (dec_pool - dec_vol).astype(int),
    })
    print("\n=== 2. Code-Volume Decile Breakdown (k=50, 66 cutoffs) ===")
    print(dec_df.to_string(index=False))

    # 3. Leave-one-manufacturer-out
    lomo_diffs = []
    for f in all_firms:
        diffs = []
        for ev_v, ev_p in cutoff_ev_sets:
            dv = sum(1 for ev in ev_v if ev_to_firm.get(ev, "UNKNOWN") != f)
            dp = sum(1 for ev in ev_p if ev_to_firm.get(ev, "UNKNOWN") != f)
            diffs.append(dp - dv)
        lomo_diffs.append((f, float(np.mean(diffs))))
    lomo_diffs.sort(key=lambda x: x[1])
    print("\n=== 3. Leave-One-Manufacturer-Out (k=50 mean diff) ===")
    print(pd.DataFrame([
        {"stat": "min", "manufacturer": lomo_diffs[0][0], "mean_diff": lomo_diffs[0][1]},
        {"stat": "max", "manufacturer": lomo_diffs[-1][0], "mean_diff": lomo_diffs[-1][1]},
    ]).to_string(index=False))


if __name__ == "__main__":
    main()
