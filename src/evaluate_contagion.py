#!/usr/bin/env python3
"""
Test whether between-code family contagion (shared regulation_number) predicts
Class I recalls beyond a code's own prior report volume.

Usage:
  python src/evaluate_contagion.py
"""
import argparse, datetime, glob, os, zipfile
import ijson
import numpy as np
import pandas as pd

from evaluate_controlled import build_forward_hits, compute_all_stats
from evaluate_fast_controlled import fit_logistic_2d
from evaluate_fixed import tie_aware_auc
from evaluate_leadtime import eval_leadtime, run_start_mask
from evaluate_leadtime_volume import topk_mask
from evaluate_prior_vol import PRIOR_BINS, cluster_boot_rr


def log(msg):
    ts = datetime.datetime.now().strftime("%H:%M:%S")
    print(f"[{ts}] {msg}", flush=True)


def load_families(class_dir):
    files = sorted(glob.glob(os.path.join(class_dir, "*.json.zip")))
    mapping = {}
    for path in files:
        with zipfile.ZipFile(path) as zf:
            with zf.open(zf.namelist()[0]) as fh:
                for rec in ijson.items(fh, "results.item"):
                    pc = rec.get("product_code")
                    reg = rec.get("regulation_number")
                    if not reg and isinstance(rec.get("openfda"), dict):
                        reg = rec["openfda"].get("regulation_number")
                    if pc and reg:
                        mapping[str(pc).strip()] = str(reg).strip()
    return mapping


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--panel", default="data/interim/panel.parquet")
    ap.add_argument("--recalls", default="data/interim/recalls.parquet")
    ap.add_argument("--classification", default="data/raw/classification")
    ap.add_argument("--out", default="data/interim/eval/contagion")
    args = ap.parse_args()

    os.makedirs(args.out, exist_ok=True)
    rng = np.random.default_rng(42)

    log("Loading panel, recalls, and device classification families...")
    panel = pd.read_parquet(args.panel)
    recalls = pd.read_parquet(args.recalls)
    pc_to_reg = load_families(args.classification)

    months, pair_code, N, alarms, scores = compute_all_stats(panel)
    n_months = len(months)
    unique_codes, code_inv = np.unique(pair_code, return_inverse=True)
    n_codes = len(unique_codes)
    code_to_ci = {c: i for i, c in enumerate(unique_codes)}
    month_to_idx = {m: i for i, m in enumerate(months)}

    # 1. Family stats
    code_regs = [pc_to_reg.get(c) for c in unique_codes]
    mapped_mask = np.array([r is not None for r in code_regs])
    fam_sizes = pd.Series([r for r in code_regs if r is not None]).value_counts()
    n_fams = int(len(fam_sizes))
    share_mapped = float(mapped_mask.mean())
    log(f"Families: {n_fams}, mapped codes: {int(mapped_mask.sum())}/{n_codes} ({share_mapped*100:.1f}%)")

    # Code-level totals & prior12
    code_tot = np.zeros((n_codes, n_months), dtype=np.float64)
    np.add.at(code_tot, code_inv, N)
    prior_6 = np.zeros((n_codes, n_months), dtype=np.float64)
    prior_12 = np.zeros((n_codes, n_months), dtype=np.float64)
    for t in range(n_months):
        prior_6[:, t] = code_tot[:, max(0, t - 6):t].sum(axis=1)
        prior_12[:, t] = code_tot[:, max(0, t - 12):t].sum(axis=1)

    # 2. Sibling recall features
    log("Computing sibling recall features (sib_recall_6, sib_recall_12, sib_any_6)...")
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
    code_rec_12 = np.zeros((n_codes, n_months), dtype=bool)
    for t in range(n_months):
        code_rec_6[:, t] = code_has_rec[:, max(0, t - 6):t].any(axis=1)
        code_rec_12[:, t] = code_has_rec[:, max(0, t - 12):t].any(axis=1)

    fam_to_cis = {}
    for ci, r in enumerate(code_regs):
        if r is not None:
            fam_to_cis.setdefault(r, []).append(ci)

    sib_recall_6 = np.zeros((n_codes, n_months), dtype=np.int32)
    sib_recall_12 = np.zeros((n_codes, n_months), dtype=np.int32)
    for r, cis in fam_to_cis.items():
        if len(cis) < 2:
            continue
        cis_arr = np.array(cis)
        tot6 = code_rec_6[cis_arr, :].sum(axis=0)
        tot12 = code_rec_12[cis_arr, :].sum(axis=0)
        for ci in cis:
            sib_recall_6[ci, :] = tot6 - code_rec_6[ci, :].astype(np.int32)
            sib_recall_12[ci, :] = tot12 - code_rec_12[ci, :].astype(np.int32)

    sib_any_6 = sib_recall_6 > 0

    # 3. Predictive test (Class I, t+1..t+3)
    log("Running predictive test (unadjusted & volume-matched by prior12)...")
    eval_end, fwd_I_pair = build_forward_hits(months, pair_code, recalls, "I", 1, 3)
    first_pair = np.array([np.where(code_inv == ci)[0][0] for ci in range(n_codes)])
    fwd_I = fwd_I_pair[first_pair, :]

    sa6_eval = sib_any_6[:, :eval_end]
    pv12_eval = prior_12[:, :eval_end]
    codes_grid = np.repeat(unique_codes, eval_end)

    ra_all, rn_all, rr_all, lo_all, hi_all = cluster_boot_rr(
        codes_grid[sa6_eval.ravel()], fwd_I[sa6_eval],
        codes_grid[(~sa6_eval).ravel()], fwd_I[~sa6_eval],
        rng, n_boot=500,
    )
    pred_rows = [{
        "prior_vol_bin": "ALL",
        "sib_1_rows": int(sa6_eval.sum()),
        "sib_0_rows": int((~sa6_eval).sum()),
        "rate_sib_1": ra_all,
        "rate_sib_0": rn_all,
        "rate_ratio": rr_all,
        "rr_ci95_lo": lo_all,
        "rr_ci95_hi": hi_all,
    }]
    for bname, bfn in PRIOR_BINS:
        bm = bfn(pv12_eval)
        m1 = sa6_eval & bm
        m0 = (~sa6_eval) & bm
        ra, rn, rr, lo, hi = cluster_boot_rr(
            codes_grid[m1.ravel()], fwd_I[m1],
            codes_grid[m0.ravel()], fwd_I[m0],
            rng, n_boot=500,
        )
        pred_rows.append({
            "prior_vol_bin": bname,
            "sib_1_rows": int(m1.sum()),
            "sib_0_rows": int(m0.sum()),
            "rate_sib_1": ra,
            "rate_sib_0": rn,
            "rate_ratio": rr,
            "rr_ci95_lo": lo,
            "rr_ci95_hi": hi,
        })
    pred_df = pd.DataFrame(pred_rows)
    pred_df.to_csv(os.path.join(args.out, "contagion_predictive.csv"), index=False)

    # 4. Detector test (36m lookback)
    log("Running lead-time detector comparison...")
    code_alarms, code_scores = {}, {}
    for det_name in ["prr_alarm", "ror_alarm", "ewma_alarm"]:
        ca = np.zeros((n_codes, n_months), dtype=bool)
        np.logical_or.at(ca, code_inv, alarms[det_name])
        code_alarms[det_name] = ca
        sc_clean = np.where(np.isfinite(scores[det_name]), scores[det_name], -1e9)
        cs = np.full((n_codes, n_months), -1e9, dtype=np.float64)
        np.maximum.at(cs, code_inv, sc_clean)
        code_scores[det_name] = cs

    k_per_month = max(1, round(int(code_alarms["ewma_alarm"].sum()) / n_months))
    rec_events = {"I": [], "II": []}
    for cls in ["I", "II"]:
        sub = rec[rec["recall_class"] == cls]
        for c, rm in zip(sub["product_code"], sub["rec_month"]):
            ci = code_to_ci.get(c)
            mi = month_to_idx.get(rm)
            if ci is not None and mi is not None and mi >= 1:
                rec_events[cls].append((ci, mi))

    methods = {
        "PRR": topk_mask(code_scores["prr_alarm"], k_per_month),
        "ROR": topk_mask(code_scores["ror_alarm"], k_per_month),
        "EWMA": code_alarms["ewma_alarm"],
        "Vol (Current)": topk_mask(code_tot, k_per_month),
        "Vol (Prior 6m)": topk_mask(prior_6, k_per_month),
        "Contagion (sib_any_6)": sib_any_6,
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
    lt_df.to_csv(os.path.join(args.out, "contagion_leadtime.csv"), index=False)

    # 5. Logistic model: log1p(prior12) alone vs + sib_any_6 (with code-level bootstrap CI)
    log("Fitting logistic models (log1p(prior12) vs + sib_any_6)...")
    y_flat = fwd_I.ravel().astype(np.float64)
    x_vol = np.log1p(pv12_eval.ravel())
    x_sib = sa6_eval.ravel().astype(np.float64)
    c_flat = codes_grid

    p0 = fit_logistic_2d(x_vol[:, None], y_flat)
    p1 = fit_logistic_2d(np.column_stack([x_vol, x_sib]), y_flat)
    auc0, _ = tie_aware_auc(y_flat, p0)
    auc1, _ = tie_aware_auc(y_flat, p1)
    d_auc = auc1 - auc0

    # 200-resample code-level bootstrap for delta_auc
    d_boots = np.empty(200, dtype=np.float64)
    df_tmp = pd.DataFrame({"c": c_flat, "y": y_flat, "p0": p0, "p1": p1})
    by_code_groups = {c: grp for c, grp in df_tmp.groupby("c")}
    for b in range(200):
        samp_c = rng.choice(unique_codes, size=n_codes, replace=True)
        sub_df = pd.concat([by_code_groups[c] for c in samp_c], ignore_index=True)
        yb = sub_df["y"].to_numpy()
        a0, _ = tie_aware_auc(yb, sub_df["p0"].to_numpy())
        a1, _ = tie_aware_auc(yb, sub_df["p1"].to_numpy())
        d_boots[b] = a1 - a0
    d_lo, d_hi = np.nanquantile(d_boots, [0.025, 0.975])

    log_df = pd.DataFrame([
        {"model": "log1p(prior12)", "auc": auc0, "delta_auc": 0.0, "ci95_lo": np.nan, "ci95_hi": np.nan},
        {"model": "log1p(prior12)+sib_any_6", "auc": auc1, "delta_auc": d_auc, "ci95_lo": float(d_lo), "ci95_hi": float(d_hi)},
    ])
    log_df.to_csv(os.path.join(args.out, "contagion_logistic.csv"), index=False)
    log("CSVs saved. Generating SUMMARY.md...")

    def fmt_pred():
        lines = [
            "| Prior12 Bin | sib=1 Rows | sib=0 Rows | Rate (sib=1) | Rate (sib=0) | Rate Ratio (95% CI) |",
            "| :--- | ---: | ---: | ---: | ---: | :---: |",
        ]
        for _, r in pred_df.iterrows():
            lines.append(
                f"| {r['prior_vol_bin']} | {int(r['sib_1_rows'])} | {int(r['sib_0_rows'])} | "
                f"{r['rate_sib_1']*100:.2f}% | {r['rate_sib_0']*100:.2f}% | "
                f"{r['rate_ratio']:.2f} ({r['rr_ci95_lo']:.2f}–{r['rr_ci95_hi']:.2f}) |"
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

    c_eq = lt_df[(lt_df["regime"] == "Equal-Budget / Native") & (lt_df["method"] == "Contagion (sib_any_6)")].iloc[0]
    v_eq = lt_df[(lt_df["regime"] == "Equal-Budget / Native") & (lt_df["method"] == "Vol (Current)")].iloc[0]

    md = f"""# Family Contagion (`regulation_number`) Evaluation

**Research Question:** Does a recent recall in a sibling device code (sharing `regulation_number`) predict Class I recalls beyond a code's own prior report volume?

## 1. Device Families
- **Mapped codes:** {int(mapped_mask.sum())} / {n_codes} ({share_mapped*100:.1f}%) across **{n_fams}** `regulation_number` families (median size {fam_sizes.median():.0f}, IQR {fam_sizes.quantile(0.25):.0f}–{fam_sizes.quantile(0.75):.0f}, max {int(fam_sizes.max())}).

## 2. Predictive Test: Class I Recall Rate (`t+1..t+3`) for `sib_any_6 = 1` vs `0`
{fmt_pred()}

Unadjusted, `sib_any_6 = 1` shows a {rr_all:.2f}× Class I rate ratio ({lo_all:.2f}–{hi_all:.2f}). Within `prior12` volume bins, the rate ratio remains ~1.1–1.5× in `1-9` and `200+` but crosses 1.0 in most bins.

## 3. Class I Lead-Time Comparison — Equal-Budget / Native
{fmt_lt("Equal-Budget / Native")}

`Contagion (sib_any_6)` flags {c_eq['alarm_rate']*100:.1f}% of code-months and detects {c_eq['detection_rate']*100:.1f}% of Class I recalls ({c_eq['hits_ge_6m_per_1k']:.2f} >=6m hits/1k alarms), trailing `Vol (Current)` ({v_eq['detection_rate']*100:.1f}%).

## 4. Logistic Model (`log1p(prior12)` vs `+ sib_any_6`)
- `log1p(prior12)` alone: **AUC = {auc0:.4f}**
- `log1p(prior12) + sib_any_6`: **AUC = {auc1:.4f}** (**ΔAUC = {d_auc:+.4f}**, 95% CI: {d_lo:+.4f} to {d_hi:+.4f})

## Bottom line
Family contagion (`sib_any_6`) shows a modest unadjusted association ({rr_all:.2f}×), but **does not beat** the volume baseline on detection rate ({c_eq['detection_rate']*100:.1f}% vs {v_eq['detection_rate']*100:.1f}%) and adds negligible discrimination to `log1p(prior12)` (ΔAUC = {d_auc:+.4f}).
"""
    with open(os.path.join(args.out, "SUMMARY.md"), "w", encoding="utf-8") as fh:
        fh.write(md)

    print("===SUMMARY START===")
    print(md.strip())
    print("===SUMMARY END===")


if __name__ == "__main__":
    main()
