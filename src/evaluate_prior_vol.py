#!/usr/bin/env python3
"""
Decisive prior-volume exposure test for n == 0 cessation signal:
1. Bin n == 0 rows by prior_vol (12m) and compute Class I (t+1..t+3) rate ratio
   with code-level cluster bootstrap 95% CI.
2. 5-NN matching on log1p(prior_vol) among non-alarmed n == 0 rows.
3. Proper lead time: silent run immediately preceding each recall.

Usage:
  python src/evaluate_prior_vol.py
"""
import argparse, datetime, os
import numpy as np
import pandas as pd

from evaluate_controlled import build_forward_hits, compute_all_stats

PRIOR_BINS = [
    ("0", lambda x: x == 0),
    ("1-9", lambda x: (x >= 1) & (x <= 9)),
    ("10-49", lambda x: (x >= 10) & (x <= 49)),
    ("50-199", lambda x: (x >= 50) & (x <= 199)),
    ("200+", lambda x: x >= 200),
]


def log(msg):
    ts = datetime.datetime.now().strftime("%H:%M:%S")
    print(f"[{ts}] {msg}", flush=True)


def cluster_boot_rr(codes_al, y_al, codes_non, y_non, rng, n_boot=1000):
    df_a = pd.DataFrame({"c": codes_al, "y": y_al.astype(np.float64)}).groupby("c")["y"].agg(["count", "sum"])
    df_n = pd.DataFrame({"c": codes_non, "y": y_non.astype(np.float64)}).groupby("c")["y"].agg(["count", "sum"])
    if len(df_a) == 0 or len(df_n) == 0:
        return np.nan, np.nan, np.nan, np.nan, np.nan
    ca, ha = df_a["count"].to_numpy(), df_a["sum"].to_numpy()
    cn, hn = df_n["count"].to_numpy(), df_n["sum"].to_numpy()
    ra = float(ha.sum() / ca.sum())
    rn = float(hn.sum() / cn.sum())
    rr = ra / rn if rn > 0 else np.nan
    boots = np.empty(n_boot, dtype=np.float64)
    na, nn = len(ca), len(cn)
    for b in range(n_boot):
        ia = rng.integers(0, na, size=na)
        in_ = rng.integers(0, nn, size=nn)
        r_a = ha[ia].sum() / ca[ia].sum()
        r_n = hn[in_].sum() / cn[in_].sum()
        boots[b] = r_a / r_n if r_n > 0 else np.nan
    lo, hi = np.nanquantile(boots, [0.025, 0.975])
    return ra, rn, rr, float(lo), float(hi)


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
    eval_end, fwd_I_1_3 = build_forward_hits(months, pair_code, recalls, "I", 1, 3)
    log("Matrices ready.")

    # Code-level monthly totals and prior_vol (12m) / prior_vol_6 (6m)
    unique_codes, code_inv = np.unique(pair_code, return_inverse=True)
    code_tot = np.zeros((len(unique_codes), n_months), dtype=np.float64)
    np.add.at(code_tot, code_inv, N)

    prior_12_code = np.zeros((len(unique_codes), eval_end), dtype=np.float64)
    prior_6_code = np.zeros((len(unique_codes), eval_end), dtype=np.float64)
    for t in range(eval_end):
        prior_12_code[:, t] = code_tot[:, max(0, t - 12):t].sum(axis=1)
        prior_6_code[:, t] = code_tot[:, max(0, t - 6):t].sum(axis=1)

    pv12_pair = prior_12_code[code_inv, :]
    n0_mask = N[:, :eval_end] == 0
    codes_grid = np.repeat(pair_code, eval_end)

    # 1. Prior-volume binned rate ratios
    log("Step 1: Computing prior_vol binned Class I (t+1..t+3) rate ratios...")
    bin_rows = []
    for det_name in ["ewma_alarm", "cusum_alarm"]:
        al_all = alarms[det_name][:, :eval_end] & n0_mask
        non_all = (~alarms[det_name][:, :eval_end]) & n0_mask
        for bname, bfn in PRIOR_BINS:
            bm = bfn(pv12_pair)
            ma = al_all & bm
            mn = non_all & bm
            ra, rn, rr, lo, hi = cluster_boot_rr(
                codes_grid[ma.ravel()], fwd_I_1_3[ma],
                codes_grid[mn.ravel()], fwd_I_1_3[mn],
                rng,
            )
            bin_rows.append({
                "detector": det_name,
                "prior_vol_bin": bname,
                "alarmed_n0": int(ma.sum()),
                "nonalarmed_n0": int(mn.sum()),
                "rate_alarmed": ra,
                "rate_nonalarmed": rn,
                "rate_ratio": rr,
                "rr_ci95_lo": lo,
                "rr_ci95_hi": hi,
            })
    bin_df = pd.DataFrame(bin_rows)
    bin_df.to_csv(os.path.join(args.out, "prior_vol_bins.csv"), index=False)
    log("Step 1 complete.")

    # 2. 5-NN matching on log1p(prior_vol)
    log("Step 2: Running 5-NN matching on log1p(prior_vol)...")
    nn_rows = []
    log_pv = np.log1p(pv12_pair)
    for det_name in ["ewma_alarm", "cusum_alarm"]:
        ma = alarms[det_name][:, :eval_end] & n0_mask
        mn = (~alarms[det_name][:, :eval_end]) & n0_mask
        x_al = log_pv[ma]
        y_al = fwd_I_1_3[ma].astype(np.float64)

        x_non = log_pv[mn]
        y_non = fwd_I_1_3[mn].astype(np.float64)
        order = np.argsort(x_non)
        x_non_s = x_non[order]
        y_non_s = y_non[order]

        pos = np.searchsorted(x_non_s, x_al)
        n_n = len(x_non_s)
        matched_y = np.empty(len(x_al), dtype=np.float64)
        for idx_i, p in enumerate(pos):
            lo = max(0, p - 2)
            hi = min(n_n, lo + 5)
            lo = max(0, hi - 5)
            matched_y[idx_i] = y_non_s[lo:hi].mean()

        ra = float(y_al.mean())
        rm = float(matched_y.mean())
        nn_rows.append({
            "detector": det_name,
            "alarmed_n0": int(len(y_al)),
            "rate_alarmed": ra,
            "rate_matched_5nn": rm,
            "matched_rate_ratio": ra / rm if rm > 0 else np.nan,
        })
    nn_df = pd.DataFrame(nn_rows)
    nn_df.to_csv(os.path.join(args.out, "prior_vol_nn5.csv"), index=False)
    log("Step 2 complete.")

    # 3. Proper lead time: silent run immediately preceding each recall
    log("Step 3: Computing silent run immediately preceding each recall...")
    month_to_idx = {m: i for i, m in enumerate(months)}
    code_to_ci = {c: i for i, c in enumerate(unique_codes)}
    rec = recalls.copy()
    rec["rec_month"] = pd.to_datetime(rec["event_date_initiated"], errors="coerce").dt.to_period("M").astype("string")
    rec = rec[rec["rec_month"].isin(month_to_idx) & rec["recall_class"].isin(["I", "II"])].copy()
    rec["m_idx"] = rec["rec_month"].map(month_to_idx)

    lt_rows = []
    for cls in ["I", "II"]:
        sub = rec[rec["recall_class"] == cls]
        silent_len = []
        months_to_nz = []
        for c, rm in zip(sub["product_code"], sub["m_idx"]):
            ci = code_to_ci.get(c)
            if ci is None:
                continue
            rm = int(rm)
            # Count consecutive zero months immediately before rm
            sl = 0
            t = rm - 1
            while t >= 0 and code_tot[ci, t] == 0:
                sl += 1
                t -= 1
            silent_len.append(sl)
            months_to_nz.append(rm - t if t >= 0 else np.nan)

        sl_arr = np.array(silent_len, dtype=np.float64)
        nz_arr = np.array(months_to_nz, dtype=np.float64)
        lt_rows.append({
            "recall_class": cls,
            "recalls": int(len(sl_arr)),
            "silent_run_p25": float(np.percentile(sl_arr, 25)),
            "silent_run_med": float(np.median(sl_arr)),
            "silent_run_p75": float(np.percentile(sl_arr, 75)),
            "share_silent_0m": float((sl_arr == 0).mean()),
            "share_silent_ge_1m": float((sl_arr >= 1).mean()),
            "share_silent_ge_3m": float((sl_arr >= 3).mean()),
            "months_to_last_nz_med": float(np.nanmedian(nz_arr)),
            "months_to_last_nz_p75": float(np.nanpercentile(nz_arr, 75)),
        })
    lt_df = pd.DataFrame(lt_rows)
    lt_df.to_csv(os.path.join(args.out, "recall_preceding_silence.csv"), index=False)
    log("Step 3 complete.")

    print("\n=== 1. Prior-Volume Binned Class I (t+1..t+3) Rate Ratios (n == 0) ===")
    print(bin_df.to_string(index=False))
    print("\n=== 2. 5-NN Matched on log1p(prior_vol) (Class I, t+1..t+3) ===")
    print(nn_df.to_string(index=False))
    print("\n=== 3. Silent Run Immediately Preceding Recall ===")
    print(lt_df.to_string(index=False))


if __name__ == "__main__":
    main()
