#!/usr/bin/env python3
"""
Build code x month typed panel from data/interim/events/*.parquet (269 files),
reconcile against data/interim/panel.parquet, and report event_type distributions.

Usage:
  python src/build_panel_typed.py
"""
import argparse, datetime, glob, os, re
from collections import Counter, defaultdict
import numpy as np
import pandas as pd

MONTH_RE = re.compile(r"^\d{4}-(0[1-9]|1[0-2])$")


def log(msg):
    ts = datetime.datetime.now().strftime("%H:%M:%S")
    print(f"[{ts}] {msg}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--events", default="data/interim/events")
    ap.add_argument("--panel", default="data/interim/panel.parquet")
    ap.add_argument("--recalls", default="data/interim/recalls.parquet")
    ap.add_argument("--out-panel", default="data/interim/panel_typed.parquet")
    ap.add_argument("--out-dir", default="data/interim/typed")
    ap.add_argument("--start", default="2010-01")
    ap.add_argument("--end", default="2025-06")
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    parts = sorted(glob.glob(os.path.join(args.events, "*.parquet")))
    log(f"Found {len(parts)} event parquet files. Reading & aggregating...")

    cols = [
        "device_report_product_code", "date_received", "event_type",
        "implant_flag", "report_source_code", "manufacturer_d_name",
        "openfda_device_class", "openfda_medical_specialty_description",
        "openfda_regulation_number",
    ]

    agg_chunks = []
    static_map = {}
    mfr_sets = defaultdict(set)
    yr_ev_counts = Counter()

    for i, path in enumerate(parts, 1):
        df = pd.read_parquet(path, columns=cols)
        dr = df["date_received"].fillna("").astype(str).str.strip()
        df["month"] = dr.str[:4] + "-" + dr.str[4:6]
        df = df[df["month"].str.match(MONTH_RE, na=False)]
        df = df[(df["month"] >= args.start) & (df["month"] <= args.end)]
        df = df.dropna(subset=["device_report_product_code"]).copy()
        if df.empty:
            continue

        df["product_code"] = df["device_report_product_code"].astype(str).str.strip()
        et = df["event_type"].fillna("Unknown").astype(str).str.strip()
        et_low = et.str.lower()
        df["is_death"] = (et_low == "death").astype(np.int64)
        df["is_injury"] = (et_low == "injury").astype(np.int64)
        df["is_malf"] = (et_low == "malfunction").astype(np.int64)
        df["is_other"] = (et_low == "other").astype(np.int64)
        df["is_unk"] = (~et_low.isin(["death", "injury", "malfunction", "other"])).astype(np.int64)
        df["is_harm"] = df["is_death"] + df["is_injury"]
        df["is_imp"] = (df["implant_flag"].fillna("").astype(str).str.strip().str.upper() == "Y").astype(np.int64)

        rsc = df["report_source_code"].fillna("").astype(str).str.strip().str.lower()
        df["is_mfr"] = rsc.str.contains("manufacturer", na=False).astype(np.int64)
        df["is_uf"] = rsc.str.contains("user", na=False).astype(np.int64)
        df["is_vol"] = rsc.str.contains("voluntary", na=False).astype(np.int64)
        df["n_total"] = 1

        g = df.groupby(["product_code", "month"], as_index=False)[
            ["n_total", "is_harm", "is_death", "is_injury", "is_malf", "is_other",
             "is_unk", "is_imp", "is_mfr", "is_uf", "is_vol"]
        ].sum()
        agg_chunks.append(g)

        for pc, m, mfr in zip(df["product_code"], df["month"], df["manufacturer_d_name"]):
            if pd.notna(mfr) and str(mfr).strip():
                mfr_sets[(pc, m)].add(str(mfr).strip())

        for pc, dc, ms, rn in zip(
            df["product_code"], df["openfda_device_class"],
            df["openfda_medical_specialty_description"], df["openfda_regulation_number"]
        ):
            if pc not in static_map:
                static_map[pc] = (dc, ms, rn)

        df["year"] = df["month"].str[:4]
        for (yr, e_cat), cnt in df.groupby(["year", et]).size().items():
            yr_ev_counts[(yr, e_cat)] += int(cnt)

        if i % 50 == 0 or i == len(parts):
            log(f"  [{i}/{len(parts)}] processed")

    log("Combining chunks...")
    panel_t = pd.concat(agg_chunks, ignore_index=True).groupby(["product_code", "month"], as_index=False).sum()
    panel_t = panel_t.rename(columns={
        "is_harm": "n_harm", "is_death": "n_death", "is_injury": "n_injury",
        "is_malf": "n_malfunction", "is_other": "n_other", "is_unk": "n_unknown",
        "is_imp": "n_implanted", "is_mfr": "n_manufacturer",
        "is_uf": "n_user_facility", "is_vol": "n_voluntary",
    })
    panel_t["n_distinct_manufacturers"] = [
        len(mfr_sets.get((pc, m), ())) for pc, m in zip(panel_t["product_code"], panel_t["month"])
    ]
    panel_t["openfda_device_class"] = [static_map.get(pc, (None, None, None))[0] for pc in panel_t["product_code"]]
    panel_t["openfda_medical_specialty_description"] = [static_map.get(pc, (None, None, None))[1] for pc in panel_t["product_code"]]
    panel_t["openfda_regulation_number"] = [static_map.get(pc, (None, None, None))[2] for pc in panel_t["product_code"]]

    panel_t.to_parquet(args.out_panel, index=False)
    log(f"Saved {args.out_panel}: {len(panel_t)} rows, {panel_t['product_code'].nunique()} codes")

    # Reconciliation against existing panel.parquet
    log("Reconciling against existing panel.parquet...")
    old_p = pd.read_parquet(args.panel, columns=["product_code", "month", "n"])
    old_cm = old_p.groupby(["product_code", "month"], as_index=False)["n"].sum().rename(columns={"n": "n_exploded_old"})
    rec_m = panel_t[["product_code", "month", "n_total"]].merge(old_cm, on=["product_code", "month"], how="outer")
    both = rec_m.dropna(subset=["n_total", "n_exploded_old"])
    mismatches = int((both["n_total"] != both["n_exploded_old"]).sum())
    only_new = int(rec_m["n_exploded_old"].isna().sum())
    only_old = int(rec_m["n_total"].isna().sum())
    log(f"Reconciliation: new n_total={int(panel_t['n_total'].sum())}, old exploded n={int(old_cm['n_exploded_old'].sum())}, mismatches_on_shared={mismatches}, only_new={only_new}, only_old={only_old}")

    # Event type distribution overall and Class I vs rest
    recalls = pd.read_parquet(args.recalls)
    c1_codes = set(recalls.loc[recalls["recall_class"] == "I", "product_code"].dropna().astype(str))
    panel_t["has_class_I"] = panel_t["product_code"].isin(c1_codes)

    et_cols = ["n_death", "n_injury", "n_malfunction", "n_other", "n_unknown"]
    overall = panel_t[et_cols].sum()
    c1_dist = panel_t[panel_t["has_class_I"]][et_cols].sum()
    rest_dist = panel_t[~panel_t["has_class_I"]][et_cols].sum()

    def pct_row(s):
        tot = max(s.sum(), 1)
        return {k: (int(s[k]), float(s[k] / tot * 100.0)) for k in et_cols}

    ov_p = pct_row(overall)
    c1_p = pct_row(c1_dist)
    rs_p = pct_row(rest_dist)

    md = f"""# Typed Panel & Event-Type Evaluation

**Date Convention:** `month = date_received[:4] + "-" + date_received[4:6]` (matching `build_panel.py`).

## 1. Reconciliation vs. Existing `panel.parquet`
- **New `panel_typed.parquet`:** {len(panel_t):,} code-months, {panel_t['product_code'].nunique():,} codes, **{int(panel_t['n_total'].sum()):,}** unexploded device-report rows.
- **Existing `panel.parquet`:** {len(old_cm):,} code-months (1,077 filtered codes), **{int(old_cm['n_exploded_old'].sum()):,}** exploded report-term rows.
- **Shared code-months:** {len(both):,}; rows only in `panel_typed`: {only_new:,}; rows only in `panel.parquet` (zero-filled): {only_old:,}. *(Note: `panel.parquet` counts are exploded over `product_problems` terms, whereas `n_total` is unexploded.)*

## 2. Event-Type Distribution: Overall vs. Class I Recall Codes
| Event Type | Overall Count (%) | Class I Recall Codes (%) | Other Codes (%) |
| :--- | ---: | ---: | ---: |
| Death | {ov_p['n_death'][0]:,} ({ov_p['n_death'][1]:.2f}%) | {c1_p['n_death'][0]:,} ({c1_p['n_death'][1]:.2f}%) | {rs_p['n_death'][0]:,} ({rs_p['n_death'][1]:.2f}%) |
| Injury | {ov_p['n_injury'][0]:,} ({ov_p['n_injury'][1]:.2f}%) | {c1_p['n_injury'][0]:,} ({c1_p['n_injury'][1]:.2f}%) | {rs_p['n_injury'][0]:,} ({rs_p['n_injury'][1]:.2f}%) |
| Malfunction | {ov_p['n_malfunction'][0]:,} ({ov_p['n_malfunction'][1]:.2f}%) | {c1_p['n_malfunction'][0]:,} ({c1_p['n_malfunction'][1]:.2f}%) | {rs_p['n_malfunction'][0]:,} ({rs_p['n_malfunction'][1]:.2f}%) |
| Other | {ov_p['n_other'][0]:,} ({ov_p['n_other'][1]:.2f}%) | {c1_p['n_other'][0]:,} ({c1_p['n_other'][1]:.2f}%) | {rs_p['n_other'][0]:,} ({rs_p['n_other'][1]:.2f}%) |
| Unknown | {ov_p['n_unknown'][0]:,} ({ov_p['n_unknown'][1]:.2f}%) | {c1_p['n_unknown'][0]:,} ({c1_p['n_unknown'][1]:.2f}%) | {rs_p['n_unknown'][0]:,} ({rs_p['n_unknown'][1]:.2f}%) |

## Bottom line
[panel_typed.parquet](file:///c:/sharing1/ML4/maude-signals/data/interim/panel_typed.parquet) captures **{int(panel_t['n_total'].sum()):,}** device-report rows across **{panel_t['product_code'].nunique():,}** codes with event-type, implant, report-source, and manufacturer-diversity counts. Class I recall codes have a **{'higher' if (c1_p['n_death'][1]+c1_p['n_injury'][1]) > (rs_p['n_death'][1]+rs_p['n_injury'][1]) else 'lower'}** harm share (Death+Injury: **{c1_p['n_death'][1]+c1_p['n_injury'][1]:.2f}%** vs **{rs_p['n_death'][1]+rs_p['n_injury'][1]:.2f}%**).
"""
    with open(os.path.join(args.out_dir, "SUMMARY.md"), "w", encoding="utf-8") as fh:
        fh.write(md)

    print("===SUMMARY START===")
    print(md.strip())
    print("===SUMMARY END===")


if __name__ == "__main__":
    main()
