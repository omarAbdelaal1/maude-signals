#!/usr/bin/env python3
"""
Stream per-partition events parquet files to build the monthly
(product_code, term, month) panel for signal detection.

Usage:
  python src/build_panel.py --events data/interim/events --recalls data/interim/recalls.parquet --out data/interim
"""
import argparse, glob, os, re, sys
from collections import Counter, defaultdict
import pandas as pd

MONTH_RE = re.compile(r"^\d{4}-(0[1-9]|1[0-2])$")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--events", default="data/interim/events")
    ap.add_argument("--recalls", default="data/interim/recalls.parquet")
    ap.add_argument("--out", default="data/interim")
    ap.add_argument("--start", default="2010-01")
    ap.add_argument("--end", default="2025-06")
    ap.add_argument("--min-term-reports", type=int, default=500)
    ap.add_argument("--min-months", type=int, default=24)
    ap.add_argument("--min-recalls", type=int, default=3)
    args = ap.parse_args()

    parts = sorted(glob.glob(os.path.join(args.events, "*.parquet")))
    if not parts:
        sys.exit("no *.parquet files found in " + args.events)

    pair_month_counts = Counter()
    term_totals = Counter()
    pc_months = defaultdict(set)

    for i, path in enumerate(parts, 1):
        df = pd.read_parquet(path, columns=["device_report_product_code", "product_problems", "date_received"])
        dr = df["date_received"].fillna("").astype(str).str.strip()
        df["month"] = dr.str[:4] + "-" + dr.str[4:6]
        df = df[df["month"].str.match(MONTH_RE, na=False)]
        df = df[(df["month"] >= args.start) & (df["month"] <= args.end)]
        df = df.dropna(subset=["device_report_product_code"])

        for pc, m in zip(df["device_report_product_code"], df["month"]):
            pc_months[pc].add(m)

        df["term"] = df["product_problems"].fillna("").astype(str).str.split(";")
        exploded = df.explode("term")
        exploded["term"] = exploded["term"].str.strip()
        exploded = exploded[exploded["term"] != ""]

        for pc, term, m in zip(exploded["device_report_product_code"], exploded["term"], exploded["month"]):
            pair_month_counts[(pc, term, m)] += 1
            term_totals[term] += 1

        print(f"  [{i}/{len(parts)}] {os.path.basename(path)} rows_in_window={len(df)} exploded={len(exploded)}")

    kept_terms = {t for t, c in term_totals.items() if c >= args.min_term_reports}
    print(f"terms kept (>= {args.min_term_reports} reports): {len(kept_terms)} / {len(term_totals)}")

    pcs_by_months = {pc for pc, ms in pc_months.items() if len(ms) >= args.min_months}
    print(f"product codes with >= {args.min_months} months: {len(pcs_by_months)}")

    rec = pd.read_parquet(args.recalls)
    date_col = "event_date_initiated" if "event_date_initiated" in rec.columns else "event_date"
    rec["rec_month"] = pd.to_datetime(rec[date_col], errors="coerce").dt.to_period("M").astype("string")
    rec_win = rec[(rec["rec_month"] >= args.start) & (rec["rec_month"] <= args.end)]
    recalls_per_pc = rec_win.groupby("product_code").size()
    pcs_by_recalls = set(recalls_per_pc[recalls_per_pc >= args.min_recalls].index)
    print(f"product codes with >= {args.min_recalls} recalls in window: {len(pcs_by_recalls)}")

    kept_pcs = sorted(pcs_by_months & pcs_by_recalls)
    print(f"product codes passing both filters: {len(kept_pcs)}")

    if not kept_pcs:
        sys.exit("WARNING: zero product codes pass the filter; not writing panel.parquet.")

    kept_pcs_set = set(kept_pcs)
    filtered_rows = [
        {"product_code": pc, "term": term, "month": m, "n": n}
        for (pc, term, m), n in pair_month_counts.items()
        if pc in kept_pcs_set and term in kept_terms
    ]
    if not filtered_rows:
        sys.exit("WARNING: zero (product_code, term) pairs remain after filtering; not writing panel.parquet.")

    counts_df = pd.DataFrame(filtered_rows)
    pairs = counts_df[["product_code", "term"]].drop_duplicates()
    all_months = pd.DataFrame({"month": pd.period_range(args.start, args.end, freq="M").astype(str)})
    grid = pairs.merge(all_months, how="cross")
    panel = grid.merge(counts_df, on=["product_code", "term", "month"], how="left")
    panel["n"] = panel["n"].fillna(0).astype(int)

    matched_rec = rec[rec["recall_class"].notna()]
    dom_class = (
        matched_rec.groupby("product_code")["recall_class"]
        .agg(lambda s: s.value_counts().index[0])
        .rename("dominant_recall_class")
        .reset_index()
    )
    panel = panel.merge(dom_class, on="product_code", how="left")

    n_pairs = len(pairs)
    n_months = len(all_months)
    pcs_with_class = int(panel.loc[panel["dominant_recall_class"].notna(), "product_code"].nunique())
    total_reports = int(panel["n"].sum())

    print(f"pairs: {n_pairs}")
    print(f"panel rows: {len(panel)}")
    print(f"months: {n_months}")
    print(f"codes with a class: {pcs_with_class}")
    print(f"total reports: {total_reports}")

    os.makedirs(args.out, exist_ok=True)
    out_path = os.path.join(args.out, "panel.parquet")
    panel.to_parquet(out_path, index=False)
    print("wrote", out_path)


if __name__ == "__main__":
    main()
