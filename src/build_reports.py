#!/usr/bin/env python3
"""
Steps 3 and 4 - report identity and dates.

Step 3: collapse follow-up and supplemental reports onto the initial report.
        A report group is report_number. Keep the earliest date_received.
Step 4: normalise dates. openFDA dates are YYYYMMDD strings and are sometimes
        partial (YYYY, YYYYMM, or with 00 placeholders). Anything unusable
        becomes NaT and is counted, never silently dropped.

Usage:
  python src/build_reports.py --events data/interim/events.parquet --out data/interim
"""
import argparse, os
import pandas as pd


def parse_date(s):
    if s is None or (isinstance(s, float) and pd.isna(s)):
        return pd.NaT
    t = str(s).strip()
    if not t or not t.isdigit():
        return pd.NaT
    if len(t) == 8:
        if t[4:6] == "00" or t[6:8] == "00":
            return pd.NaT
        return pd.to_datetime(t, format="%Y%m%d", errors="coerce")
    if len(t) == 6 and t[4:6] != "00":
        return pd.to_datetime(t + "01", format="%Y%m%d", errors="coerce")
    if len(t) == 4:
        return pd.to_datetime(t + "0101", format="%Y%m%d", errors="coerce")
    return pd.NaT


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--events", default="data/interim/events.parquet")
    ap.add_argument("--out", default="data/interim")
    args = ap.parse_args()

    ev = pd.read_parquet(args.events)
    print("input rows:", len(ev), "unique report keys:", ev["mdr_report_key"].nunique())

    ev["date_received_dt"] = ev["date_received"].map(parse_date)
    ev["date_of_event_dt"] = ev["date_of_event"].map(parse_date)

    bad = ev["date_received_dt"].isna().sum()
    print("rows with unusable date_received:", bad, "(%.3f%%)" % (100.0 * bad / max(len(ev), 1)))

    ev["type_of_report"] = ev["type_of_report"].astype("string").str.strip().str.lower()
    ev["is_initial"] = ev["type_of_report"].str.startswith("initial")

    ev = ev.sort_values(["report_number", "is_initial", "date_received_dt"],
                        ascending=[True, False, True], na_position="last")

    n_keys = ev["mdr_report_key"].nunique()
    kept = ev.drop_duplicates(subset=["report_number"], keep="first").copy()
    print("unique report keys:", n_keys, "report_number groups kept:", len(kept),
          "duplicate versions dropped:", n_keys - len(kept))

    kept_keys = set(kept["mdr_report_key"].dropna())
    ev_final = ev[ev["mdr_report_key"].isin(kept_keys)].copy()
    ev_final["month"] = ev_final["date_received_dt"].dt.to_period("M").astype("string")

    os.makedirs(args.out, exist_ok=True)
    out = os.path.join(args.out, "reports.parquet")
    ev_final.to_parquet(out, index=False)

    print("rows written:", len(ev_final), "unique report keys:", ev_final["mdr_report_key"].nunique())
    print("date_received range:", ev_final["date_received_dt"].min(), "->", ev_final["date_received_dt"].max())
    print("rows missing device_report_product_code:", ev_final["device_report_product_code"].isna().sum())
    print("rows missing date_of_event:", ev_final["date_of_event_dt"].isna().sum())
    print("wrote", out)


if __name__ == "__main__":
    main()
