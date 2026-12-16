#!/usr/bin/env python3
"""
Build recall/enforcement labels by streaming openFDA device/recall and
device/enforcement JSON exports and joining on normalised Z-number.

Usage:
  python src/build_labels.py --recall data/raw/recall --enforcement data/raw/enforcement --out data/interim
"""
import argparse, glob, os, re, sys, zipfile
import ijson
import pandas as pd

Z_RE = re.compile(r"^Z(\d{4})(\d{2}|\d{4})$")
CLASS_RE = re.compile(r"\bClass\s+(I{1,3})\b", re.IGNORECASE)


class _Ctx:
    def __init__(self, path):
        self.path = path

    def __enter__(self):
        if self.path.endswith(".zip"):
            self.zf = zipfile.ZipFile(self.path)
            self.fh = self.zf.open(self.zf.namelist()[0])
            return self.fh
        self.zf = None
        self.fh = open(self.path, "rb")
        return self.fh

    def __exit__(self, *a):
        try:
            self.fh.close()
        finally:
            if self.zf is not None:
                self.zf.close()


def find_files(raw_dir):
    files = sorted(glob.glob(os.path.join(raw_dir, "*.json.zip")) +
                   glob.glob(os.path.join(raw_dir, "*.json")))
    if not files:
        sys.exit("no JSON files found in " + raw_dir)
    return files


def normalise_z(val):
    if val is None or (isinstance(val, float) and pd.isna(val)):
        return None
    cleaned = re.sub(r"[^A-Z0-9]", "", str(val).upper())
    m = Z_RE.match(cleaned)
    if not m:
        return None
    num, yr = m.group(1), m.group(2)
    if len(yr) == 2:
        yr = "20" + yr
    return f"Z-{num}-{yr}"


def extract_class(val):
    if val is None or (isinstance(val, float) and pd.isna(val)):
        return None
    m = CLASS_RE.search(str(val))
    return m.group(1).upper() if m else None


def stream_recall(raw_dir):
    rows = []
    for path in find_files(raw_dir):
        with _Ctx(path) as fh:
            for rec in ijson.items(fh, "results.item"):
                openfda = rec.get("openfda") or {}
                if not isinstance(openfda, dict):
                    openfda = {}
                dev_name = openfda.get("device_name")
                if isinstance(dev_name, list):
                    dev_name = "; ".join(str(x) for x in dev_name if x is not None)
                rows.append({
                    "product_res_number": rec.get("product_res_number"),
                    "product_code": rec.get("product_code"),
                    "event_date_initiated": rec.get("event_date_initiated"),
                    "reason_for_recall": rec.get("reason_for_recall"),
                    "root_cause_description": rec.get("root_cause_description"),
                    "recalling_firm": rec.get("recalling_firm"),
                    "res_event_number": rec.get("res_event_number"),
                    "openfda_device_name": dev_name,
                })
    return pd.DataFrame(rows)


def stream_enforcement(raw_dir):
    rows = []
    for path in find_files(raw_dir):
        with _Ctx(path) as fh:
            for rec in ijson.items(fh, "results.item"):
                rows.append({
                    "recall_number": rec.get("recall_number"),
                    "classification": rec.get("classification"),
                    "recall_initiation_date": rec.get("recall_initiation_date"),
                    "product_type": rec.get("product_type"),
                })
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--recall", default="data/raw/recall")
    ap.add_argument("--enforcement", default="data/raw/enforcement")
    ap.add_argument("--out", default="data/interim")
    args = ap.parse_args()

    rec = stream_recall(args.recall)
    enf = stream_enforcement(args.enforcement)

    rec["z_number"] = rec["product_res_number"].map(normalise_z)
    enf["z_number"] = enf["recall_number"].map(normalise_z)

    rec_usable = int(rec["z_number"].notna().sum())
    enf_usable = int(enf["z_number"].notna().sum())
    rec_dups = int(rec.loc[rec["z_number"].notna(), "z_number"].duplicated().sum())
    enf_dups = int(enf.loc[enf["z_number"].notna(), "z_number"].duplicated().sum())

    print(f"recall records: {len(rec)} (usable Z: {rec_usable}, duplicate Z: {rec_dups})")
    print(f"enforcement records: {len(enf)} (usable Z: {enf_usable}, duplicate Z: {enf_dups})")

    enf_dedup = enf.loc[enf["z_number"].notna()].drop_duplicates(subset=["z_number"], keep="first")
    merged = rec.merge(enf_dedup, on="z_number", how="left")
    merged["matched"] = merged["classification"].notna()
    merged["recall_class"] = merged["classification"].map(extract_class)

    n_matched = int(merged["matched"].sum())
    share_matched = 100.0 * n_matched / max(len(merged), 1)
    print(f"matched: {n_matched} / {len(merged)} ({share_matched:.2f}%)")
    print("class mix among matched:")
    print(merged.loc[merged["matched"], "recall_class"].value_counts(dropna=False).to_string())

    dt = pd.to_datetime(merged["event_date_initiated"], errors="coerce")
    in_window = (dt >= "2010-01-01") & (dt <= "2025-06-30")
    win_total = int(in_window.sum())
    win_matched = int((in_window & merged["matched"]).sum())
    win_rate = 100.0 * win_matched / max(win_total, 1)
    print(f"matched (2010-01-01 to 2025-06-30): {win_matched} / {win_total} ({win_rate:.2f}%)")

    os.makedirs(args.out, exist_ok=True)
    out_path = os.path.join(args.out, "recalls.parquet")
    merged.to_parquet(out_path, index=False)
    print("wrote", out_path)


if __name__ == "__main__":
    main()
