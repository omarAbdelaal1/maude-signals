#!/usr/bin/env python3
"""
Step 2 - parse openFDA MAUDE device-event JSON into Parquet.
One row per (report, device). Narratives go to a separate table.
Usage:
  python src/parse_maude.py --raw data/raw/event --out data/interim --limit 1
  python src/parse_maude.py --raw data/raw/event --out data/interim
"""
import argparse, glob, json, os, sys, zipfile
import ijson
import pandas as pd

REPORT_FIELDS = ["mdr_report_key", "report_number", "event_key", "date_received",
                 "date_of_event", "event_type", "report_source_code", "report_date",
                 "manufacturer_name", "manufacturer_city", "manufacturer_state",
                 "manufacturer_country", "product_problems", "number_devices_in_event",
                 "number_patients_in_event", "adverse_event_flag", "product_problem_flag",
                 "remedial_action", "type_of_report"]

DEVICE_FIELDS = ["device_sequence_number", "brand_name", "generic_name", "model_number",
                 "catalog_number", "device_operator", "implant_flag", "device_class",
                 "device_report_product_code", "k_numbers", "pma_numbers", "udi_di",
                 "manufacturer_d_name", "manufacturer_d_country", "expiration_date_of_device"]

OPENFDA_FIELDS = ["product_code", "device_class", "device_name", "regulation_number",
                  "medical_specialty_description"]

TEXT_FIELDS = ["text_type_code", "date_report", "text"]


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


def open_json_stream(path):
    return _Ctx(path)


def as_list(v):
    if v is None:
        return []
    return v if isinstance(v, list) else [v]


def flatten(report):
    base = {}
    for k in REPORT_FIELDS:
        v = report.get(k)
        if isinstance(v, list) and k == "product_problems":
            v = "; ".join(str(x) for x in v if x is not None)
        base[k] = v
    devices = as_list(report.get("device"))
    if not devices:
        row = dict(base)
        for k in DEVICE_FIELDS:
            row[k] = None
        for k in OPENFDA_FIELDS:
            row["openfda_" + k] = None
        yield row
        return
    for dev in devices:
        if not isinstance(dev, dict):
            continue
        row = dict(base)
        for k in DEVICE_FIELDS:
            v = dev.get(k)
            if isinstance(v, list):
                v = "; ".join(str(x) for x in v if x is not None)
            row[k] = v
        openfda = dev.get("openfda") or {}
        if not isinstance(openfda, dict):
            openfda = {}
        for k in OPENFDA_FIELDS:
            v = openfda.get(k)
            if isinstance(v, list):
                v = "; ".join(str(x) for x in v if x is not None)
            row["openfda_" + k] = v
        yield row


def texts(report):
    for t in as_list(report.get("mdr_text")):
        if not isinstance(t, dict):
            continue
        yield {"mdr_report_key": report.get("mdr_report_key"),
               **{k: t.get(k) for k in TEXT_FIELDS}}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", default="data/raw/event")
    ap.add_argument("--out", default="data/interim")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--initial-only", action="store_true")
    args = ap.parse_args()

    files = sorted(glob.glob(os.path.join(args.raw, "*.json.zip")) +
                   glob.glob(os.path.join(args.raw, "*.json")))
    if not files:
        sys.exit("no JSON files found in " + args.raw)
    if args.limit:
        files = files[:args.limit]
    events_dir = os.path.join(args.out, "events")
    text_dir = os.path.join(args.out, "events_text")
    os.makedirs(events_dir, exist_ok=True)
    os.makedirs(text_dir, exist_ok=True)

    total_reports, total_rows = 0, 0
    for i, path in enumerate(files, 1):
        main_rows, text_rows = [], []
        n = 0
        with open_json_stream(path) as fh:
            for report in ijson.items(fh, "results.item"):
                n += 1
                if args.initial_only:
                    tor = report.get("type_of_report")
                    if isinstance(tor, list):
                        tor = "; ".join(str(x) for x in tor if x is not None)
                    if not str(tor or "").strip().lower().startswith("initial"):
                        continue
                main_rows.extend(flatten(report))
                text_rows.extend(texts(report))
        kept_rows = len(main_rows)
        pd.DataFrame(main_rows).to_parquet(os.path.join(events_dir, f"part-{i:03d}.parquet"), index=False)
        pd.DataFrame(text_rows).to_parquet(os.path.join(text_dir, f"part-{i:03d}.parquet"), index=False)
        del main_rows, text_rows
        total_reports += n
        total_rows += kept_rows
        print("  [%d/%d] %s reports=%d rows=%d" % (i, len(files), os.path.basename(path), n, kept_rows))

    print("total reports=%d total device rows=%d" % (total_reports, total_rows))


if __name__ == "__main__":
    main()
