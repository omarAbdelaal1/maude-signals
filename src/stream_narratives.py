#!/usr/bin/env python3
"""
Stream openFDA MAUDE device/event JSON partitions (2010-2025) in parallel (Pool(4)) to extract:
1. Narrative text (mdr_report_key, text_type_code, text) -> data/interim/narratives/*.parquet (zstd)
2. Missing patient/device flags -> data/interim/patient_flags.parquet

Usage:
  python src/stream_narratives.py
"""
import argparse, datetime, glob, json, os, shutil, sys, tempfile, urllib.request
from multiprocessing import Pool
import ijson
import pandas as pd

from parse_maude import as_list, open_json_stream
from stream_parse import DOWNLOAD_INDEX_URL, USER_AGENT, download_file, partition_in_years, stem_for


def log(msg):
    ts = datetime.datetime.now().strftime("%H:%M:%S")
    print(f"[{ts}] {msg}", flush=True)


def dir_size_bytes(path):
    total = 0
    for root, _, files in os.walk(path):
        for f in files:
            total += os.path.getsize(os.path.join(root, f))
    return total


def process_one(task):
    part, out_narr, flags_parts_dir = task
    url = part["file"]
    stem = stem_for(url)
    narr_out = os.path.join(out_narr, f"{stem}.parquet")
    flag_out = os.path.join(flags_parts_dir, f"{stem}.parquet")
    if os.path.exists(narr_out) and os.path.getsize(narr_out) > 0:
        return (stem, 0, 0, 0, 0.0, "skipped")

    zip_path = os.path.join(tempfile.gettempdir(), f"{stem}.json.zip")
    try:
        dl_sec = download_file(url, zip_path)
        narr_rows = []
        flag_rows = []
        n_rep = 0
        n_no_txt = 0

        with open_json_stream(zip_path) as fh:
            for report in ijson.items(fh, "results.item"):
                n_rep += 1
                key = report.get("mdr_report_key")

                ls_flag = None
                for dev in as_list(report.get("device")):
                    if isinstance(dev, dict) and dev.get("life_sustain_support_flag") is not None:
                        ls_flag = dev.get("life_sustain_support_flag")
                        break

                p_age, p_sex, p_wt = None, None, None
                for pat in as_list(report.get("patient")):
                    if isinstance(pat, dict):
                        p_age = pat.get("patient_age")
                        p_sex = pat.get("patient_sex")
                        p_wt = pat.get("patient_weight")
                        break

                flag_rows.append({
                    "mdr_report_key": key,
                    "life_sustain_support_flag": ls_flag,
                    "patient_age": p_age,
                    "patient_sex": p_sex,
                    "patient_weight": p_wt,
                })

                txts = as_list(report.get("mdr_text"))
                if not txts:
                    n_no_txt += 1
                else:
                    has_any = False
                    for t in txts:
                        if isinstance(t, dict):
                            has_any = True
                            narr_rows.append({
                                "mdr_report_key": key,
                                "text_type_code": t.get("text_type_code"),
                                "text": t.get("text"),
                            })
                    if not has_any:
                        n_no_txt += 1

        n_txt = len(narr_rows)
        pd.DataFrame(narr_rows, columns=["mdr_report_key", "text_type_code", "text"]).to_parquet(
            narr_out, index=False, compression="zstd"
        )
        if not os.path.exists(flag_out):
            os.makedirs(flags_parts_dir, exist_ok=True)
            pd.DataFrame(flag_rows, columns=["mdr_report_key", "life_sustain_support_flag", "patient_age", "patient_sex", "patient_weight"]).to_parquet(
                flag_out, index=False, compression="zstd"
            )
        del narr_rows, flag_rows
        return (stem, n_rep, n_txt, n_no_txt, dl_sec, None)
    except Exception as exc:
        return (stem, 0, 0, 0, 0.0, str(exc))
    finally:
        if os.path.exists(zip_path):
            os.remove(zip_path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-narr", default="data/interim/narratives")
    ap.add_argument("--out-flags", default="data/interim/patient_flags.parquet")
    ap.add_argument("--from-year", type=int, default=2010)
    ap.add_argument("--to-year", type=int, default=2025)
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()

    os.makedirs(args.out_narr, exist_ok=True)
    flags_parts_dir = os.path.join(os.path.dirname(args.out_flags), "_patient_flags_parts")
    os.makedirs(flags_parts_dir, exist_ok=True)

    log("Fetching openFDA download manifest...")
    req = urllib.request.Request(DOWNLOAD_INDEX_URL, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(req, timeout=120) as resp:
        partitions = json.loads(resp.read().decode("utf-8"))["results"]["device"]["event"]["partitions"]

    selected = [p for p in partitions if partition_in_years(p, args.from_year, args.to_year)]
    selected.sort(key=lambda p: p.get("file", ""))
    if args.limit:
        selected = selected[:args.limit]
    log(f"Selected {len(selected)} partitions ({args.from_year}-{args.to_year}). Launching Pool(4)...")

    remaining = []
    skipped = 0
    for p in selected:
        st = stem_for(p["file"])
        nout = os.path.join(args.out_narr, f"{st}.parquet")
        if os.path.exists(nout) and os.path.getsize(nout) > 0:
            skipped += 1
        else:
            remaining.append(p)
    log(f"skipped {skipped} already-complete partitions ({len(remaining)} remaining)")
    if skipped < 250:
        sys.exit(f"ABORT: expected >= 250 skipped partitions, got {skipped}")

    tasks = [(p, args.out_narr, flags_parts_dir) for p in remaining]
    total_reports = 0
    total_text_rows = 0
    reports_no_text = 0
    failures = 0
    completed = 0

    with Pool(4) as pool:
        for stem, n_rep, n_txt, n_no, dl_sec, err in pool.imap_unordered(process_one, tasks):
            completed += 1
            if err == "skipped":
                skipped += 1
                log(f"[{completed}/{len(tasks)}] skip {stem}")
            elif err is not None:
                failures += 1
                log(f"[{completed}/{len(tasks)}] ERROR {stem}: {err}")
            else:
                total_reports += n_rep
                total_text_rows += n_txt
                reports_no_text += n_no
                log(f"[{completed}/{len(tasks)}] {stem} reports={n_rep} text={n_txt} dl={dl_sec:.1f}s")

            if completed % 20 == 0:
                free_gb = shutil.disk_usage(args.out_narr).free / (1024 ** 3)
                sz_gb = dir_size_bytes(args.out_narr) / (1024 ** 3)
                log(f"--- Disk check: narratives={sz_gb:.2f} GB, free={free_gb:.2f} GB ---")
                if free_gb < 2.0:
                    pool.terminate()
                    sys.exit(f"ABORT: Free disk space dropped to {free_gb:.2f} GB (< 2.0 GB).")
                if sz_gb > 6.0:
                    pool.terminate()
                    sys.exit(f"ABORT: Narratives disk size {sz_gb:.2f} GB exceeded 6.0 GB limit.")

    log("Concatenating patient_flags.parquet...")
    f_parts = sorted(glob.glob(os.path.join(flags_parts_dir, "*.parquet")))
    if f_parts:
        pf_df = pd.concat([pd.read_parquet(p) for p in f_parts], ignore_index=True)
        pf_df.to_parquet(args.out_flags, index=False, compression="zstd")
        shutil.rmtree(flags_parts_dir, ignore_errors=True)
        log(f"Saved {args.out_flags}: {len(pf_df):,} rows")

    n_parts_done = len(glob.glob(os.path.join(args.out_narr, "*.parquet")))
    narr_gb = dir_size_bytes(args.out_narr) / (1024 ** 3)
    log(f"Done. Partitions={n_parts_done}, text_rows={total_text_rows:,}, narratives_size={narr_gb:.2f} GB")

    md = f"""# Narrative & Patient-Flag Extraction Summary

- **Partitions processed:** {n_parts_done} / {len(selected)} (skipped: {skipped}, failures: {failures})
- **Total reports streamed (new):** {total_reports:,}
- **Total narrative text rows (new):** {total_text_rows:,}
- **Reports with no `mdr_text` (new):** {reports_no_text:,}
- **Narratives disk size (`zstd`):** {narr_gb:.2f} GB

## Bottom line
Streamed {n_parts_done} openFDA MAUDE partitions (2010–2025) into `data/interim/narratives/*.parquet` ({narr_gb:.2f} GB, `zstd`) and `data/interim/patient_flags.parquet` using `Pool(4)` while keeping peak disk usage bounded.
"""
    with open(os.path.join(args.out_narr, "SUMMARY.md"), "w", encoding="utf-8") as fh:
        fh.write(md)

    print("===SUMMARY START===")
    print(md.strip())
    print("===SUMMARY END===")


if __name__ == "__main__":
    main()
