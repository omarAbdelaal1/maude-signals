#!/usr/bin/env python3
"""
Download and parse openFDA MAUDE device/event partitions one at a time
so raw zip files do not accumulate on disk.

Usage:
  python src/stream_parse.py --out data/interim --limit 1
  python src/stream_parse.py --out data/interim
"""
import argparse, json, os, re, tempfile, time, urllib.request
from collections import deque
from concurrent.futures import ThreadPoolExecutor
import ijson
import pandas as pd

from parse_maude import flatten, open_json_stream, texts

DOWNLOAD_INDEX_URL = "https://api.fda.gov/download.json"
USER_AGENT = "maude-signals/1.0"


YEAR_RE = re.compile(r"\b(19\d{2}|20\d{2})\b")


def partition_in_years(part, from_year, to_year):
    text = f"{part.get('display_name', '')} {part.get('file', '')}"
    years = [int(y) for y in YEAR_RE.findall(text)]
    return any(from_year <= y <= to_year for y in years)


def download_file(url, dest_path):
    if os.path.exists(dest_path) and os.path.getsize(dest_path) > 0:
        return 0.0
    t0 = time.monotonic()
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    n_bytes = 0
    with urllib.request.urlopen(req, timeout=600) as resp:
        tmp_part = dest_path + ".part"
        with open(tmp_part, "wb") as fh:
            while True:
                chunk = resp.read(1024 * 1024)
                if not chunk:
                    break
                fh.write(chunk)
                n_bytes += len(chunk)
        os.replace(tmp_part, dest_path)
    return time.monotonic() - t0


def stem_for(url):
    parts = url.rstrip("/").split("/")
    filename = parts[-1]
    base = filename[:-9] if filename.endswith(".json.zip") else os.path.splitext(filename)[0]
    parent = parts[-2] if len(parts) >= 2 else ""
    return f"{parent}-{base}" if parent and parent != "event" else base


def fetch(part, tmp_dir):
    url = part["file"]
    stem = stem_for(url)
    zip_path = os.path.join(tmp_dir, f"{stem}.json.zip")
    dl_sec = download_file(url, zip_path)
    return part, zip_path, dl_sec


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data/interim")
    ap.add_argument("--from-year", type=int, default=2010)
    ap.add_argument("--to-year", type=int, default=2025)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--keep-zips", action="store_true")
    args = ap.parse_args()

    req = urllib.request.Request(DOWNLOAD_INDEX_URL, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(req, timeout=120) as resp:
        partitions = json.loads(resp.read().decode("utf-8"))["results"]["device"]["event"]["partitions"]

    selected = [p for p in partitions if partition_in_years(p, args.from_year, args.to_year)]
    selected.sort(key=lambda p: p.get("file", ""))
    if args.limit:
        selected = selected[:args.limit]

    events_dir = os.path.join(args.out, "events")
    text_dir = os.path.join(args.out, "events_text")
    os.makedirs(events_dir, exist_ok=True)
    os.makedirs(text_dir, exist_ok=True)

    tmp_dir = tempfile.gettempdir()
    total_reports, total_rows = 0, 0

    work = []
    for i, part in enumerate(selected, 1):
        url = part["file"]
        filename = os.path.basename(url)
        stem = stem_for(url)
        ev_out = os.path.join(events_dir, f"{stem}.parquet")
        txt_out = os.path.join(text_dir, f"{stem}.parquet")

        if os.path.exists(ev_out) and os.path.getsize(ev_out) > 0:
            print(f"  [{i}/{len(selected)}] skip {stem}")
            continue
        work.append((i, part, filename, ev_out, txt_out))

    work_iter = iter(work)
    inflight = deque()
    with ThreadPoolExecutor(max_workers=max(1, args.workers)) as pool:
        for _ in range(max(1, args.workers)):
            item = next(work_iter, None)
            if item is None:
                break
            inflight.append((pool.submit(fetch, item[1], tmp_dir), item))

        while inflight:
            fut, (i, part, filename, ev_out, txt_out) = inflight.popleft()
            _, zip_path, dl_sec = fut.result()

            nxt = next(work_iter, None)
            if nxt is not None:
                inflight.append((pool.submit(fetch, nxt[1], tmp_dir), nxt))

            main_rows, text_rows = [], []
            n = 0
            with open_json_stream(zip_path) as fh:
                for report in ijson.items(fh, "results.item"):
                    n += 1
                    tor = report.get("type_of_report")
                    if isinstance(tor, list):
                        tor = "; ".join(str(x) for x in tor if x is not None)
                    if not str(tor or "").strip().lower().startswith("initial"):
                        continue
                    main_rows.extend(flatten(report))
                    text_rows.extend(texts(report))

            kept_rows = len(main_rows)
            pd.DataFrame(main_rows).to_parquet(ev_out, index=False)
            pd.DataFrame(text_rows).to_parquet(txt_out, index=False)
            del main_rows, text_rows

            if not args.keep_zips and os.path.exists(zip_path):
                os.remove(zip_path)

            total_reports += n
            total_rows += kept_rows
            print(f"  [{i}/{len(selected)}] {filename} reports={n} rows={kept_rows} dl={dl_sec:.1f}s")

    print(f"total reports={total_reports} total device rows={total_rows}")


if __name__ == "__main__":
    main()
