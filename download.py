#!/usr/bin/env python3
"""
Step 1 — download openFDA device data and write a manifest.

Usage:
  python download.py --out data/raw                      # everything (event+recall+enforcement+classification)
  python download.py --out data/raw --quarter 2024q1     # only one quarter of MAUDE events (quick test)
  python download.py --out data/raw --endpoints event,recall

Notes:
  * No API key is needed: these are static files on download.open.fda.gov.
  * Re-running is safe: files already downloaded with the right size are skipped.
  * Every later step must read manifest.json, never the raw folder directly.
"""
import argparse, hashlib, json, os, sys, time, urllib.request

MANIFEST_URL = "https://api.fda.gov/download.json"
UA = {"User-Agent": "maude-signals/1.0 (course project)"}

def get_json(url):
    req = urllib.request.Request(url, headers=UA)
    with urllib.request.urlopen(req, timeout=120) as r:
        return json.load(r)

def download(url, dest):
    os.makedirs(os.path.dirname(dest), exist_ok=True)
    if os.path.exists(dest) and os.path.getsize(dest) > 0:
        return os.path.getsize(dest), sha256(dest), True
    tmp = dest + ".part"
    req = urllib.request.Request(url, headers=UA)
    with urllib.request.urlopen(req, timeout=300) as r:
        if r.status != 200:
            raise RuntimeError(f"HTTP {r.status} for {url}")
        ctype = r.headers.get("Content-Type", "")
        expected = r.headers.get("Content-Length")
        h = hashlib.sha256()
        size = 0
        with open(tmp, "wb") as f:
            while True:
                chunk = r.read(1024 * 256)
                if not chunk:
                    break
                f.write(chunk)
                h.update(chunk)
                size += len(chunk)
        if expected and int(expected) != size:
            os.remove(tmp)
            raise RuntimeError(f"size mismatch for {url}: got {size}, expected {expected}")
    os.replace(tmp, dest)
    return size, h.hexdigest(), False

def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data/raw")
    ap.add_argument("--endpoints", default="event,recall,enforcement,classification")
    ap.add_argument("--quarter", default=None, help="e.g. 2024q1 (MAUDE events only)")
    args = ap.parse_args()

    root = get_json(MANIFEST_URL)
    dev = root["results"]["device"]
    endpoints = [e.strip() for e in args.endpoints.split(",") if e.strip()]

    os.makedirs(args.out, exist_ok=True)
    manifest = {"generated_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
                "source": MANIFEST_URL, "endpoints": {}}
    mpath = os.path.join(args.out, "manifest.json")
    if os.path.exists(mpath):
        with open(mpath) as f:
            old = json.load(f)
        manifest["endpoints"] = old.get("endpoints", {})

    for ep in endpoints:
        if ep not in dev:
            print(f"[skip] {ep}: not in download.json", file=sys.stderr)
            continue
        info = dev[ep]
        parts = info.get("partitions", [])
        if args.quarter and ep == "event":
            parts = [p for p in parts if args.quarter in p.get("display_name", "").lower()
                     or args.quarter in p.get("file", "").lower()]
        print(f"[{ep}] export_date={info.get('export_date')} partitions={len(parts)} total_records={info.get('total_records')}")
        entry = manifest["endpoints"].setdefault(ep, {"export_date": info.get("export_date"),
                                                     "total_records": info.get("total_records"),
                                                     "files": []})
        entry["export_date"] = info.get("export_date")
        entry["total_records"] = info.get("total_records")
        have = {f["file"] for f in entry["files"]}
        for i, p in enumerate(parts, 1):
            name = os.path.basename(p["file"])
            dest = os.path.join(args.out, ep, name)
            if name in have and os.path.exists(dest):
                print(f"  [{i}/{len(parts)}] have {name}")
                continue
            t0 = time.time()
            size, digest, skipped = download(p["file"], dest)
            entry["files"].append({"file": name, "url": p["file"], "bytes": size,
                                   "sha256": digest, "records": p.get("records"),
                                   "display_name": p.get("display_name")})
            with open(mpath, "w") as f:
                json.dump(manifest, f, indent=2)
            print(f"  [{i}/{len(parts)}] {name} {size/1e6:.1f} MB in {time.time()-t0:.1f}s")

    with open(mpath, "w") as f:
        json.dump(manifest, f, indent=2)
    print(f"manifest -> {mpath}")

if __name__ == "__main__":
    main()
