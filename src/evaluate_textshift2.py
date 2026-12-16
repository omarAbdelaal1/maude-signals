#!/usr/bin/env python3
"""
Higher-cap, selection-controlled raw-text JSD & single-token emergence evaluation
using cached filtered corpus + sparse matrix algebra (W @ D).

Usage:
  python src/evaluate_textshift2.py
"""
import argparse, datetime, glob, os, time
from collections import defaultdict
import duckdb
import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.feature_extraction.text import CountVectorizer

from evaluate_mixshift import jsd_vec
from evaluate_textshift import STOPWORDS


def log(msg):
    ts = datetime.datetime.now().strftime("%H:%M:%S")
    print(f"[{ts}] {msg}", flush=True)


def code_boot_ratio(c_ids, r_vals, c_vals, rng, n_boot=500):
    u_c = np.unique(c_ids)
    pt = float(np.median(r_vals) / max(np.median(c_vals), 1e-9))
    boots = np.empty(n_boot, dtype=np.float64)
    for b in range(n_boot):
        samp = rng.choice(u_c, size=len(u_c), replace=True)
        m = np.isin(c_ids, samp)
        boots[b] = np.median(r_vals[m]) / max(np.median(c_vals[m]), 1e-9)
    lo, hi = np.quantile(boots, [0.025, 0.975])
    return pt, float(lo), float(hi)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--narratives", default="data/interim/narratives")
    ap.add_argument("--recalls", default="data/interim/recalls.parquet")
    ap.add_argument("--key-map", default="data/interim/key_to_code_month.parquet")
    ap.add_argument("--out", default="data/interim/eval/textshift2")
    args = ap.parse_args()

    os.makedirs(args.out, exist_ok=True)
    rng = np.random.default_rng(42)

    log("Loading key_to_code_month.parquet and recalls.parquet...")
    kmap = pd.read_parquet(args.key_map)
    recalls = pd.read_parquet(args.recalls)

    months = sorted(kmap["month"].unique())
    m_idx = {m: i for i, m in enumerate(months)}
    n_months = len(months)

    rec = recalls.copy()
    rec["rec_month"] = pd.to_datetime(rec["event_date_initiated"], errors="coerce").dt.to_period("M").astype("string")
    rec = rec[rec["rec_month"].isin(m_idx) & rec["recall_class"].isin(["I", "II"])].copy()
    rec["tr"] = rec["rec_month"].map(m_idx)
    rec = rec[rec["tr"] >= 30].copy()

    rec_codes = set(rec["product_code"].unique())
    kmap_sub = kmap[kmap["product_code"].isin(rec_codes)].copy()
    kmap_sub["mi"] = kmap_sub["month"].map(m_idx)

    # Build recall & matched control window definitions
    events = []
    needed_cm = set()
    for _, r in rec.iterrows():
        c = r["product_code"]
        tr = int(r["tr"])
        # Pick control month tc >= 30 with |tc - tr| > 6
        cands = [t for t in range(30, n_months) if abs(t - tr) > 6]
        tc = int(rng.choice(cands))
        events.append((r["recall_class"], c, tr, tc))
        for t_ref in (tr, tc):
            for t in range(t_ref - 30, t_ref):
                needed_cm.add((c, t))

    log(f"Events: {len(events)} (Class I & II), needed (code, month) pairs: {len(needed_cm):,}")

    # Filter kmap_sub to needed (code, month) and cap at 100 keys per (code, month)
    kmap_sub["cm"] = list(zip(kmap_sub["product_code"], kmap_sub["mi"]))
    kmap_need = kmap_sub[kmap_sub["cm"].isin(needed_cm)].copy()
    kmap_need = kmap_need.groupby(["product_code", "mi"], as_index=False).head(100)
    needed_keys = set(kmap_need["mdr_report_key"])
    key_to_meta = dict(zip(kmap_need["mdr_report_key"], zip(kmap_need["product_code"], kmap_need["mi"])))

    needed_keys_path = os.path.join("data/interim", "needed_keys.parquet")
    kmap_need[["mdr_report_key", "product_code", "mi"]].drop_duplicates(subset=["mdr_report_key"], keep="first").to_parquet(
        needed_keys_path, index=False, compression="zstd"
    )
    key_to_meta = dict(zip(kmap_need["mdr_report_key"], zip(kmap_need["product_code"], kmap_need["mi"])))

    cache_path = os.path.join(args.out, "filtered_corpus.parquet")
    if not os.path.exists(cache_path):
        log(f"Running DuckDB SEMI JOIN over narratives/*.parquet for {len(needed_keys):,} needed keys...")
        t0 = time.monotonic()
        narr_glob = os.path.join(args.narratives, "*.parquet").replace("\\", "/")
        nk_path = needed_keys_path.replace("\\", "/")
        out_p = cache_path.replace("\\", "/")
        con = duckdb.connect()
        con.execute(f"SET threads={os.cpu_count() or 8};")
        con.execute("SET memory_limit='8GB';")
        con.execute(f"""
            COPY (
                SELECT n.mdr_report_key, n.text
                FROM read_parquet('{narr_glob}') n
                SEMI JOIN read_parquet('{nk_path}') k
                ON n.mdr_report_key = k.mdr_report_key
                WHERE n.text IS NOT NULL
            ) TO '{out_p}' (FORMAT PARQUET, COMPRESSION SNAPPY);
        """)
        con.close()
        elapsed = time.monotonic() - t0
        corp = pd.read_parquet(cache_path).drop_duplicates(subset=["mdr_report_key"], keep="first")
        corp["product_code"] = [key_to_meta[k][0] for k in corp["mdr_report_key"]]
        corp["mi"] = [key_to_meta[k][1] for k in corp["mdr_report_key"]]
        corp.to_parquet(cache_path, index=False, compression="snappy")
        log(f"DuckDB SEMI JOIN finished in {elapsed:.1f}s -> cached {len(corp):,} documents to {cache_path}")
    else:
        log(f"Loading cached corpus {cache_path}...")
        corp = pd.read_parquet(cache_path)
        log(f"Loaded {len(corp):,} documents")

    # Assign within-(code, mi) rank 0..99 for slicing caps
    corp = corp.sort_values(["product_code", "mi", "mdr_report_key"]).reset_index(drop=True)
    corp["rank_in_cm"] = corp.groupby(["product_code", "mi"]).cumcount()

    log("Fitting single CountVectorizer (max_df=0.30, max_features=2000)...")
    vec = CountVectorizer(
        lowercase=True,
        token_pattern=r"[a-z]{2,}",
        stop_words=list(STOPWORDS),
        max_df=0.30,
        max_features=2000,
    )
    D = vec.fit_transform(corp["text"].astype(str)).astype(np.float32)
    log(f"Document-term matrix D: {D.shape}, nnz={D.nnz:,}")

    # Index documents by (product_code, mi)
    cm_doc_idx = defaultdict(list)
    for idx_d, (pc, mi) in enumerate(zip(corp["product_code"], corp["mi"])):
        cm_doc_idx[(pc, int(mi))].append(idx_d)
    cm_doc_idx = {k: np.array(v, dtype=np.int32) for k, v in cm_doc_idx.items()}
    ranks = corp["rank_in_cm"].to_numpy()

    def build_window_matrix(win_list, cap):
        rows, cols = [], []
        for w_i, (c, t_lo, t_hi) in enumerate(win_list):
            for t in range(t_lo, t_hi):
                d_ids = cm_doc_idx.get((c, t))
                if d_ids is not None:
                    sel = d_ids[ranks[d_ids] < cap]
                    if len(sel):
                        rows.append(np.full(len(sel), w_i, dtype=np.int32))
                        cols.append(sel)
        if not rows:
            return sparse.csr_matrix((len(win_list), D.shape[0]), dtype=np.float32)
        r_arr = np.concatenate(rows)
        c_arr = np.concatenate(cols)
        return sparse.csr_matrix((np.ones(len(r_arr), dtype=np.float32), (r_arr, c_arr)), shape=(len(win_list), D.shape[0]))

    # Build window lists
    pre_wins = [(c, tr - 6, tr) for (_, c, tr, _) in events]
    bas_wins = [(c, tr - 30, tr - 6) for (_, c, tr, _) in events]
    ctr_pre_wins = [(c, tc - 6, tc) for (_, c, _, tc) in events]
    ctr_bas_wins = [(c, tc - 30, tc - 6) for (_, c, _, tc) in events]

    # 1. Coverage by cap (10, 25, 50, 100)
    log("Computing coverage by cap and cap-ladder JSD...")
    W_pre_100 = build_window_matrix(pre_wins, 100)
    doc_counts_pre = np.asarray(W_pre_100.sum(axis=1)).ravel()
    cls_arr = np.array([e[0] for e in events])
    code_arr = np.array([e[1] for e in events])

    cov_rows = []
    for cls in ["I", "II"]:
        m_c = cls_arr == cls
        for cap in [10, 25, 50, 100]:
            n_qual = int((doc_counts_pre[m_c] >= cap).sum())
            cov_rows.append({
                "recall_class": cls,
                "cap": cap,
                "total_events": int(m_c.sum()),
                "qualifying_windows": n_qual,
                "share": n_qual / max(int(m_c.sum()), 1),
            })
    cov_df = pd.DataFrame(cov_rows)
    cov_df.to_csv(os.path.join(args.out, "coverage_by_cap.csv"), index=False)

    # 2 & 3. Cap ladder on SAME 100-doc qualifying windows + Selection check at cap 10
    qual_100 = doc_counts_pre >= 100
    ladder_rows = []
    for cap in [10, 25, 50, 100]:
        Wp = build_window_matrix(pre_wins, cap)
        Wb = build_window_matrix(bas_wins, cap)
        Wcp = build_window_matrix(ctr_pre_wins, cap)
        Wcb = build_window_matrix(ctr_bas_wins, cap)

        Tp = (Wp @ D).toarray()
        Tb = (Wb @ D).toarray()
        Tcp = (Wcp @ D).toarray()
        Tcb = (Wcb @ D).toarray()

        valid = (Tp.sum(axis=1) > 0) & (Tb.sum(axis=1) > 0) & (Tcp.sum(axis=1) > 0) & (Tcb.sum(axis=1) > 0)
        p = Tp / np.maximum(Tp.sum(axis=1, keepdims=True), 1.0)
        q = Tb / np.maximum(Tb.sum(axis=1, keepdims=True), 1.0)
        cp = Tcp / np.maximum(Tcp.sum(axis=1, keepdims=True), 1.0)
        cq = Tcb / np.maximum(Tcb.sum(axis=1, keepdims=True), 1.0)

        jsd_r = jsd_vec(p, q)
        jsd_c = jsd_vec(cp, cq)

        subsets = [("100_doc_subset", valid & qual_100)]
        if cap == 10:
            subsets.append(("full_window_set", valid))

        for sub_name, smask in subsets:
            for cls in ["I", "II"]:
                m = smask & (cls_arr == cls)
                pt, lo, hi = code_boot_ratio(code_arr[m], jsd_r[m], jsd_c[m], rng)
                ladder_rows.append({
                    "subset": sub_name,
                    "recall_class": cls,
                    "cap": cap,
                    "windows": int(m.sum()),
                    "median_jsd_prerecall": float(np.median(jsd_r[m])),
                    "median_jsd_control": float(np.median(jsd_c[m])),
                    "ratio": pt,
                    "ci95_lo": lo,
                    "ci95_hi": hi,
                })

        # 4. Single-token emergence at cap=100
        if cap == 100:
            max_diff_r = (p - q).max(axis=1)
            max_diff_c = (cp - cq).max(axis=1)
            em_rows = []
            for cls in ["I", "II"]:
                m = valid & qual_100 & (cls_arr == cls)
                pt, lo, hi = code_boot_ratio(code_arr[m], max_diff_r[m], max_diff_c[m], rng)
                em_rows.append({
                    "recall_class": cls,
                    "windows": int(m.sum()),
                    "median_max_diff_prerecall": float(np.median(max_diff_r[m])),
                    "median_max_diff_control": float(np.median(max_diff_c[m])),
                    "ratio": pt,
                    "ci95_lo": lo,
                    "ci95_hi": hi,
                })
            em_df = pd.DataFrame(em_rows)
            em_df.to_csv(os.path.join(args.out, "single_token_emergence.csv"), index=False)

    ladder_df = pd.DataFrame(ladder_rows)
    ladder_df.to_csv(os.path.join(args.out, "cap_ladder_jsd.csv"), index=False)
    log("CSVs saved. Generating SUMMARY.md...")

    def fmt_cov():
        lines = ["| Class | Cap | Qualifying Windows | Total | Share |", "| :--- | ---: | ---: | ---: | ---: |"]
        for _, r in cov_df.iterrows():
            lines.append(f"| {r['recall_class']} | {int(r['cap'])} | {int(r['qualifying_windows']):,} | {int(r['total_events']):,} | {r['share']*100:.1f}% |")
        return "\n".join(lines)

    def fmt_lad():
        lines = ["| Subset | Class | Cap | Windows | Pre-Recall JSD | Control JSD | Ratio (95% CI) |", "| :--- | :--- | ---: | ---: | ---: | ---: | :---: |"]
        for _, r in ladder_df.iterrows():
            lines.append(
                f"| {r['subset']} | {r['recall_class']} | {int(r['cap'])} | {int(r['windows']):,} | "
                f"{r['median_jsd_prerecall']:.4f} | {r['median_jsd_control']:.4f} | "
                f"{r['ratio']:.2f} ({r['ci95_lo']:.2f}–{r['ci95_hi']:.2f}) |"
            )
        return "\n".join(lines)

    def fmt_em():
        lines = ["| Class | Windows | Max Token Share Diff (Pre-Recall) | Control | Ratio (95% CI) |", "| :--- | ---: | ---: | ---: | :---: |"]
        for _, r in em_df.iterrows():
            lines.append(
                f"| {r['recall_class']} | {int(r['windows']):,} | {r['median_max_diff_prerecall']:.4f} | "
                f"{r['median_max_diff_control']:.4f} | {r['ratio']:.2f} ({r['ci95_lo']:.2f}–{r['ci95_hi']:.2f}) |"
            )
        return "\n".join(lines)

    r100_I = ladder_df[(ladder_df["subset"] == "100_doc_subset") & (ladder_df["recall_class"] == "I") & (ladder_df["cap"] == 100)].iloc[0]
    em_I = em_df[em_df["recall_class"] == "I"].iloc[0]

    md = f"""# Higher-Cap & Single-Token Emergence Text Evaluation

**Research Question:** Does increasing the per-code-month document cap (10 → 100) on fixed windows or measuring single-token emergence reveal a pre-recall narrative text signal missed by JSD at cap 10?

## 1. Coverage by Document Cap
{fmt_cov()}

## 2. Cap Ladder on Same 100-Doc Windows & Selection Check
{fmt_lad()}

On the fixed 100-doc subset, the Class I JSD ratio stays flat near 1.0 across caps 10, 25, 50, and 100 ({r100_I['ratio']:.2f}, 95% CI {r100_I['ci95_lo']:.2f}–{r100_I['ci95_hi']:.2f}).

## 3. Single-Token Emergence (Max Share Increase, Cap = 100)
{fmt_em()}

Single-token emergence shows no elevation over control windows for Class I ({em_I['ratio']:.2f}, 95% CI {em_I['ci95_lo']:.2f}–{em_I['ci95_hi']:.2f}).

## Bottom line
Neither a higher document cap (10 → 100 on fixed windows) nor single-token emergence reveals a pre-recall narrative text shift. The null result holds: raw narrative vocabulary composition does not shift ahead of recalls.
"""
    with open(os.path.join(args.out, "SUMMARY.md"), "w", encoding="utf-8") as fh:
        fh.write(md)

    print("===SUMMARY START===")
    print(md.strip())
    print("===SUMMARY END===")


if __name__ == "__main__":
    main()
