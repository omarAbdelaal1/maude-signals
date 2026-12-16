#!/usr/bin/env python3
"""Vectorised baselines and detectors over the whole panel at once."""
import argparse, os
import numpy as np
import pandas as pd


def cusum_vec(Z, k):
    C = np.cumsum(Z - k, axis=1)
    run_min = np.minimum.accumulate(C, axis=1)
    return np.maximum(0.0, C - run_min)


def ewma_vec(Z, lam):
    out = np.zeros_like(Z)
    e = np.zeros(Z.shape[0])
    for t in range(Z.shape[1]):
        e = lam * Z[:, t] + (1 - lam) * e
        out[:, t] = e
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--panel", default="data/interim/panel.parquet")
    ap.add_argument("--out", default="data/interim")
    ap.add_argument("--k", type=float, default=0.5)
    ap.add_argument("--lam", type=float, default=0.2)
    args = ap.parse_args()

    p = pd.read_parquet(args.panel)
    p["pair"] = p["product_code"].astype(str) + "|" + p["term"].astype(str)
    months = sorted(p["month"].unique())
    wide = p.pivot_table(index="pair", columns="month", values="n", aggfunc="sum")
    wide = wide.reindex(columns=months).fillna(0)
    pairs = wide.index.to_numpy()
    N = wide.to_numpy(dtype=np.float64)

    first = p.drop_duplicates("pair").set_index("pair").loc[pairs]
    pair_code = first["product_code"].astype(str).to_numpy()
    pair_term = first["term"].astype(str).to_numpy()

    df = pd.DataFrame({"pair": p["pair"], "code": p["product_code"].astype(str),
                       "term": p["term"].astype(str), "month": p["month"], "n": p["n"]})
    code_tot = df.groupby(["month", "code"])["n"].sum().unstack(fill_value=0).reindex(index=months).fillna(0)
    term_tot = df.groupby(["month", "term"])["n"].sum().unstack(fill_value=0).reindex(index=months).fillna(0)
    all_tot = df.groupby("month")["n"].sum().reindex(months).fillna(0).to_numpy(dtype=float)

    C = code_tot.T.loc[pair_code].to_numpy(dtype=float)
    T = term_tot.T.loc[pair_term].to_numpy(dtype=float)
    E = C * T / np.maximum(all_tot, 1)
    Z = (N - E) / np.sqrt(np.maximum(E, 1))

    a = np.cumsum(N, axis=1)
    b = np.cumsum(C, axis=1) - a
    c = np.cumsum(T, axis=1) - a
    d = np.cumsum(all_tot)[None, :] - np.cumsum(C, axis=1) - np.cumsum(T, axis=1) + a
    with np.errstate(divide="ignore", invalid="ignore"):
        prr = (a / np.maximum(a + b, 1)) / (c / np.maximum(c + d, 1))
        chi2 = (a + b + c + d) * (a * d - b * c) ** 2 / np.maximum((a + b) * (c + d) * (a + c) * (b + d), 1)
        ror = (a * d) / np.maximum(b * c, 1e-9)
        se = np.sqrt(1 / np.maximum(a, 1) + 1 / np.maximum(b, 1) + 1 / np.maximum(c, 1) + 1 / np.maximum(d, 1))

    ror_lo = np.exp(np.log(np.maximum(ror, 1e-9)) - 1.96 * se)

    b1 = (prr >= 2) & (chi2 >= 4) & (a >= 3)
    b2 = ror_lo > 1
    S = cusum_vec(Z, args.k)
    W = np.abs(ewma_vec(Z, args.lam))

    def first_true(mask):
        idx = np.where(mask.any(axis=1), mask.argmax(axis=1), -1)
        out = np.full(mask.shape[0], None, dtype=object)
        ok = idx >= 0
        out[ok] = [months[i] for i in idx[ok]]
        return out

    stats = pd.DataFrame({
        "pair": pairs,
        "first_alarm_prr": first_true(b1),
        "first_alarm_ror": first_true(b2),
        "cusum_max": S.max(axis=1),
        "ewma_max": W.max(axis=1),
        "product_code": pair_code,
        "term": pair_term,
    })
    os.makedirs(args.out, exist_ok=True)
    stats.to_parquet(os.path.join(args.out, "detector_stats.parquet"), index=False)
    print("pairs:", len(stats), "months:", len(months))
    print("PRR alarms:", stats["first_alarm_prr"].notna().sum(),
          "ROR alarms:", stats["first_alarm_ror"].notna().sum())
    print("cusum p95 %.2f  ewma p95 %.3f" % (np.quantile(stats.cusum_max, .95), np.quantile(stats.ewma_max, .95)))


if __name__ == "__main__":
    main()
