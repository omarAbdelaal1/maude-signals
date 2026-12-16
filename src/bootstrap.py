#!/usr/bin/env python3
"""
Canonical paired bootstrap helper for MAUDE Signal Detection.
Uses a fresh np.random.default_rng(seed) per call so intervals are
order-independent across comparisons.
"""
import numpy as np


def paired_bootstrap(diffs, seed=42, n_boot=10000):
    """
    Resample `diffs` with replacement `n_boot` times using a fresh RNG.
    Returns (observed_mean, ci95_lo, ci95_hi).
    """
    d = np.asarray(diffs, dtype=np.float64)
    rng = np.random.default_rng(seed)
    n = len(d)
    boots = np.array([d[rng.integers(0, n, size=n)].mean() for _ in range(n_boot)])
    lo, hi = np.quantile(boots, [0.025, 0.975])
    return float(d.mean()), float(lo), float(hi)
