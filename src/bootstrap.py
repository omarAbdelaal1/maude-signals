#!/usr/bin/env python3
"""
Canonical paired bootstrap helper for MAUDE Signal Detection.
Uses a fresh np.random.default_rng(seed) per call so intervals are order-independent.
"""
import numpy as np


def paired_bootstrap_ci(d, seed=42, n_boot=10000):
    rng = np.random.default_rng(seed)
    arr = np.asarray(d, dtype=np.float64)
    n = len(arr)
    boots = np.array([arr[rng.integers(0, n, size=n)].mean() for _ in range(n_boot)])
    lo, hi = np.quantile(boots, [0.025, 0.975])
    return float(arr.mean()), float(lo), float(hi)
