#!/usr/bin/env python3
"""
One-command reproducibility runner for the MAUDE Signal Detection paper.
Runs results/01_frozen_evaluation.py, 02_robustness_checks.py, 03_ceiling_and_baselines.py in order.
"""
import subprocess, sys

SCRIPTS = [
    "results/01_frozen_evaluation.py",
    "results/02_robustness_checks.py",
    "results/03_ceiling_and_baselines.py",
]

for s in SCRIPTS:
    print(f"\n>>> Running {s} ...", flush=True)
    subprocess.run([sys.executable, s], check=True)
print("\nAll results regenerated in results/outputs/.")
