#!/usr/bin/env python3
"""
Results Script 02: Robustness of k=50 Gain (Manufacturer, Volume Decile, LOMO).
Reads config/config.yaml for seed and runs src/evaluate_frozen_robustness.py.
"""
import os, subprocess, sys, yaml

with open("config/config.yaml", "r", encoding="utf-8") as fh:
    cfg = yaml.safe_load(fh)

os.makedirs("results/outputs", exist_ok=True)
env = {**os.environ, "PYTHONHASHSEED": str(cfg["seed"]), "PYTHONPATH": "src"}
res = subprocess.run([sys.executable, "src/evaluate_frozen_robustness.py"], env=env, capture_output=True, text=True, check=True)
with open("results/outputs/02_robustness_checks.txt", "w", encoding="utf-8") as out:
    out.write(res.stdout)
print(res.stdout)
