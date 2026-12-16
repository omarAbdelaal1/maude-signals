#!/usr/bin/env python3
"""
Results Script 01: Frozen Prospective Evaluation (66 cutoffs, 12m forward window).
Reads config/config.yaml for seed and runs src/evaluate_frozen.py.
"""
import os, subprocess, sys, yaml

with open("config/config.yaml", "r", encoding="utf-8") as fh:
    cfg = yaml.safe_load(fh)

os.makedirs("results/outputs", exist_ok=True)
env = {**os.environ, "PYTHONHASHSEED": str(cfg["seed"]), "PYTHONPATH": "src"}
res = subprocess.run([sys.executable, "src/evaluate_frozen.py"], env=env, capture_output=True, text=True, check=True)
with open("results/outputs/01_frozen_evaluation.txt", "w", encoding="utf-8") as out:
    out.write(res.stdout)
print(res.stdout)
