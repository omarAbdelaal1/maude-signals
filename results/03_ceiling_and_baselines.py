#!/usr/bin/env python3
"""
Results Script 03: Walk-Forward Ceiling Test & Baselines.
Runs src/evaluate_ceiling_test.py and src/evaluate_history_auc.py.
"""
import os, subprocess, sys, yaml

with open("config/config.yaml", "r", encoding="utf-8") as fh:
    cfg = yaml.safe_load(fh)

os.makedirs("results/outputs", exist_ok=True)
env = {**os.environ, "PYTHONHASHSEED": str(cfg["seed"]), "PYTHONPATH": "src"}
out_txt = []
for script in ["src/evaluate_ceiling_test.py", "src/evaluate_history_auc.py"]:
    res = subprocess.run([sys.executable, script], env=env, capture_output=True, text=True, check=True)
    out_txt.append(f"=== {script} ===\n{res.stdout}\n")
full = "\n".join(out_txt)
with open("results/outputs/03_ceiling_and_baselines.txt", "w", encoding="utf-8") as out:
    out.write(full)
print(full)
