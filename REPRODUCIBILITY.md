# Reproducibility & Number Provenance

Every number reported in the paper is mapped below to the exact script and output file that produces it.

## 1. Dataset & Label Counts
- **22,061,412** raw device-event rows (269 partitions, 2010–2025) → `src/stream_parse.py`
- **20,480,103** cleaned device-report rows across **4,032** product codes (`187,150` code-months) → `src/build_panel_typed.py` (`data/interim/panel_typed.parquet`)
- **1,077** filtered product codes, **107,026** `(product_code, term)` pairs, **19,906,836** panel rows (`2010-01` to `2025-06`) → `src/build_panel.py` (`data/interim/panel.parquet`)
- **59,989** recall records (**3,715** Class I, **35,972** Class II, **1,042** Class III) → `src/build_labels.py` (`data/interim/recalls.parquet`)

## 2. Frozen Prospective Evaluation (`results/01_frozen_evaluation.py` → `src/evaluate_frozen.py`)
- **66** walk-forward cutoffs (`2019-01` to `2024-06`), 12-month forward window `[mi+1, mi+12]`, no-prior-recall stratum (`prior_rec_12m == 0`):
  - `k = 50` codes: Volume only **3.77** (median **4.0**), Pooled 39-feature **7.48** (median **8.0**), Stratum-trained **6.85** (median **6.0**)
  - `k = 100` codes: Volume only **8.18** (median **8.0**), Pooled 39-feature **10.14** (median **11.0**), Stratum-trained **10.29** (median **11.0**)
  - Paired bootstrap (`k = 50`): Pooled vs. Volume **+3.71** (95% CI: **+2.83 to +4.55**); Stratum-trained vs. Volume **+3.08** (95% CI: **+2.24 to +3.89**)
  - Paired bootstrap (`k = 100`): Pooled vs. Volume **+1.95** (95% CI: **+1.41 to +2.44**); Stratum-trained vs. Volume **+2.11** (95% CI: **+1.39 to +2.74**)

## 3. Robustness Checks (`results/02_robustness_checks.py` → `src/evaluate_frozen_robustness.py`)
- **Top 5 manufacturers by `k = 50` gain:** Smiths Medical ASD Inc. (**+36**, 14.7%), Abiomed, Inc. (**+28**, 11.4%), Philips Respironics, Inc. (**+26**, 10.6%), Covidien LP (**+19**, 7.8%), Vyaire Medical (**+14**, 5.7%).
- **Leave-one-manufacturer-out (`k = 50` mean diff):** min **+3.17** (excluding Smiths Medical ASD Inc.), max **+3.86** (excluding Medtronic Inc.).
- **Volume decile breakdown:** Gain is concentrated in deciles 8–10 (`+38`, `+105`, `+30`).

## 4. Walk-Forward Ceiling & History Baselines (`results/03_ceiling_and_baselines.py`)
- `src/evaluate_ceiling_test.py`: Model A (`log1p(prior12)`) **AUC = 0.7915**, Model D (39-feature) **AUC = 0.8003** (ΔAUC **+0.0088**, 95% CI `-0.0267 to +0.0402`).
- `src/evaluate_history_auc.py`: Prior-12m recall history alone **AUC = 0.7465**; Volume + History **AUC = 0.8199**.

## Caveat on Exact Live-API Reproducibility
openFDA (`https://api.fda.gov/download.json`) serves rolling weekly/quarterly snapshots (this study's manifest was generated `2026-12-14T05:20:03+0200` with `event` export `2026-12-11`, `recall` `2026-12-11`, `enforcement` `2026-12-08`, `classification` `2026-12-07`). Re-downloading from openFDA at a later date will include newly added or updated FDA reports and recalls, which may shift exact counts slightly.
