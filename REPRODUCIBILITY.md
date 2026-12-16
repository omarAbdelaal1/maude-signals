# Reproducibility & Number Provenance

## 1. Frozen Protocol
Defined verbatim at the top of `src/evaluate_frozen.py`:
- **Prediction unit:** `product_code`
- **Score per code per cutoff:** the code's most recent eligible month at that cutoff (`prior_rec_12m == 0`), using only information available at the cutoff
- **Forward window:** 12 months `[mi+1, mi+12]`
- **Event definition:** distinct Class I recall event ID (`res_event_number` / `product_res_number`)
- **Review budget:** top-`k` distinct codes (`k = 50, 100`)
- **Cutoffs:** 66 monthly cutoffs from `2019-01` to `2024-06`

## 2. Canonical Bootstrap (`src/bootstrap.py`)
All manuscript confidence intervals use `paired_bootstrap(diffs, seed=42, n_boot=10000)` in `src/bootstrap.py`:
- **RNG:** fresh `np.random.default_rng(42)` per comparison (intervals are **order-independent** because no comparison shares an RNG stream with another)
- **Resamples:** `10,000` iterations with replacement over the 66 cutoffs
- **Percentiles:** `np.quantile(boots, [0.025, 0.975])`

## 3. Exact Commands to Regenerate Paper Tables & Figures
- **Table II** (Standalone baselines & 38-feature model at `k=50, 100`) & **Figures 4–5** (Review-budget curve `k=10..200`, Lead-time days):
  ```bash
  PYTHONPATH="src;src/_superseded" python src/evaluate_paper_tables.py
  ```
- **Table III** (Frozen evaluation & stratum-trained model at `k=50, 100`):
  ```bash
  PYTHONPATH="src;src/_superseded" python src/evaluate_frozen.py
  ```
- **Table IV** (Ablations: Volume+History vs Volume, 38-feat+History vs Volume+History):
  ```bash
  PYTHONPATH="src;src/_superseded" python src/evaluate_paired_boot.py
  PYTHONPATH="src;src/_superseded" python src/evaluate_stratified.py
  ```
- **Table V** (Robustness: manufacturer, volume decile, LOMO):
  ```bash
  PYTHONPATH="src;src/_superseded" python src/evaluate_frozen_robustness.py
  ```
- **Regression Guard** (asserts all canonical intervals within `0.005`):
  ```bash
  PYTHONPATH="src;src/_superseded" python results/04_assert_paper_numbers.py
  ```

## 4. Superseded Scripts (`src/_superseded/` — Do Not Use)
- `evaluate_fast_controlled.py` (corrupted tie-handling AUCs)
- `evaluate_no_prior_recall.py` (row-level alert-budget precision)
- `evaluate_no_prior_event.py`, `evaluate_no_prior_ceiling.py` (row-ranked event budget)
- `evaluate_code_level.py`, `evaluate_code_cutoffs.py` (end-of-period cumulative code-level hits)

## 5. Caveat on Live-API Reproducibility
openFDA (`https://api.fda.gov/download.json`) serves rolling snapshots (this study's manifest was generated `2026-12-14T05:20:03+0200`). Re-downloading at a later date will include newly added FDA reports and recalls.
