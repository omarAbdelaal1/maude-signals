# Reproducibility & Number Provenance

## 1. Frozen Evaluation Protocol
Defined in `src/evaluate_frozen.py`:
- **Prediction unit:** `product_code`
- **Score per code per cutoff:** most recent eligible month at that cutoff (`prior_rec_12m == 0`)
- **Forward window:** 12 months `[mi+1, mi+12]` across **66** walk-forward cutoffs (`2019-01` to `2024-06`)
- **Event definition:** distinct Class I recall event ID (`res_event_number` / `product_res_number`)
- **Review budget:** top-`k` distinct codes (`k = 10, 25, 50, 100, 150, 200`)
- **Model:** L2-regularized logistic regression fit via Newton-IRLS (`l2_penalty = 0.01`, `max_iter = 15`, `tol = 1e-5`) on **38** standardized features (7 report-stream, 8 detector flags/stats, 20 IMDRF problem-mix shares, `sib_any_6`, `cls_I`, `cls_II`), trained on `2010-01` through `2018-12`.

## 2. Canonical Bootstrap
Implemented in `src/bootstrap.py` (`paired_bootstrap_ci`):
- **Seed:** `42` (`np.random.default_rng(42)` instantiated fresh per comparison)
- **Resamples:** `10,000` paired resamples over the **66** cutoffs (`np.quantile(boots, [0.025, 0.975])`)
- **Order-independence:** Because each comparison draws from its own fresh `default_rng(42)` generator, intervals are strictly order-independent.

## 3. Exact Commands to Regenerate Paper Tables & Figures
- **All main results:** `python run_all.py`
- **Table II (Standalone Baselines) & Fig. 4 (Review-Budget Curve):** `python src/evaluate_paper_tables.py`
- **Table III (Frozen Evaluation):** `python results/01_frozen_evaluation.py` (uses `src/evaluate_frozen.py`)
- **Table IV (Ablations & Stratified AUCs):** `python src/evaluate_paired_boot.py` and `python src/evaluate_stratified.py`
- **Table V (Robustness Checks):** `python results/02_robustness_checks.py` (uses `src/evaluate_frozen_robustness.py`)
- **Regression Guard (Asserts all canonical intervals):** `python results/04_assert_paper_numbers.py`

## 4. Superseded Scripts (`src/_superseded/` — Do Not Use)
- `evaluate_fast_controlled.py` — `argsort` without average-rank tie handling
- `evaluate_no_prior_recall.py` — row-level alert-budget precision (counted duplicate code-month rows)
- `evaluate_no_prior_event.py` — ranked code-month rows instead of distinct product codes
- `evaluate_no_prior_ceiling.py` — ranked code-month rows instead of distinct product codes
- `evaluate_code_level.py` — paired a single end-of-period ranking with cumulative 6-year events
- `evaluate_code_cutoffs.py` — 94-code bootstrap on end-of-period ranking

## 5. Caveat on Live-API Reproducibility
openFDA (`https://api.fda.gov/download.json`) serves rolling weekly/quarterly snapshots (manifest generated `2026-12-14T05:20:03+0200`). Re-downloading at a later date will include newly added or updated FDA reports and recalls.
