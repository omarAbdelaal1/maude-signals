# MAUDE Signal Detection

Public reproducibility repository for evaluating disproportionality methods (PRR, ROR), sequential detectors (CUSUM, EWMA), and structured-feature models on FDA MAUDE medical device adverse event reports and recall/enforcement labels.

## Quickstart (One-Command Reproduction)

Assuming `data/interim/` has been built (see **Data Setup** below):

```bash
python run_all.py
```

- **Expected runtime:** ~3 minutes (on a 16-core, 16 GB RAM machine).
- **Exact output files produced:**
  - `results/outputs/01_frozen_evaluation.txt` (from `results/01_frozen_evaluation.py`)
  - `results/outputs/02_robustness_checks.txt` (from `results/02_robustness_checks.py`)
  - `results/outputs/03_ceiling_and_baselines.txt` (from `results/03_ceiling_and_baselines.py`)
  - `data/interim/eval/ceiling_test/ceiling_models.csv` and `permutation_importance.csv`

## Environment & Configuration
- Python `3.12.6`, pinned dependencies in [requirements.txt](requirements.txt):
  ```bash
  python -m venv .venv
  pip install -r requirements.txt
  ```
- Global seed (`42`), date windows (`2010-01` to `2025-06`, walk-forward `2019-01+`), and model hyperparameters are centralized in [config/config.yaml](config/config.yaml).

## Data Setup (Rebuildable from Public openFDA Endpoints)
Large raw and interim Parquet/JSON files are excluded via [.gitignore](.gitignore). To rebuild from public openFDA dumps (`https://api.fda.gov/download.json`):
1. `python src/download.py --out data/raw --endpoints classification recall enforcement` (records download dates in `data/raw/manifest.json`)
2. `python src/stream_parse.py --out data/interim --from-year 2010 --to-year 2025 --workers 8` (~90 min)
3. `python src/build_labels.py --recall data/raw/recall --enforcement data/raw/enforcement --out data/interim`
4. `python src/build_panel.py --events data/interim/events --recalls data/interim/recalls.parquet --out data/interim`

## Frozen Evaluation Definition
See [src/evaluate_frozen.py](src/evaluate_frozen.py):
- **Prediction unit:** `product_code`
- **Score per code per cutoff:** most recent eligible month at that cutoff (`prior_rec_12m == 0`)
- **Forward window:** 12 months `[mi+1, mi+12]`
- **Event definition:** distinct Class I recall event ID (`res_event_number` / `product_res_number`)
- **Review budget:** top-`k` distinct codes (`k = 50, 100`)

## Void / Superseded Numbers
Superseded scripts have been quarantined in `src/_superseded/` so they cannot be run by accident:
- **Row-level alert-budget precision** (`0.40`, `0.36`, `0.18` at `k = 10, 25, 50` in `src/_superseded/evaluate_no_prior_recall.py`) — counted duplicate code-month rows for the same device/event.
- **Event-level row-ranked alert budget** (`3` events at `k = 10..100` in `src/_superseded/evaluate_no_prior_event.py` and `evaluate_no_prior_ceiling.py`) — ranked code-month rows instead of distinct product codes.
- **End-of-period cumulative code-level hits** (`48` events for pooled / `50` for stratum-trained at `k = 100` in `src/_superseded/evaluate_code_level.py` and `+24.0` / `+26.3` deltas in `evaluate_code_cutoffs.py`) — paired a single end-of-period ranking with cumulative 6-year events.
- **Corrupted tie-handling AUCs** (`0.146` / `0.101` in `src/_superseded/evaluate_fast_controlled.py`) — `argsort` without average-rank tie handling.
