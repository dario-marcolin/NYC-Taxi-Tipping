# Phase 8: Validation

## Status
- **Done** (27 December 2026). Lead: Hiba.

## Script
- **`src/nyc_taxi_tipping/evaluate.py`**.
- **Run**: `uv run python -m nyc_taxi_tipping.evaluate`. It tests the baseline and writes its row in `report/results_table.csv`.
- **New package**: `scikit-learn`.

## How models are compared
- Only September and October are used. November is kept for the final test.
- Trips are sorted by time and cut into weeks, starting on 1 September.
- 4 folds: learn from weeks 1-4 and test on week 5, then 1-5 / 6, 1-6 / 7, 1-7 / 8.
- The last 5 days of October are added to week 8. **To confirm with the group.**
- Scores: log-loss (main score, lower is better), macro-F1, balanced accuracy, confusion matrix.

## Baseline result
The baseline always guesses the most common choice (20% button). Its probabilities are the share of each choice in the training weeks.

| Score | Mean | Standard deviation |
|---|---:|---:|
| Log-loss | 1.1316 | 0.0043 |
| Macro-F1 | 0.1416 | 0.0003 |
| Balanced accuracy | 0.2000 | 0.0000 |

## For Phases 9 and 10
- Load the feature table and keep only `split == "train"`.
- `build_pipeline(model, numeric, categorical)` prepares the columns inside each fold.
- `evaluate_model(model, X, y, times)` returns the scores of each fold and the confusion matrix.
- `save_result(model_name, feature_set, scores)` adds the row to the shared table.