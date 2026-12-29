# Phase 9: Linear models

## Status
- **Done** (27 December 2026). Lead: Hiba.

## Files
- **Notebook**: `notebooks/09_linear_models.ipynb`.
- **Scores**: `report/results_table.csv`.
- **Coefficients**: `report/coefficients_logistic_D.csv`.
- **New package**: `statsmodels`.
- **Needs** `trips_features_activity.parquet` (Phase 7, branch `dario-phase7`).

## Log-loss (lower is better, baseline 1.1316)

| Set | Plain logistic | Elastic Net |
|---|---:|---:|
| A: time, trip, price | 1.1268 | 1.1279 |
| B: A + vendor | 1.1265 | 1.1277 |
| C: B + zone dummies | 1.1229 | 1.1275 (1.1211 with its own penalty) |
| D: B + location, census, activity | **1.1208** | 1.1229 |

The standard deviation across weeks is about 0.004.

## Findings
- Best linear model: plain logistic on set D. It is the benchmark for Phase 10.
- All gains over the baseline are small: tip choices are hard to predict.
- The vendor adds almost nothing (B vs A).
- Set D does as well as the ~520 zone dummies of set C, with far fewer columns.
- The penalty does not improve sets A, B and D. It helps a little on set C.
- Chosen Elastic Net: alpha 245, l1_ratio 0.9. It keeps 40 of 57 columns on set D.
- No tip is more likely on weekends (vs Monday) and for trips ending in Queens (vs Manhattan).
- A tip is more likely for trips ending in areas with more graduates.

## Limits
- The penalty was tuned on set D and reused for A, B and C. Set C also has a short search of its own.
- The plain model on set C did not converge (300 iterations).
- `fare_per_mile` and `airport_fee` are left out, as the variable dictionary suggests for the plain model.
- Results show associations, not causes, and describe areas, not passengers.