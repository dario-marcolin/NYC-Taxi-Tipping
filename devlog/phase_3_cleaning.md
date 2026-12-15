# Phase 3: Data Cleaning

## Status
- **Done** (7 December 2026). Lead: Linh.

## Script
- **`src/nyc_taxi_tipping/clean.py`**.
- **Run**: `uv run python -m nyc_taxi_tipping.clean`.
- **Notebook**: `notebooks/03_cleaning_check.ipynb`.
- **Diagnostic script**: `src/nyc_taxi_tipping/check_vendor.py`.

## Cleaning filters
- Card payments only (`payment_type == 1`).
- Normal rate codes (1, 2, 3).
- Positive fare and trip distance.
- Trip duration greater than 0 and at most 180 minutes.
- Average speed at most 80 mph.
- Supported vendors (1 and 2).
- Positive tip calculation bases.
- Non-negative tip amounts.
- Tip percentage at most 100%.
- Valid pickup and dropoff zones (1–263).
- Pickup month must match the source file.

All filters are applied sequentially. The number and percentage of removed trips are recorded for each filter and month.

## Cleaning results

| Month | Raw trips | Clean trips | Retention |
|---|---:|---:|---:|
| September | 3,633,030 | 2,507,513 | 69.02% |
| October | 3,833,771 | 2,746,376 | 71.64% |
| November | 3,646,369 | 2,618,410 | 71.81% |
| Total | 11,113,170 | 7,872,299 | 70.84% |

## Sampling
- Random sample of 100,000 cleaned trips per month, without replacement.
- **SEED = 42**, imported from `config.py`.
- Reproducibility confirmed.
- September and October: 200,000 training observations.
- November: 100,000 test observations.

## Target variable
- `tip_pct`: tip amount divided by the total amount before the tip (0.20 corresponds to 20%).
- `screen_base` and `classify_tips` transferred from Phase 2.
- Vendor-specific rounding and airport fee rules preserved.
- Five mutually exclusive classes: `no_tip`, `btn_20`, `btn_25`, `btn_30`, `custom`.
- Overlapping button classifications are resolved by selecting the closest matching button.
- Zero tips are always classified as `no_tip`.

## Target distribution (training data)
- No tip: 4.2%.
- 20%: 54.4%.
- 25%: 8.1%.
- 30%: 3.0%.
- Custom: 30.2%.

Approximately 65.5% of training trips match a default tip button.

## Vendor effect: additional finding
The vendor difference observed in Phase 2 largely disappears after cleaning.

September results:

| Cleaning stage | Vendor 1 (no tip) | Vendor 2 (no tip) |
|---|---:|---:|
| Before cleaning | 10.54% | 4.64% |
| After rate code filter | 4.75% | 4.43% |
| After all original cleaning filters | 4.52% | 4.40% |

- Vendor 1 has 37,265 trips with `RatecodeID == 99`, of which 37,261 have zero recorded tips (99.99%).
- The rate code filter explains most of the original vendor difference.
- Within regular rate codes, both vendors have similar no-tip shares.
- The original difference should not be interpreted as a causal effect of the payment screen.
- The cleaning rules remain unchanged.

## Issues met
- Three sampled trips had pickup timestamps outside their source month.
- Added a pickup-month filter before sampling, removing 110 trips across the three months.
- The filter prevents November pickups from entering the training sample.
- All 18 sanity checks pass after the correction.

## Output files
- `data/processed/trips_clean.parquet`: 300,000 observations, 25 columns.
- `data/processed/cleaning_stats.csv`: filter-level cleaning statistics.
- `figures/03_cleaning_by_month.png`.
- `figures/03_tip_choice_distribution.png`.
- `figures/03_tip_choice_by_vendor.png`.

## Data leakage
- November is processed using the fixed cleaning and classification rules but excluded from exploratory target analysis and model development.
- `tip_amount`, `tip_pct` and `total_amount` must not be used as model predictors.

## Done when
- All three months processed successfully.
- Exactly 100,000 observations per month.
- No missing values in the final dataset.
- All observations assigned a valid target class.
- All 18 sanity checks passed.
- Cleaning statistics and figures generated.