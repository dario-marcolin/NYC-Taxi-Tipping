# Phase 7: Dimension reduction on the zone activity profile

## Status
- **Done for steps A-C** (16 December 2026). Lead: Dario.
- Step D (k-means on the scores, optional) not done.
- Component names are proposed (see below) and still to be confirmed by the group.

## Script
- **`src/nyc_taxi_tipping/zone_activity.py`**.
- **Run**: `uv run python -m nyc_taxi_tipping.zone_activity`.
- **Notebook**: `notebooks/07_activity_pca.ipynb` (EDA, PCA charts, checks). The notebook imports the functions of the script and does not write any data file.

## Dependencies
- `scikit-learn` (added in this phase, used for the PCA; also needed in Phases 9-10).

## How to get the data (run order)

The final table for the models needs **all** these steps, in this order:

```
uv run python -m nyc_taxi_tipping.clean          # Phase 3 -> trips_clean.parquet
uv run python -m nyc_taxi_tipping.census         # Phase 4 -> zone_census.csv (needs CENSUS_API_KEY)
uv run python -m nyc_taxi_tipping.features       # Phase 5 -> trips_features.parquet
uv run python -m nyc_taxi_tipping.zone_activity  # Phase 7 -> profile, scores, trips_features_activity.parquet
```

Then run `notebooks/07_activity_pca.ipynb` (Run All) to update the figures.

- `zone_activity.py` reads the **raw** trip files for steps A-B, so the profile and the scores do not depend on Phases 3-5.
- The joined table (step C) is written **only if `trips_features.parquet` already exists**. Otherwise the script prints a warning: run `features.py`, then `zone_activity.py` again.
- If Phase 3, 4 or 5 changes, run `features.py` and then **`zone_activity.py` again**, otherwise `trips_features_activity.parquet` is out of date.

## When the PCA is changed

All PCA settings are constants at the top of `zone_activity.py`:

| Constant | Current value | Meaning |
|---|---|---|
| `MIN_TRIPS` | 1000 | Zones with fewer pickups are left out of the PCA and get score 0 |
| `N_COMPONENTS` | 3 | Components kept |
| `COMPONENT_NAMES` | `nightlife`, `home_vs_work`, `late_night` | Used in the column names (`PC1_nightlife`, ...) |
| `SIGN_ANCHORS` | zones 255 (+), 161 (−), 80 (+) | Reference zone and expected sign of each component |

After changing any of them:
1. Run `uv run python -m nyc_taxi_tipping.zone_activity` (rebuilds profile, scores **and** the joined table).
2. Run the notebook 07 again.
3. **Check that the names are still true**: look at the component curves (2.4) and the extreme zones (2.5). A new threshold can change the components, and the names were chosen for the current results.
4. If `N_COMPONENTS` changes, `COMPONENT_NAMES` and `SIGN_ANCHORS` must have the same length (extra components are called just `PC4`, `PC5`, ...).
5. Run the Phase 9-10 notebooks again: the score columns they use may have changed.

## Input data
- `yellow_tripdata_2024-09.parquet` and `yellow_tripdata_2024-10.parquet` (training months only, **never November**).
- Only two columns: `PULocationID` and `tpep_pickup_datetime`. All payment types, cash included: the tip is not used (no target leakage).
- 7,442,531 pickups kept after removing unknown zones (264, 265) and pickups outside the month of the file.

## Step A: activity profile
- `hour_of_week` = day of week × 24 + hour (0 = Monday 0h, 167 = Sunday 23h).
- Pickups counted per zone and hour of week (`pd.crosstab`), completed to 263 zones × 168 hours.
- Each row divided by its total: the share of the zone's pickups in each hour (each row sums to 1). Shares, not counts, so that the PCA describes **when** a zone is used, not how big it is.
- `n_trips` and the flag `low_activity` (fewer than `MIN_TRIPS` pickups) added.
- Activity is very concentrated: 40 zones hold ~90% of the pickups; median zone: 948 pickups.

## Step B: PCA
- `sklearn.decomposition.PCA` on the zones with enough trips. Columns centred, **not standardised**: all columns are shares in the same unit, and standardising would inflate the noisy night hours.
- Low-activity zones get score 0 (= profile of the average zone).

### Choice of the threshold
A zone with n trips has hour shares with sampling variance ≈ p(1 − p) / n: with few trips the profile is mostly noise. Expected noise as a share of the total variance:

| `MIN_TRIPS` | Zones in PCA | Trips in excluded zones | Noise | First 3 PCs | First 5 PCs |
|---:|---:|---:|---:|---:|---:|
| 100 (plan) | 224 | 0.02% | 29.2% | 44.0% | 52.3% |
| 500 | 172 | 0.24% | 14.9% | 57.8% | 67.9% |
| **1000** | **129** | **0.65%** | **7.5%** | **64.6%** | 77.0% |
| 3000 | 85 | 1.75% | 3.1% | 79.1% | 87.2% |

1000 chosen: noise drops to 7.5% while the excluded zones hold less than 1% of the trips.

### Choice of the number of components
Stability test: PCA run on September only and on October only (same zones), curves compared with |cosine| (1 = same curve).

| Component | `MIN_TRIPS` = 100 | `MIN_TRIPS` = 1000 |
|---|---:|---:|
| PC1 | 0.97 | 0.98 |
| PC2 | 0.94 | 0.96 |
| PC3 | 0.48 | 0.93 |
| PC4 | 0.31 | 0.82 |
| PC5 | 0.33 | 0.78 |
| PC6 | 0.55 | 0.53 |

3 components kept: stable (> 0.9) and interpretable. The scree plot has no clear elbow, so stability and interpretability decide.

### Components (proposed names)

| Column | Variance | Curve | Highest zones | Lowest zones |
|---|---:|---|---|---|
| `PC1_nightlife` | 34.9% | Peaks on Friday and Saturday night | Williamsburg, Bushwick, Lower East Side (55-70% of pickups at night) | Residential south Brooklyn |
| `PC2_home_vs_work` | 21.7% | + weekday mornings, − weekday 17-21h | Residential Brooklyn and Bronx (leaving home) | Midtown, Financial District, WTC, airports (leaving work) |
| `PC3_late_night` | 8.0% | + 2-4h on weekend nights, − around midnight | Bushwick, Maspeth (late parties) | Flushing Meadows (events), Park Slope |

- The sign of a PCA component is arbitrary: `align_signs()` flips each component so that its reference zone in `SIGN_ANCHORS` has the expected sign. This keeps the names true if the data change.
- The score maps show compact geographic blocks, although the PCA knows nothing about geography: a further sign that the components describe real uses of the city.

## Step C: scores back to the trips
- `add_activity_scores(trips, scores)` joins the scores twice: on `PULocationID` (`pu_`) and on `DOLocationID` (`do_`). 6 new columns, e.g. `pu_PC1_nightlife`, `do_PC1_nightlife`.
- Stops with an error if a trip has a zone without a score.
- Written to `trips_features_activity.parquet` (Phase 5 features + scores). `features.py` is not changed.
- Trips with a low-activity zone (score 0): 0.04% of pickups, 0.97% of dropoffs.

## Output files
- `data/processed/zone_activity_profile.csv`: 263 zones × (`LocationID`, `n_trips`, `low_activity`, `how_000` ... `how_167`).
- `data/processed/zone_activity_filter_stats.csv`: pickups removed by each filter, per month.
- `data/processed/zone_activity_scores.csv`: 263 zones × (`LocationID`, `low_activity`, 3 scores).
- `data/processed/trips_features_activity.parquet`: 300,000 trips × 53 columns, the table for the models.
- `data/processed/trips_features_activity_sample.csv`: first 1,000 trips, to look at the columns.
- `figures/07_*.png`: pickups per zone (histogram and map), key-zone profiles and heatmaps, hour correlation, scree plot, component curves, score maps.

## Validation
- Every profile row of the kept zones sums to 1; 168 hour columns; unique zones.
- Our own eigendecomposition of the covariance matrix (`np.linalg.eigh`) gives the same eigenvalues and directions as sklearn, and λ = s² / (n − 1) holds (notebook, section 3).
- Join: 300,000 rows, no missing values in the score columns.
- Reconstruction of Midtown's profile from its 3 scores explains ~83% of its deviation from the average profile (notebook, 2.7).

## Notes for the models (Phase 9)
- The scores are small numbers (around ±0.05): standardise them in the pipeline.
- `PC2_home_vs_work` is strongly correlated with the census at zone level (−0.61 with income, −0.65 with degree share, +0.54 with public transport). `PC1_nightlife` and `PC3_late_night` are nearly independent of the census (|r| < 0.25).
- Exploratory check on the training months (not used for any choice): the zero-tip share goes from ~4% to 9.6% across quintiles of `pu_PC2_home_vs_work`, and the effect remains within the same hour of the week; `PC1_nightlife` adds nothing once the hour of the trip is known. Usefulness is decided in Phase 9 by comparing feature sets (C: zone dummies vs D: scores) under the same weekly CV.

## Issues met
- With the threshold of the plan (100 trips) about 29% of the variance was noise and only PC1-PC2 were stable. Raised to 1000.
- The sign of the components can flip between runs. Fixed with reference zones (`SIGN_ANCHORS`).
- A formatted table in the notebook (`.style`) needed `jinja2`. Replaced with plain pandas output, so `jinja2` is not needed.
- The Census API key must be activated from the confirmation email before use, otherwise `census.py` fails with "Invalid Key".

## Limitations
- The profile describes pickups only (when people **leave** a zone): office zones show up through their evening peak, not the morning one.
- Low-activity zones (half of the zones, mostly outer boroughs with few yellow taxis) are treated as the average zone.
- PCA is linear: reconstructed profiles can have small negative shares at night.
- Scores describe the zone, not the single trip or passenger.
- The names of the components are interpretations, to be presented as such.

## Done when
- Every kept component has a curve and a name: done (names to confirm with the group).
- Scores joined to the trips: done (`trips_features_activity.parquet`).
