# Phase 6: Exploratory Data Analysis

## Status
- **Done** (14 December 2026). Lead: Wahiba.

## Notebook
- **`notebooks/06_eda.ipynb`**.
- **Data**: `data/processed/trips_features.parquet`, **training trips only** (`split == "train"`: September + October 2024, **200,000 trips, 47 columns**). November is not used.
- **Figures**: `figures/06_*.png`.

## Figures produced
| File | What it shows |
|---|---|
| `06_tip_pct_hist.png` | Histogram of the tip % (0.5-point bins) |
| `06_tip_choice_bar.png` | Share of each `tip_choice` class |
| `06_tip_choice_by_vendor.png` | `tip_choice` by vendor |
| `06_heatmap_hour_day.png` | Average tip % by hour × day of week |
| `06_borough_airport.png` | Average tip % by pickup borough, and airport vs non-airport |
| `06_tip_vs_distance_fare.png` | Average tip % across 20 equal-size groups of distance and of fare |
| `06_maps_tip_income.png` | Maps: tip % by pickup zone, by dropoff zone, median household income |
| `06_correlations.png` | Correlation matrices: trip variables and census variables (pickup zone) |

## Main findings
- **Buttons dominate**: the tip % histogram has a huge spike at **20%**, smaller ones at **25%** and **30%**, and a mass at **0%**. Average tip: **17.7%** of the total before tip.
- **Smaller spikes at 10% and 15%**: people who type a custom amount seem to use round percentages (or round dollars). Worth one sentence in the report.
- **A bar just below 20%** (19.5–20% bin): consistent with vendor 1 rounding tips to 5 cents and vendor 2 excluding the airport fee from the base (Phase 2). Not a separate behaviour.
- **Tip choice shares**: no tip **4.2%**, 20% **54.4%**, 25% **8.1%**, 30% **3.0%**, custom **30.2%**. Same as Phase 3.
- **Vendor**: almost no difference after cleaning. No tip **4.2% for both vendors**; 20% at 52.8% (vendor 1) vs 54.9% (vendor 2); 25% at 9.4% vs 7.8%. **Confirms Phase 3**: the vendor gap of Phase 2 came from RatecodeID 99, not from the payment screen.
- **Time**: tip % varies only between about **15.5% and 19%**. Lowest **late at night (0–5h), especially weekend early mornings**; highest **weekday late mornings and early afternoons (10–15h)**. Isolated bright cells at night (e.g. Wednesday 3h) are small samples: noise.
- **Borough**: pickups are **90% Manhattan** (180,746) and **9% Queens** (18,594, mostly airports). Brooklyn has only 628, the Bronx 30, Newark 2, Staten Island 0. Averages: Brooklyn 18.1%, Manhattan 17.75%, Queens 17.1%, Bronx 14.0% (**30 trips: not reliable**).
- **Airport**: airport trips tip slightly less, about **17.2% vs 17.8%**.
- **Distance and fare**: tip % **falls on longer, more expensive trips**: about **18.6–18.8%** for the shortest and cheapest trips, **17.3%** around 3.5 miles / $20, flat up to ~10 miles, then **16.9%** for the longest (~18 miles, $70, mostly airport). Likely reason: a round-dollar tip is a big percentage of a small fare.
- **Maps**: pickup data covers mainly Manhattan and the airports; dropoffs cover much more of the city. **JFK** and **upper Manhattan** pickups are among the lowest tip %. **Midtown and lower Manhattan, and parts of north-west Brooklyn**, are among the highest, and they are also the **highest-income zones** on the income map. Suggestive, not proven: to test in the models.
- **Trip correlations**: distance, duration and fare move together (distance–fare **0.96**, duration–fare **0.90**, distance–duration **0.80**). Fare per mile is almost uncorrelated with everything (r ≈ 0). Congestion surcharge is negatively correlated with distance (**−0.32**): long airport and outer-borough trips often don't pay it.
- **Census correlations**: income, degree share and rent move together (income–degree **0.79**, income–rent **0.70**, degree–rent **0.67**). Median age and renter share are opposed (**−0.66**).

## Data notes
- **Missing census values**: **8.1% of pickups** and **3.7% of dropoffs**, mostly airport and park zones with no residents (flagged by `pu_no_residents` / `do_no_residents`). Left out of census charts and maps.
- **Small zones**: on the maps, zones with fewer than **50 trips** are grey (average too noisy). This hides most of the outer boroughs on the pickup map.
- **Card payments only**: all results describe card payers; cash tips are not recorded.
- **Small effects**: most differences between groups are **1–3 percentage points** around a 17.7% average. The buttons explain most of the variation; the models should be judged with that in mind.

## Issues met
- **VS Code did not find the `.venv` kernel**: the folder was in Restricted Mode. Fixed by trusting the folder and selecting `.venv\Scripts\python.exe` by hand.
- **Correlation figure**: the y-labels of the census matrix overlap the trip matrix. To fix before the report (wider figure or more space between the two panels).

## For the next phases
- **Phase 7 (activity PCA)**: the maps and the night/day pattern suggest that **what a zone is used for** (offices, nightlife, airports) matters. This supports building the activity profile.
- **Models**: distance, duration and fare are very correlated, and so are income, rent and degree share. **Elastic Net** (L2 part) handles this; for interpretation, avoid reading their coefficients one by one.
- **Vendor**: no longer a central variable. Keep it as a control, but the story should focus on **context**: time, location, trip length.
- **Target**: with 54% at 20% and 30% custom, classes are **imbalanced** (30% button: 3%). Use class-balanced metrics (e.g. macro F1) in Phase 8.

## Done when
- Each figure has a comment in the notebook.
- The findings above are shared with the group.
