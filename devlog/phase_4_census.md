# Phase 4: Add Neighbourhood Data from the Census

## Status
- **Done** (7 December 2026). Lead: Linh.

## Script
- **`src/nyc_taxi_tipping/census.py`**.
- **Run**: `uv run python -m nyc_taxi_tipping.census`.
- **Notebook**: `notebooks/04_census_check.ipynb`.

## Dependencies
- `census`
- `pygris`
- `geopandas`

Dependencies are managed through `uv` and recorded in `pyproject.toml` and `uv.lock`.

A Census API key is required and must be provided through the environment variable `CENSUS_API_KEY`. The key is not stored in the repository.

## Data source
- American Community Survey (ACS), 2019–2023, 5-Year Estimates.
- Census tract level.
- New York State (FIPS 36).
- All five NYC counties: Bronx (005), Kings (047), New York (061), Queens (081), Richmond (085).
- 2,327 census tracts and 8,516,202 residents in the original ACS data.
- 13 ACS variables downloaded.
- Negative Census placeholder values converted to missing values.

## Census features

| Feature | Definition |
|---|---|
| `median_household_income` | Population-weighted average of tract median household incomes |
| `population_density` | Estimated residents per km² of estimated land area |
| `median_age` | Population-weighted average of tract median ages |
| `renter_share` | Renter-occupied units / occupied housing units |
| `degree_share` | Population with a bachelor's degree or higher / population aged 25+ |
| `median_rent` | Population-weighted average of tract median gross rents |
| `public_transport_share` | Public transport commuters / total workers |

All share variables are stored as fractions between 0 and 1.

## Spatial aggregation
- Census tract geometries downloaded using `pygris`.
- ACS estimates merged with geometries using the unique 11-character GEOID.
- Census tracts and taxi zones projected to EPSG:26918.
- Spatial intersection calculated using `geopandas.overlay()`.
- Intersection weights calculated as intersection area divided by original tract area.
- Population and land area allocated using intersection weights.
- Income, age and rent aggregated using allocated population weights, excluding missing values.
- Share variables calculated from area-weighted numerator and denominator counts.

## Geometry comparison

The original TIGER/Line geometries resulted in incomplete population allocation, particularly in coastal census tracts.

Two approaches were compared:

| Metric | TIGER/Line | Cartographic Boundaries |
|---|---:|---:|
| Census tract geometries | 2,327 | 2,324 |
| Intersection pieces | 5,219 | 5,190 |
| Matched taxi zones | 262 | 262 |
| Allocated population | 8,080,887 | 8,210,141 |
| Population coverage | 94.89% | 96.41% |
| Tracts with combined weights above 1 | 0 | 0 |

Cartographic Boundaries (`cb=True`) were selected because they reduce the coastal water-area problem and improve population coverage across all five boroughs.

The three omitted census tracts have zero population.

## Final population coverage

| Borough | Coverage |
|---|---:|
| Bronx | 98.38% |
| Brooklyn | 99.53% |
| Manhattan | 86.00% |
| Queens | 98.25% |
| Staten Island | 99.59% |
| Overall | 96.41% |

## Low-population and missing census zones
- All 263 taxi zones are retained.
- 22 zones have fewer than 500 estimated residents and are flagged as `low_population`.
- 240 zones have at least 500 estimated residents.
- Newark Airport (LocationID 1) is outside the NYC Census study area and is flagged as `missing_census`.
- Its census features and low-population status remain missing.
- LocationIDs 103, 104 and 105 have zero allocated population and missing socioeconomic estimates.
- Missing values are not imputed during this phase.

## Validation
- Final dataset: 263 rows and 14 columns.
- Unique LocationIDs covering the complete range from 1 to 263.
- All 16 sanity checks passed.
- Share variables within the valid range.
- No negative population or socioeconomic estimates.
- All pickup and dropoff LocationIDs from the 300,000 cleaned trips are present in the census lookup table.

## Output files
- `data/processed/zone_census.csv`
- `figures/04_income_map.png`
- `figures/04_low_population_map.png`

## Issues met
- Local `census.py` initially shadowed the installed `census` library. Resolved by moving the script into the project package.
- Census placeholder values required conversion to missing values.
- TIGER/Line geometries included substantial water areas, resulting in lower population coverage.
- Cartographic Boundaries improved overall coverage from 94.89% to 96.41%.
- Newark Airport is outside the NYC Census study area.

## Limitations
- Area-weighted interpolation assumes a uniform distribution of residents and other counts within each census tract.
- Estimated land area is also approximated through area weighting.
- Population allocation is incomplete, especially in Manhattan.
- Weighted tract medians are approximations, not true taxi-zone medians.
- Socioeconomic features describe neighbourhood characteristics rather than individual taxi passengers.
- Higher population coverage does not necessarily imply more accurate estimates for every taxi zone.
- ACS estimates cover 2019–2023, while taxi trips were recorded in 2024.

## Done when
- All five NYC counties downloaded successfully.
- Census statistics and geometries merged.
- Spatial aggregation completed.
- All seven socioeconomic features constructed.
- Low-population and missing census flags created.
- All 263 taxi zones retained.
- All sanity checks passed.
- Compatibility with Phase 3 confirmed.
- Census dataset and maps generated.