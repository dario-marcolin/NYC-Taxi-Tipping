# NYC Taxi Tipping

## Data

The data files are not on GitHub (too big). To download them into `data/raw/`:

```bash
uv sync
uv run python -m nyc_taxi_tipping.download_data
```

Download date: 5 December 2026. Exact URLs, dates and checksums of every file are written in `data/raw/manifest.json`.

### Sources

All files come from the [NYC TLC Trip Record Data page](https://www.nyc.gov/site/tlc/about/tlc-trip-record-data.page).

| File | What it is | Size |
|---|---|---|
| `yellow_tripdata_2024-09.parquet` | Yellow taxi trips, September 2024 (training) | 3,633,030 trips |
| `yellow_tripdata_2024-10.parquet` | Yellow taxi trips, October 2024 (training) | 3,833,771 trips |
| `yellow_tripdata_2024-11.parquet` | Yellow taxi trips, November 2024 (test) | 3,646,369 trips |
| `taxi_zone_lookup.csv` | Zone number → borough, zone name, service zone | 265 rows |
| `taxi_zones.zip` (unzipped in `taxi_zones/`) | Map (shapefile) of the taxi zones | 263 polygons |
| `data_dictionary_trip_records_yellow.pdf` | Official description of every trip column | |

We use 2024 because congestion pricing (from 5 January 2025) changes trip prices.

### Trip columns

| Column | Meaning |
|---|---|
| `VendorID` | Company providing the payment terminal (1 = Creative Mobile Technologies, 2 = Curb Mobility, 6 = Myle, 7 = Helix) |
| `tpep_pickup_datetime` | Start of the trip |
| `tpep_dropoff_datetime` | End of the trip |
| `passenger_count` | Number of passengers (entered by the driver) |
| `trip_distance` | Distance in miles |
| `RatecodeID` | Rate: 1 standard, 2 JFK, 3 Newark, 4 Nassau/Westchester, 5 negotiated, 6 group ride, 99 unknown |
| `store_and_fwd_flag` | Y if the trip was stored in the vehicle before being sent |
| `PULocationID` | Pickup taxi zone (see `taxi_zone_lookup.csv`) |
| `DOLocationID` | Dropoff taxi zone |
| `payment_type` | 0 flex fare, 1 credit card, 2 cash, 3 no charge, 4 dispute, 5 unknown, 6 voided |
| `fare_amount` | Meter fare ($) |
| `extra` | Rush hour and overnight surcharges ($) |
| `mta_tax` | MTA tax ($) |
| `tip_amount` | Tip ($), recorded only for card payments |
| `tolls_amount` | Tolls ($) |
| `improvement_surcharge` | Improvement surcharge ($) |
| `total_amount` | Total charged, **tip included** (never use as a model input) |
| `congestion_surcharge` | NYS congestion surcharge ($) |
| `Airport_fee` | Fee for pickups at LaGuardia and JFK ($) |

### Zone lookup columns

| Column | Meaning |
|---|---|
| `LocationID` | Zone number (1-265), matches `PULocationID` / `DOLocationID` |
| `Borough` | Borough (Manhattan, Brooklyn, ...) |
| `Zone` | Zone name |
| `service_zone` | Yellow Zone, Boro Zone, Airports, EWR |

Zones 264 and 265 mean "unknown" and have no polygon in the map.

## Features (Phase 5)
```bash
uv run python -m nyc_taxi_tipping.features
```
Needs `trips_clean.parquet` and `zone_census.csv`. Writes `data/processed/trips_features.parquet`.

| Group | Columns |
|---|---|
| Not inputs (target, split, joins) | `tpep_pickup_datetime`, `month`, `split`, `PULocationID`, `DOLocationID`, `tip_pct`, `tip_choice` |
| Time (from pickup time) | `hour`, `hour_sin`, `hour_cos`, `day_of_week`, `weekend`, `night` (22h-6h), `holiday` (US federal), `rush_hour` (working days 7-10h and 16-19h) |
| Trip | `trip_distance`, `duration_min`, `speed_mph`, `fare_per_mile`, `passenger_count`, `passenger_missing` |
| Price | `fare_amount`, `tolls_paid`, `airport_fee`, `congestion_surcharge`, `round_fare` (whole dollars) |
| Payment screen | `vendor_id` |
| Location | `pu_borough`, `do_borough`, `airport_trip`, `manhattan_to_manhattan` |
| Census (`pu_` and `do_`) | `median_household_income`, `population_density`, `median_age`, `renter_share`, `degree_share`, `median_rent`, `public_transport_share`, `no_residents` |

Census values are left empty for zones with under 500 residents or no census coverage
(`no_residents = 1`); a few other zones may lack an estimate. Impute inside the model Pipeline.
`PULocationID` and `DOLocationID` are inputs only as dummies in feature set C.
