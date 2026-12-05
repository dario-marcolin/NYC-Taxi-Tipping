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
