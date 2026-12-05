# Phase 1: Download the trip data

## Status
- **Done** (5 December 2026). Lead: Dario.

## Script
- **`src/nyc_taxi_tipping/download_data.py`**.
- **Run**: `uv run python -m nyc_taxi_tipping.download_data`.
- **Force a new download**: add **`--force`**. Use it if a run is interrupted, so the manifest is complete.

## Files downloaded to data/raw/
- **Trip records**: `yellow_tripdata_2024-09/10/11.parquet` (about 60 MB each).
- **Zone lookup**: `taxi_zone_lookup.csv` (zone number, name, borough).
- **Zone map**: `taxi_zones.zip`, a **shapefile** with the polygon of every zone, extracted to `data/raw/taxi_zones/`.
- **Data dictionary**: PDF with the meaning of every column.
- **`manifest.json`**: URL, download date, size and **SHA-256** of every file.

## How the script works
- **Config**: months and server URL come from `config.py`.
- **Idempotent**: skips files already present.
- **Safe**: writes to a `.part` file and renames it only when complete.
- **Retries**: up to 3 attempts on network errors.

## What the data look like
- **September 2024**: about **3.6 million trips**, of which **2.6 million paid by card**.
- **Vendors**: **1 = Creative Mobile Technologies (CMT)**, **2 = Curb Mobility** (formerly VeriFone). Vendor 6 has about 100 trips and no card trips.
- **Card trips** (`payment_type == 1`) are the only ones where the **tip is recorded**.
- **Column name**: the airport fee column is **`Airport_fee`** (capital A).

## Why these months
- **2024, not 2025**: congestion pricing started on 5 January 2025 and changes many prices.
- **Three months**: September and October to train, **November kept for the final test** and never used before.
