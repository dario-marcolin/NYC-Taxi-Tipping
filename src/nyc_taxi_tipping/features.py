"""Phase 5: build the model features.

Usage:
    uv run python -m nyc_taxi_tipping.features
"""

import numpy as np
import pandas as pd
from pandas.tseries.holiday import USFederalHolidayCalendar

from nyc_taxi_tipping.config import RAW_DIR, PROCESSED_DIR

AIRPORT_ZONES = [1, 132, 138]  # Newark, JFK, LaGuardia

CENSUS_COLS = [
    "median_household_income",
    "population_density",
    "median_age",
    "renter_share",
    "degree_share",
    "median_rent",
    "public_transport_share",
]

# Kept for the target, the time split and the Phase 7 join. NOT model inputs
# (PULocationID / DOLocationID are used only as dummies in feature set C).
ID_COLS = [
    "tpep_pickup_datetime", "month", "split",
    "PULocationID", "DOLocationID", "tip_pct", "tip_choice",
]


def time_features(df):
    t = df["tpep_pickup_datetime"]
    out = pd.DataFrame(index=df.index)

    out["hour"] = t.dt.hour
    out["hour_sin"] = np.sin(2 * np.pi * out["hour"] / 24)
    out["hour_cos"] = np.cos(2 * np.pi * out["hour"] / 24)
    out["day_of_week"] = t.dt.dayofweek  # 0 = Monday
    out["weekend"] = (out["day_of_week"] >= 5).astype(int)
    out["night"] = ((out["hour"] >= 22) | (out["hour"] < 6)).astype(int)

    holidays = USFederalHolidayCalendar().holidays(
        start=t.min().normalize(), end=t.max()
    )
    out["holiday"] = t.dt.normalize().isin(holidays).astype(int)

    # Working days only, 7:00-9:59 and 16:00-18:59
    peak = out["hour"].isin([7, 8, 9, 16, 17, 18])
    out["rush_hour"] = (
        peak & (out["weekend"] == 0) & (out["holiday"] == 0)
    ).astype(int)

    return out


def trip_and_price_features(df):
    out = pd.DataFrame(index=df.index)

    out["trip_distance"] = df["trip_distance"]
    out["duration_min"] = df["duration_min"]
    out["speed_mph"] = df["speed_mph"]
    out["fare_per_mile"] = df["fare_amount"] / df["trip_distance"]

    # Entered by the driver: missing or 0 is treated as 1 and flagged
    passengers = df["passenger_count"].where(df["passenger_count"] > 0)
    out["passenger_missing"] = passengers.isna().astype(int)
    out["passenger_count"] = passengers.fillna(1).astype(int)

    out["fare_amount"] = df["fare_amount"]
    out["tolls_paid"] = (df["tolls_amount"] > 0).astype(int)
    out["airport_fee"] = (df["Airport_fee"].fillna(0) > 0).astype(int)
    out["congestion_surcharge"] = df["congestion_surcharge"].fillna(0)
    out["round_fare"] = np.isclose(df["fare_amount"] % 1, 0).astype(int)

    out["vendor_id"] = df["VendorID"].astype(int)

    return out


def location_features(df, lookup):
    borough = lookup.set_index("LocationID")["Borough"]
    out = pd.DataFrame(index=df.index)

    out["pu_borough"] = df["PULocationID"].map(borough)
    out["do_borough"] = df["DOLocationID"].map(borough)
    out["airport_trip"] = (
        df["PULocationID"].isin(AIRPORT_ZONES)
        | df["DOLocationID"].isin(AIRPORT_ZONES)
    ).astype(int)
    out["manhattan_to_manhattan"] = (
        (out["pu_borough"] == "Manhattan")
        & (out["do_borough"] == "Manhattan")
    ).astype(int)

    return out


def census_features(df, zone_census):
    """Census variables of the pickup (pu_) and dropoff (do_) zones.

    Zones with under 500 residents or no census coverage get NaN and a flag.
    Impute inside the model Pipeline, so it is learned on training data only.
    """
    zones = zone_census.set_index("LocationID")
    low = zones["low_population"].astype(str).str.lower() == "true"
    missing = zones["missing_census"].astype(str).str.lower() == "true"
    no_residents = low | missing

    values = zones[CENSUS_COLS].mask(no_residents, axis=0)

    parts = []
    for prefix, col in [("pu", "PULocationID"), ("do", "DOLocationID")]:
        part = values.reindex(df[col]).add_prefix(f"{prefix}_")
        part.index = df.index
        part[f"{prefix}_no_residents"] = (
            df[col].map(no_residents).fillna(True).astype(int)
        )
        parts.append(part)

    return pd.concat(parts, axis=1)


def build_features(trips, zone_census, lookup):
    features = pd.concat(
        [
            trips[ID_COLS],
            time_features(trips),
            trip_and_price_features(trips),
            location_features(trips, lookup),
            census_features(trips, zone_census),
        ],
        axis=1,
    )

    # Only the census columns may be missing (flagged by *_no_residents)
    census = [f"{p}_{c}" for p in ("pu", "do") for c in CENSUS_COLS]
    bad = features.drop(columns=census).isna().sum()
    if bad.any():
        raise ValueError(f"Unexpected missing values:\n{bad[bad > 0]}")

    return features


def main():
    trips = pd.read_parquet(PROCESSED_DIR / "trips_clean.parquet")
    zone_census = pd.read_csv(PROCESSED_DIR / "zone_census.csv")
    lookup = pd.read_csv(RAW_DIR / "taxi_zone_lookup.csv")

    features = build_features(trips, zone_census, lookup)
    features.to_parquet(PROCESSED_DIR / "trips_features.parquet", index=False)

    missing = features.isna().mean().mul(100).round(2)
    print(f"Saved {len(features):,} trips, {features.shape[1]} columns")
    print("\nMissing values (% of trips):")
    print(missing[missing > 0].to_string())


if __name__ == "__main__":
    main()
