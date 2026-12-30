"""Feature sets A-D, shared by every model (Phases 9, 10 and 11).

The lists are the same as in notebooks/09_linear_models.ipynb. They live
here so that the neural network (Phase 10) and the final test (Phase 11)
use exactly the same columns as the linear models: copying lists from
notebook to notebook is how two models end up compared on different data.

Usage:
    from nyc_taxi_tipping.feature_sets import FEATURE_SETS, load_model_table
    numbers, categories = FEATURE_SETS["D"]
"""

import pandas as pd

from nyc_taxi_tipping.config import PROCESSED_DIR

# Set A: time + trip + price
NUMBERS_A = [
    "hour_sin", "hour_cos", "night", "rush_hour", "holiday",
    "trip_distance", "duration_min", "speed_mph",
    "passenger_count", "passenger_missing",
    "fare_amount", "tolls_paid", "round_fare",
]
CATEGORIES_A = ["day_of_week"]

# Set B: A + payment screen company
NUMBERS_B = NUMBERS_A
CATEGORIES_B = CATEGORIES_A + ["vendor_id"]

# Set C: B + one column per pickup zone and per dropoff zone (~520 columns)
NUMBERS_C = NUMBERS_B
CATEGORIES_C = CATEGORIES_B + ["PULocationID", "DOLocationID"]

# Set D: B + location, census and activity scores of both zones
CENSUS = [
    "median_household_income", "population_density", "median_age", "renter_share",
    "degree_share", "median_rent", "public_transport_share", "no_residents",
]
ACTIVITY = ["PC1_nightlife", "PC2_home_vs_work", "PC3_late_night"]
ZONE_NUMBERS = [f"{side}_{name}" for side in ["pu", "do"] for name in CENSUS + ACTIVITY]

NUMBERS_D = NUMBERS_B + ["airport_trip", "manhattan_to_manhattan"] + ZONE_NUMBERS
CATEGORIES_D = CATEGORIES_B + ["pu_borough", "do_borough"]

FEATURE_SETS = {
    "A": (NUMBERS_A, CATEGORIES_A),
    "B": (NUMBERS_B, CATEGORIES_B),
    "C": (NUMBERS_C, CATEGORIES_C),
    "D": (NUMBERS_D, CATEGORIES_D),
}

# Blocks of columns, for the permutation importance of Phase 11
BLOCKS = {
    "time": ["hour_sin", "hour_cos", "night", "rush_hour", "holiday", "day_of_week"],
    "trip": ["trip_distance", "duration_min", "speed_mph", "passenger_count", "passenger_missing"],
    "price": ["fare_amount", "tolls_paid", "round_fare"],
    "vendor": ["vendor_id"],
    "neighbourhood": ["airport_trip", "manhattan_to_manhattan", "pu_borough", "do_borough"]
    + ZONE_NUMBERS,
}

CHOICES = ["no_tip", "btn_20", "btn_25", "btn_30", "custom"]


def load_model_table(split="train"):
    """Trips with all features (Phase 5) and activity scores (Phase 7).

    Sorted by pickup time: the weekly folds of Phase 8 and the time-ordered
    early stopping of Phase 10 both rely on this order.
    """
    trips = pd.read_parquet(PROCESSED_DIR / "trips_features_activity.parquet")
    trips = trips[trips["split"] == split]
    return trips.sort_values("tpep_pickup_datetime").reset_index(drop=True)
