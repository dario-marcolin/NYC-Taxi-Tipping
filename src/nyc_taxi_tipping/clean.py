"""Phase 3: Data cleaning and target variable construction."""

import numpy as np
import pandas as pd

from nyc_taxi_tipping.config import (
    RAW_DIR,
    PROCESSED_DIR,
    MONTHS,
    SEED,
)

BUTTONS = [0.20, 0.25, 0.30]
SAMPLE_SIZE = 100_000


def simple_base(card):
    """Everything paid before the tip, tolls included."""
    return card["total_amount"] - card["tip_amount"]


def screen_base(card):
    """Vendor 2 excludes the airport fee from the tip base."""
    is_v2 = card["VendorID"] == 2
    airport_fee = card["Airport_fee"].fillna(0)

    return simple_base(card) - airport_fee * is_v2


def classify_tips(card, base, round5_vendor1=True):
    """Identify matching tip categories."""

    tip = card["tip_amount"]
    is_v1 = card["VendorID"] == 1

    cats = pd.DataFrame(
        {"no_tip": tip == 0},
        index=card.index,
    )

    for button in BUTTONS:
        exact = button * base
        match = (tip - exact).abs() <= 0.011

        if round5_vendor1:
            lower = np.floor(exact * 20 + 1e-9) / 20
            upper = lower + 0.05

            match_v1 = (
                match
                | ((tip - lower).abs() <= 0.011)
                | ((tip - upper).abs() <= 0.011)
            )

            match = match_v1.where(is_v1, match)

        cats[f"btn_{int(button * 100)}"] = match

    cats["custom"] = ~cats.any(axis=1)

    return cats

def apply_filter(df, condition, name, stats):
    """Apply a filter and record the number of removed trips."""

    before = len(df)
    df = df.loc[condition.fillna(False)].copy()
    after = len(df)

    stats.append({
        "filter": name,
        "before": before,
        "removed": before - after,
        "remaining": after,
        "removed_pct": 100 * (before - after) / before if before else 0,
    })

    return df


def clean_trips(df):
    """Apply the cleaning filters to one month of trip data."""

    stats = []

    # 1. Card payments only
    df = apply_filter(
        df, df["payment_type"] == 1,
        "card_payments", stats
    )

    # 2. Normal rate codes
    df = apply_filter(
        df, df["RatecodeID"].isin([1, 2, 3]),
        "normal_rate_codes", stats
    )

    # 3. Positive fare
    df = apply_filter(
        df, df["fare_amount"] > 0,
        "valid_fare", stats
    )

    # 4. Positive trip distance
    df = apply_filter(
        df, df["trip_distance"] > 0,
        "valid_distance", stats
    )

    # 5. Trip duration in minutes
    df["duration_min"] = (
        df["tpep_dropoff_datetime"]
        - df["tpep_pickup_datetime"]
    ).dt.total_seconds() / 60

    df = apply_filter(
        df, df["duration_min"] > 0,
        "positive_duration", stats
    )

    df = apply_filter(
        df, df["duration_min"] <= 180,
        "maximum_duration", stats
    )

    # 6. Average speed in miles per hour
    df["speed_mph"] = (
        df["trip_distance"] / (df["duration_min"] / 60)
    )

    df = apply_filter(
        df, df["speed_mph"] <= 80,
        "maximum_speed", stats
    )

    # 7. Supported vendors
    df = apply_filter(
        df, df["VendorID"].isin([1, 2]),
        "valid_vendor", stats
    )

    # 8. Valid tip bases
    df = apply_filter(
        df, (simple_base(df) > 0) & (screen_base(df) > 0),
        "valid_tip_base", stats
    )

    # 9. Non-negative tips
    df = apply_filter(
        df, df["tip_amount"] >= 0,
        "non_negative_tip", stats
    )

    # 10. Tip percentage (100% = 1.0)
    df["tip_pct"] = df["tip_amount"] / simple_base(df)

    df = apply_filter(
        df, df["tip_pct"] <= 1.0,
        "maximum_tip_percentage", stats
    )

    # 11. Known pickup and dropoff zones
    df = apply_filter(
        df,
        df["PULocationID"].isin(range(1, 264))
        & df["DOLocationID"].isin(range(1, 264)),
        "known_zones", stats
    )

    return df, pd.DataFrame(stats)

def sample_trips(df):
    """Randomly sample 100,000 cleaned trips per month."""

    if len(df) < SAMPLE_SIZE:
        raise ValueError(
            f"Not enough trips: {len(df)} available, "
            f"{SAMPLE_SIZE} required."
        )

    return df.sample(
        n=SAMPLE_SIZE,
        random_state=SEED,
        replace=False,
    ).reset_index(drop=True)

def add_tip_choice(df):
    """Assign exactly one tip choice to every trip."""

    df = df.copy()

    base = screen_base(df)
    cats = classify_tips(df, base)

    # Default assignment
    df["tip_choice"] = cats.idxmax(axis=1)

    # Resolve overlapping button classifications
    button_cols = ["btn_20", "btn_25", "btn_30"]
    overlap = (
        (cats[button_cols].sum(axis=1) > 1)
        & ~cats["no_tip"]
    )

    if overlap.any():
        distances = pd.DataFrame({
            f"btn_{int(button * 100)}":
                (df["tip_amount"] - button * base).abs()
            for button in BUTTONS
        })

        # Only consider buttons matching the classification rule
        distances = distances.where(cats[button_cols], np.inf)

        df.loc[overlap, "tip_choice"] = (
            distances.loc[overlap].idxmin(axis=1)
        )

    # Zero tips always belong to no_tip
    df.loc[cats["no_tip"], "tip_choice"] = "no_tip"

    df["tip_choice"] = pd.Categorical(
        df["tip_choice"],
        categories=[
            "no_tip",
            "btn_20",
            "btn_25",
            "btn_30",
            "custom",
        ],
    )

    return df

def process_month(month):
    """Clean, sample and classify trips for one month."""

    print(f"\nProcessing {month}...")

    df = pd.read_parquet(
        RAW_DIR / f"yellow_tripdata_{month}.parquet"
    )

    clean, stats = clean_trips(df)

    # Ensure pickup month matches the source file
    month_stats = []

    clean = apply_filter(
        clean,
        clean["tpep_pickup_datetime"].dt.strftime("%Y-%m") == month,
        "valid_pickup_month",
        month_stats,
    )

    stats = pd.concat(
        [stats, pd.DataFrame(month_stats)],
        ignore_index=True,
    )

    sample = sample_trips(clean)
    sample = add_tip_choice(sample)

    sample["month"] = month
    sample["split"] = (
        "test" if month == "2024-11" else "train"
    )

    stats.insert(0, "month", month)

    print(f"Raw trips:     {len(df):,}")
    print(f"Clean trips:   {len(clean):,}")
    print(f"Sampled trips: {len(sample):,}")

    return sample, stats


def main():
    """Run the complete data cleaning pipeline."""

    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

    all_trips = []
    all_stats = []

    for month in MONTHS:
        trips, stats = process_month(month)

        all_trips.append(trips)
        all_stats.append(stats)

    trips_clean = pd.concat(
        all_trips, ignore_index=True
    )

    cleaning_stats = pd.concat(
        all_stats, ignore_index=True
    )

    trips_clean.to_parquet(
        PROCESSED_DIR / "trips_clean.parquet",
        index=False,
    )

    cleaning_stats.to_csv(
        PROCESSED_DIR / "cleaning_stats.csv",
        index=False,
    )

    print("\nCleaning completed!")
    print(f"Total trips: {len(trips_clean):,}")
    print(trips_clean.groupby("split").size())
    print(f"\nFiles saved to: {PROCESSED_DIR}")


if __name__ == "__main__":
    main()