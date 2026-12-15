import pandas as pd

from nyc_taxi_tipping.config import RAW_DIR
from nyc_taxi_tipping.clean import clean_trips


def vendor_summary(df, stage):

    summary = df.groupby("VendorID").agg(
        trips=("tip_amount", "size"),
        no_tip=("tip_amount", lambda x: (x == 0).sum()),
    )

    summary["no_tip_pct"] = (
        summary["no_tip"] / summary["trips"] * 100
    )

    print(f"\n{stage}")
    print(summary.round(2))


df = pd.read_parquet(
    RAW_DIR / "yellow_tripdata_2024-09.parquet"
)

card = df[
    (df["payment_type"] == 1)
    & (df["fare_amount"] > 0)
    & (df["VendorID"].isin([1, 2]))
].copy()

vendor_summary(card, "Before cleaning (Phase 2)")

normal_rates = card[card["RatecodeID"].isin([1, 2, 3])]

vendor_summary(normal_rates, "After rate code filter")

clean, stats = clean_trips(df)

vendor_summary(clean, "After all cleaning filters")

print("\nRate code distribution by vendor:")

print(
    pd.crosstab(
        card["RatecodeID"],
        card["VendorID"],
        normalize="columns",
    ).mul(100).round(2)
)

print("\nNo-tip share by vendor and rate code:")

rate_summary = card.groupby(
    ["VendorID", "RatecodeID"]
).agg(
    trips=("tip_amount", "size"),
    no_tip=("tip_amount", lambda x: (x == 0).sum()),
)

rate_summary["no_tip_pct"] = (
    rate_summary["no_tip"]
    / rate_summary["trips"] * 100
)

print(rate_summary.round(2))