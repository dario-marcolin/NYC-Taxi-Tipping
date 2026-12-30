"""Phase 7: Zone activity profile and PCA.

Step A: build the activity profile of every taxi zone, i.e. the share
of the zone's pickups that falls in each of the 168 hours of the week.

Step B: run a PCA on the profile and keep a few component scores per
zone, to describe how each zone is used over the week with few numbers.

Step C: add_activity_scores() gives the scores back to the trips, once
for the pickup zone (pu_) and once for the dropoff zone (do_). If the
Phase 5 file trips_features.parquet exists, main() also writes
trips_features_activity.parquet: all Phase 5 features plus the scores,
the table the models will use (features.py does not change).

Usage:
    uv run python -m nyc_taxi_tipping.zone_activity
"""

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA

from nyc_taxi_tipping.config import (
    RAW_DIR,
    PROCESSED_DIR,
    MONTHS,
)
from nyc_taxi_tipping.clean import apply_filter


# Training months only: November is the test month and must never
# be used to build model inputs.
TRAIN_MONTHS = [month for month in MONTHS if month != "2024-11"]

# Known taxi zones (264 and 265 are "Unknown")
KNOWN_ZONES = range(1, 264)

HOURS_IN_WEEK = 7 * 24

# Zones with fewer pickups than this have a noisy profile:
# they are kept in the table but flagged, and left out of the PCA.
# 1000 instead of the 100 of the plan: with 100 about 29% of the variance
# is sampling noise and only 2 components are stable between September
# and October; with 1000 noise drops to ~8%, 3 components are stable,
# and the excluded zones hold less than 1% of all trips.
# (See section 2 of notebooks/07_activity_pca.ipynb.)
MIN_TRIPS = 1000

# Components kept after the PCA: the ones that are stable between the
# two months and can be given a meaning (see the notebook).
N_COMPONENTS = 3

# Names of the components, read from the curves, the extreme zones and
# the maps in the notebook:
#   PC1 nightlife:    many pickups on Friday and Saturday night
#                     (Williamsburg, Lower East Side, East Village)
#   PC2 home_vs_work: positive = pickups on weekday mornings (people
#                     leaving home), negative = weekday evenings
#                     (people leaving work: Midtown, Financial District)
#   PC3 late_night:   positive = pickups at 2-4h on weekend nights,
#                     negative = around midnight and late evening
COMPONENT_NAMES = ["nightlife", "home_vs_work", "late_night"]

# The sign of a PCA component is arbitrary (v and -v are equally good).
# To keep the names above true, each component is flipped if needed so
# that a reference zone has the expected sign:
#   PC1 positive for Williamsburg (North Side)   -> zone 255
#   PC2 negative for Midtown Center              -> zone 161
#   PC3 positive for East Williamsburg           -> zone 80
SIGN_ANCHORS = [(255, +1), (161, -1), (80, +1)]


def load_pickups(month):
    """Load pickup zone and pickup time for one month of trips.

    All payment types are kept (cash included): the tip is not
    needed here, only how many trips start in each zone and when.
    """

    print(f"\nLoading pickups for {month}...")

    df = pd.read_parquet(
        RAW_DIR / f"yellow_tripdata_{month}.parquet",
        columns=["PULocationID", "tpep_pickup_datetime"],
    )

    stats = []

    # 1. Known pickup zones only
    df = apply_filter(
        df, df["PULocationID"].isin(KNOWN_ZONES),
        "known_pickup_zone", stats
    )

    # 2. Pickup time inside the month of the file
    month_start = pd.Timestamp(month)
    next_month_start = month_start + pd.offsets.MonthBegin(1)

    df = apply_filter(
        df,
        (df["tpep_pickup_datetime"] >= month_start)
        & (df["tpep_pickup_datetime"] < next_month_start),
        "valid_pickup_month", stats
    )

    stats = pd.DataFrame(stats)
    stats.insert(0, "month", month)

    print(f"  Pickups kept: {len(df):,}")

    return df, stats


def add_hour_of_week(df):
    """Hour of the week: 0 = Monday 0h, ..., 167 = Sunday 23h."""

    df = df.copy()

    day_of_week = df["tpep_pickup_datetime"].dt.day_of_week  # 0 = Monday
    hour = df["tpep_pickup_datetime"].dt.hour

    df["hour_of_week"] = day_of_week * 24 + hour

    return df


def count_trips(pickups):
    """Count pickups per zone (rows) and hour of the week (columns).

    Every known zone and every hour of the week gets a row or a column,
    with 0 where there were no trips, so the table always has the same
    shape whatever the data.
    """

    counts = pd.crosstab(
        pickups["PULocationID"],
        pickups["hour_of_week"],
    )

    counts = counts.reindex(
        index=KNOWN_ZONES,
        columns=range(HOURS_IN_WEEK),
        fill_value=0,
    )

    counts.index.name = "LocationID"
    counts.columns.name = None

    return counts


def build_profile(counts):
    """Turn trip counts into shares: each zone's row sums to 1."""

    n_trips = counts.sum(axis=1)

    # Zones with no trips at all would divide by zero:
    # their shares are left at 0 and the zone is flagged below.
    shares = counts.div(n_trips.where(n_trips > 0), axis=0).fillna(0)

    # Readable column names: how_000 ... how_167
    shares.columns = [f"how_{hour:03d}" for hour in shares.columns]

    profile = shares.copy()
    profile.insert(0, "n_trips", n_trips)
    profile.insert(1, "low_activity", n_trips < MIN_TRIPS)

    return profile.reset_index()


def check_profile(profile):
    """Sanity checks on the finished profile table."""

    share_cols = [col for col in profile.columns if col.startswith("how_")]
    row_sums = profile.loc[~profile["low_activity"], share_cols].sum(axis=1)

    assert len(share_cols) == HOURS_IN_WEEK, "Expected 168 hour columns"
    assert profile["LocationID"].is_unique, "Duplicated zones"
    assert (row_sums - 1).abs().max() < 1e-9, "Some shares do not sum to 1"

    print(f"\n  Zones in the table:   {len(profile)}")
    print(f"  Low-activity zones:   {profile['low_activity'].sum()}"
          f" (fewer than {MIN_TRIPS} pickups)")
    print(f"  Zones kept for PCA:   {(~profile['low_activity']).sum()}")


# ---------------------------------------------------------------------
# Step B: PCA on the activity profile
# ---------------------------------------------------------------------

def load_profile():
    """Read the profile table written by step A."""

    return pd.read_csv(
        PROCESSED_DIR / "zone_activity_profile.csv",
        dtype={"low_activity": bool},
    )


def get_share_columns(profile):
    """The 168 hour-of-week columns (how_000 ... how_167)."""

    return [col for col in profile.columns if col.startswith("how_")]


def fit_pca(profile, n_components=N_COMPONENTS):
    """Fit a PCA on the zones with enough trips.

    sklearn's PCA centres each column (subtracts the average profile)
    but does not standardise it: all columns are shares in the same
    unit, and standardising would inflate the noisy night hours.
    Internally it uses the singular value decomposition of the
    centred matrix. With n_components=None all components are kept
    (useful for the scree plot).
    """

    share_cols = get_share_columns(profile)
    kept = profile.loc[~profile["low_activity"]]

    pca = PCA(n_components=n_components)
    pca.fit(kept[share_cols])

    align_signs(pca, profile)

    return pca


def align_signs(pca, profile):
    """Flip components so that each reference zone in SIGN_ANCHORS has
    the expected sign (see the comment above SIGN_ANCHORS).

    Flipping a component (loadings * -1) also flips all its scores;
    the fit is exactly the same, only the direction we read changes.
    """

    share_cols = get_share_columns(profile)

    for k, (zone_id, expected_sign) in enumerate(SIGN_ANCHORS):
        if k >= pca.n_components_:
            break

        zone = profile.loc[profile["LocationID"] == zone_id]

        # Skip if the reference zone was not used in the PCA
        if zone.empty or zone["low_activity"].iloc[0]:
            continue

        centred = zone[share_cols].to_numpy().ravel() - pca.mean_
        score = centred @ pca.components_[k]

        if np.sign(score) != expected_sign:
            pca.components_[k] *= -1


def component_names(pca):
    """Column names: PC1_nightlife, PC2_home_vs_work, ...

    Components beyond the named ones (e.g. when all components are
    kept for the scree plot) are called just PC4, PC5, ...
    """

    names = []

    for k in range(pca.n_components_):
        if k < len(COMPONENT_NAMES):
            names.append(f"PC{k + 1}_{COMPONENT_NAMES[k]}")
        else:
            names.append(f"PC{k + 1}")

    return names


def get_loadings(pca, profile):
    """Component loadings: one row per hour of the week, one column
    per component. Plotted over the 168 hours they give the weekly
    pattern that each component describes."""

    loadings = pd.DataFrame(
        pca.components_.T,
        index=range(HOURS_IN_WEEK),
        columns=component_names(pca),
    )
    loadings.index.name = "hour_of_week"

    return loadings


def get_variance_table(pca):
    """Explained variance of each component, alone and cumulated."""

    return pd.DataFrame({
        "component": component_names(pca),
        "eigenvalue": pca.explained_variance_,
        "explained_pct": 100 * pca.explained_variance_ratio_,
        "cumulative_pct": 100 * pca.explained_variance_ratio_.cumsum(),
    })


def compute_scores(pca, profile):
    """Score of every zone on every component.

    Low-activity zones get 0 on every component: after centring,
    0 means "same profile as the average zone", the most neutral
    guess for a zone whose own profile is too noisy to trust.
    """

    share_cols = get_share_columns(profile)
    names = component_names(pca)

    scores = pd.DataFrame(
        pca.transform(profile[share_cols]),
        columns=names,
        index=profile.index,
    )

    scores.loc[profile["low_activity"], names] = 0.0

    scores.insert(0, "LocationID", profile["LocationID"])
    scores.insert(1, "low_activity", profile["low_activity"])

    return scores


def print_variance(pca):
    """Short summary of the explained variance."""

    table = get_variance_table(pca)

    print("\n  Explained variance:")
    for _, row in table.iterrows():
        print(f"    {row['component']:<20} {row['explained_pct']:5.1f}%"
              f"  (cumulative {row['cumulative_pct']:5.1f}%)")


# ---------------------------------------------------------------------
# Step C: give the scores back to the trips
# ---------------------------------------------------------------------

def load_scores():
    """Read the scores table written by step B."""

    return pd.read_csv(
        PROCESSED_DIR / "zone_activity_scores.csv",
        dtype={"low_activity": bool},
    )


def add_activity_scores(trips, scores):
    """Add the activity scores of the pickup and dropoff zones.

    Works on any table with PULocationID and DOLocationID (for example
    trips_features.parquet). For each component two columns are added,
    e.g. pu_PC1_nightlife and do_PC1_nightlife. Low-activity zones
    already have score 0 in the scores table.
    """

    score_cols = [col for col in scores.columns if col.startswith("PC")]
    zone_scores = scores.set_index("LocationID")[score_cols]

    parts = [trips]

    for prefix, zone_col in [("pu", "PULocationID"), ("do", "DOLocationID")]:
        part = zone_scores.reindex(trips[zone_col]).add_prefix(f"{prefix}_")
        part.index = trips.index
        parts.append(part)

    result = pd.concat(parts, axis=1)

    # Every known zone (1-263) has a score, so nothing should be missing
    new_cols = [col for col in result.columns
                if col.startswith(("pu_PC", "do_PC"))]
    missing = result[new_cols].isna().sum()

    if missing.any():
        raise ValueError(
            f"Trips with a zone that has no score:\n{missing[missing > 0]}"
        )

    return result


def main():
    """Run step A (activity profile) and step B (PCA scores)."""

    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

    # Step A: activity profile
    all_pickups = []
    all_stats = []

    for month in TRAIN_MONTHS:
        pickups, stats = load_pickups(month)

        all_pickups.append(pickups)
        all_stats.append(stats)

    pickups = pd.concat(all_pickups, ignore_index=True)
    filter_stats = pd.concat(all_stats, ignore_index=True)

    pickups = add_hour_of_week(pickups)

    counts = count_trips(pickups)
    profile = build_profile(counts)

    check_profile(profile)

    profile.to_csv(
        PROCESSED_DIR / "zone_activity_profile.csv",
        index=False,
    )

    filter_stats.to_csv(
        PROCESSED_DIR / "zone_activity_filter_stats.csv",
        index=False,
    )

    print(f"\nActivity profile completed ({len(pickups):,} pickups).")

    # Step B: PCA on the profile
    print(f"\nRunning PCA with {N_COMPONENTS} components...")

    pca = fit_pca(profile)
    print_variance(pca)

    scores = compute_scores(pca, profile)

    scores.to_csv(
        PROCESSED_DIR / "zone_activity_scores.csv",
        index=False,
    )

    print("\nZone activity scores completed!")

    # Step C: scores joined to the Phase 5 features
    features_path = PROCESSED_DIR / "trips_features.parquet"

    if not features_path.exists():
        print("\ntrips_features.parquet not found: run features.py first,"
              " then this script again to build the joined table.")
    else:
        save_trips_with_scores(features_path, scores)

    print(f"\nFiles saved to: {PROCESSED_DIR}")


def save_trips_with_scores(features_path, scores):
    """Write the Phase 5 features plus the activity scores.

    Two files: the full table (parquet, for the models) and the first
    1,000 trips as CSV, to open in a spreadsheet and look at the columns.
    """

    features = pd.read_parquet(features_path)
    trips = add_activity_scores(features, scores)

    trips.to_parquet(
        PROCESSED_DIR / "trips_features_activity.parquet",
        index=False,
    )

    trips.head(1000).to_csv(
        PROCESSED_DIR / "trips_features_activity_sample.csv",
        index=False,
    )

    print(f"\nTrips with activity scores: {len(trips):,} rows,"
          f" {trips.shape[1]} columns")


if __name__ == "__main__":
    main()
