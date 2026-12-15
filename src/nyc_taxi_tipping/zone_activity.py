"""Phase 7: Zone activity profile and PCA.

Step A: build the activity profile of every taxi zone, i.e. the share
of the zone's pickups that falls in each of the 168 hours of the week.

Step B: run a PCA on the profile and keep a few component scores per
zone, to describe how each zone is used over the week with few numbers.

Usage:
    uv run python -m nyc_taxi_tipping.zone_activity
"""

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
MIN_TRIPS = 100

# Components kept after the PCA. Provisional: to be confirmed with the
# scree plot and the component curves in notebooks/07_activity_pca.ipynb.
N_COMPONENTS = 5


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

    return pca


def component_names(pca):
    """pc1, pc2, ... (renamed once the group agrees on the meanings)."""

    return [f"pc{k + 1}" for k in range(pca.n_components_)]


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
        print(f"    {row['component']}: {row['explained_pct']:5.1f}%"
              f"  (cumulative {row['cumulative_pct']:5.1f}%)")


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
    print(f"Files saved to: {PROCESSED_DIR}")


if __name__ == "__main__":
    main()
