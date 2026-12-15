"""Phase 4: Census data and taxi zone aggregation."""

import os
import numpy as np
import pandas as pd
import geopandas as gpd
import pygris

from census import Census
from nyc_taxi_tipping.config import (
    RAW_DIR,
    PROCESSED_DIR,
    FIGURES_DIR,
)


# Census configuration
ACS_YEAR = 2023
STATE_FIPS = "36"

COUNTIES = {
    "005": "Bronx",
    "047": "Brooklyn",
    "061": "Manhattan",
    "081": "Queens",
    "085": "Staten Island",
}

LOW_POP_THRESHOLD = 500


# ACS variables
ACS_VARIABLES = {
    "B01003_001E": "population",
    "B19013_001E": "median_household_income",
    "B01002_001E": "median_age",
    "B25003_001E": "occupied_housing_units",
    "B25003_003E": "renter_occupied_units",
    "B15003_001E": "population_25_plus",
    "B15003_022E": "bachelors_degree",
    "B15003_023E": "masters_degree",
    "B15003_024E": "professional_degree",
    "B15003_025E": "doctorate_degree",
    "B25064_001E": "median_rent",
    "B08301_001E": "total_workers",
    "B08301_010E": "public_transport_workers",
}

PROJECTED_CRS = "EPSG:26918"

def download_census_data():
    """Download ACS 5-year estimates for all NYC census tracts."""

    api_key = os.getenv("CENSUS_API_KEY")

    if not api_key:
        raise ValueError("CENSUS_API_KEY is not set.")

    c = Census(api_key, year=ACS_YEAR)

    fields = ("NAME", *ACS_VARIABLES.keys())

    all_tracts = []

    for county, borough in COUNTIES.items():

        print(f"Downloading census data for {borough}...")

        records = c.acs5.state_county_tract(
            fields,
            STATE_FIPS,
            county,
            "*",
        )

        county_df = pd.DataFrame(records)
        county_df["borough"] = borough

        all_tracts.append(county_df)

        print(f"  Census tracts: {len(county_df):,}")

    df = pd.concat(all_tracts, ignore_index=True)

    # Construct unique geographic identifier
    df["GEOID"] = (
        df["state"] + df["county"] + df["tract"]
    )

    # Rename ACS variables
    df = df.rename(columns=ACS_VARIABLES)

    # Replace invalid estimates with missing values
    for col in ACS_VARIABLES.values():

        df[col] = pd.to_numeric(df[col], errors="coerce")
        df[col] = df[col].mask(df[col] < 0)

    return df

def load_census_geometry(cb=True):
    """Download 2023 Census tract boundaries for NYC."""

    print("Downloading census tract geometries...")

    tracts = pygris.tracts(
        state=STATE_FIPS,
        year=ACS_YEAR,
        cb=cb,
        cache=True,
    )

    # Keep only NYC counties
    tracts = tracts[
        tracts["COUNTYFP"].isin(COUNTIES.keys())
    ].copy()

    # Keep relevant geographic columns
    tracts = tracts[
        ["GEOID", "ALAND", "AWATER", "geometry"]
    ].copy()

    print(f"  Census tract geometries: {len(tracts):,}")

    return tracts

def load_taxi_zones():
    """Load NYC taxi zone boundaries."""

    print("Loading taxi zone geometries...")

    shapefile = RAW_DIR / "taxi_zones" / "taxi_zones.shp"

    zones = gpd.read_file(shapefile)

    zones = zones[
        ["LocationID", "zone", "borough", "geometry"]
    ].copy()

    print(f"  Taxi zone geometries: {len(zones):,}")

    return zones

def merge_census_data(census_df, tracts):
    """Merge ACS estimates with census tract geometries."""

    merged = tracts.merge(
        census_df,
        on="GEOID",
        how="left",
        validate="one_to_one",
        indicator=True,
    )

    unmatched = merged["_merge"].ne("both").sum()

    print(f"Matched census tracts: {len(merged) - unmatched:,}")
    print(f"Unmatched census tracts: {unmatched:,}")

    if unmatched > 0:
        raise ValueError("Unmatched census tract geometries.")

    merged = merged.drop(columns="_merge")

    return merged

def prepare_geometries(tracts, zones):
    """Reproject geometries and calculate original areas."""

    tracts = tracts.to_crs(PROJECTED_CRS).copy()
    zones = zones.to_crs(PROJECTED_CRS).copy()

    tracts["tract_area_m2"] = tracts.geometry.area
    zones["zone_area_m2"] = zones.geometry.area

    print(f"Census CRS: {tracts.crs}")
    print(f"Taxi zones CRS: {zones.crs}")

    return tracts, zones

def create_spatial_overlay(tracts, zones):
    """Intersect census tracts with taxi zones and calculate weights."""

    print("Creating spatial overlay...")

    overlay = gpd.overlay(
        tracts,
        zones[["LocationID", "geometry"]],
        how="intersection",
        keep_geom_type=True,
    )

    # Calculate intersection area
    overlay["intersection_area_m2"] = overlay.geometry.area

    # Keep only intersections with positive area
    overlay = overlay[
        overlay["intersection_area_m2"] > 0
    ].copy()

    # Calculate the fraction of each tract within a taxi zone
    overlay["area_weight"] = (
        overlay["intersection_area_m2"]
        / overlay["tract_area_m2"]
    )

    # Estimate population within each intersection
    overlay["weighted_population"] = (
        overlay["population"]
        * overlay["area_weight"]
    )

    # Estimate land area within each intersection
    overlay["weighted_land_area_m2"] = (
        overlay["ALAND"]
        * overlay["area_weight"]
    )

    print(f"  Intersection pieces: {len(overlay):,}")
    print(f"  Matched taxi zones: {overlay['LocationID'].nunique():,}")
    print(f"  Matched census tracts: {overlay['GEOID'].nunique():,}")

    return overlay

def check_spatial_overlay(tracts, zones, overlay):
    """Inspect geographic and population coverage."""

    print("\nUnmatched taxi zones:")

    unmatched_zones = zones[
        ~zones["LocationID"].isin(overlay["LocationID"])
    ]

    print(
        unmatched_zones[["LocationID", "zone", "borough"]]
        .to_string(index=False)
    )

    print("\nUnmatched census tracts:")

    unmatched_tracts = tracts[
        ~tracts["GEOID"].isin(overlay["GEOID"])
    ]

    print(
        unmatched_tracts[
            ["GEOID", "NAME", "borough", "population"]
        ].to_string(index=False)
    )

    # Compare original and allocated population
    original = tracts.groupby("borough")["population"].sum()

    allocated = overlay.groupby(
        "borough"
    )["weighted_population"].sum()

    coverage = pd.DataFrame({
        "original_population": original,
        "allocated_population": allocated,
    })

    coverage["unallocated_population"] = (
        coverage["original_population"]
        - coverage["allocated_population"]
    )

    coverage["coverage_pct"] = (
        coverage["allocated_population"]
        / coverage["original_population"] * 100
    )

    print("\nPopulation coverage by borough:")
    print(coverage.round(2).to_string())

    # Inspect tracts with the largest population loss
    diagnostic = tracts[
        ["GEOID", "borough", "population", "ALAND", "AWATER"]
    ].copy()

    weights = overlay.groupby("GEOID")["area_weight"].sum()

    diagnostic["coverage_weight"] = (
        diagnostic["GEOID"].map(weights).fillna(0)
    )

    diagnostic["unallocated_population"] = (
        diagnostic["population"]
        * (1 - diagnostic["coverage_weight"])
    )

    diagnostic["water_share_pct"] = (
        diagnostic["AWATER"]
        / (diagnostic["ALAND"] + diagnostic["AWATER"])
        * 100
    )

    print("\nTop 10 tracts by unallocated population:")

    print(
        diagnostic.nlargest(10, "unallocated_population")[
            [
                "GEOID",
                "borough",
                "population",
                "coverage_weight",
                "unallocated_population",
                "water_share_pct",
            ]
        ].round(3).to_string(index=False)
    )

def weighted_mean(values, weights):
    """Calculate a weighted mean excluding missing values."""

    valid = (
        values.notna()
        & weights.notna()
        & (weights > 0)
    )

    if not valid.any():
        return np.nan

    return np.average(
        values[valid],
        weights=weights[valid],
    )


def safe_divide(numerator, denominator):
    """Divide safely, returning NaN for invalid denominators."""

    if pd.isna(denominator) or denominator <= 0:
        return np.nan

    return numerator / denominator

def aggregate_zone_census(overlay):
    """Aggregate census characteristics to taxi zone level."""

    print("Aggregating census data by taxi zone...")

    results = []

    for location_id, group in overlay.groupby("LocationID"):

        w = group["area_weight"]
        pop_w = group["weighted_population"]

        population = pop_w.sum()
        land_area_km2 = (
            group["weighted_land_area_m2"].sum() / 1_000_000
        )

        degree_count = (
            group["bachelors_degree"]
            + group["masters_degree"]
            + group["professional_degree"]
            + group["doctorate_degree"]
        )

        row = {
            "LocationID": location_id,

            "population": population,

            "land_area_km2": land_area_km2,

            "population_density": safe_divide(
                population,
                land_area_km2,
            ),

            "median_household_income": weighted_mean(
                group["median_household_income"],
                pop_w,
            ),

            "median_age": weighted_mean(
                group["median_age"],
                pop_w,
            ),

            "median_rent": weighted_mean(
                group["median_rent"],
                pop_w,
            ),

            "renter_share": safe_divide(
                (group["renter_occupied_units"] * w).sum(),
                (group["occupied_housing_units"] * w).sum(),
            ),

            "degree_share": safe_divide(
                (degree_count * w).sum(),
                (group["population_25_plus"] * w).sum(),
            ),

            "public_transport_share": safe_divide(
                (group["public_transport_workers"] * w).sum(),
                (group["total_workers"] * w).sum(),
            ),
        }

        results.append(row)

    zone_census = pd.DataFrame(results)

    print(f"  Aggregated taxi zones: {len(zone_census):,}")

    return zone_census

def finalize_zone_census(zone_census, zones):
    """Include all taxi zones and flag low-population areas."""

    result = zones[
        ["LocationID", "zone", "borough"]
    ].merge(
        zone_census,
        on="LocationID",
        how="left",
        validate="one_to_one",
    )

    # Flag zones without census coverage
    result["missing_census"] = result["population"].isna()

    # Flag zones with fewer than 500 residents
    result["low_population"] = (
        result["population"]
        .lt(LOW_POP_THRESHOLD)
        .astype("boolean")
    )

    # Population status is unknown outside census coverage
    result.loc[
        result["missing_census"], "low_population"
    ] = pd.NA

    result = result.sort_values(
        "LocationID"
    ).reset_index(drop=True)

    print(f"  Total taxi zones: {len(result)}")
    print(f"  Low-population zones: {result['low_population'].sum()}")
    print(f"  Zones without census coverage: {result['missing_census'].sum()}")

    return result

def main():
    """Run the complete census aggregation pipeline."""

    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

    # Download ACS estimates
    census_df = download_census_data()

    # Load geographic boundaries
    tracts = load_census_geometry(cb=True)
    zones = load_taxi_zones()

    # Merge census estimates and prepare geometries
    tracts = merge_census_data(census_df, tracts)
    tracts, zones = prepare_geometries(tracts, zones)

    # Spatial overlay
    overlay = create_spatial_overlay(tracts, zones)

    # Aggregate census characteristics
    zone_census = aggregate_zone_census(overlay)

    # Include all taxi zones and create flags
    zone_census = finalize_zone_census(
        zone_census,
        zones,
    )

    # Save processed dataset
    output_path = PROCESSED_DIR / "zone_census.csv"

    zone_census.to_csv(
        output_path,
        index=False,
    )

    # Final summary
    print("\nCensus processing completed!")
    print(f"Total zones: {len(zone_census):,}")
    print(f"Columns: {len(zone_census.columns)}")

    print(
        f"Allocated population: "
        f"{zone_census['population'].sum():,.0f}"
    )

    print(
        f"Population coverage: "
        f"{100 * zone_census['population'].sum() / census_df['population'].sum():.2f}%"
    )

    print(f"\nFile saved to: {output_path}")


if __name__ == "__main__":
    main()