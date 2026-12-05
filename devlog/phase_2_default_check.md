# Phase 2: Check the default tip buttons

## Status
- **Done** (5 December 2026). Lead: Dario.
- **Notebook**: `notebooks/02_default_check.ipynb`. **Figures**: `figures/02_*.png`.
- **Data**: card trips of **September 2024**, checked on **October**. November not used.

## Tip formula
- **Three bases tested**: fare only, total before tip, total before tip without tolls.
- **Winner**: **`tip / (total_amount - tip_amount)`**, **tolls included**.
- **Evidence**: on trips with tolls, **33.8%** of tips are exactly 20% with tolls included, **0.1%** without.

## Buttons
- **20%, 25%, 30%**, the **same for both vendors**.
- **20% dominates**: about half of all card trips.
- **No fixed-dollar menu** on short trips (no spikes at $3 or $4).
- **Sources agree**: WNYC (2015) and TLC statements report 20/25/30% buttons.

## How each vendor records the tip
- **Vendor 1 (CMT)**: tip **to the cent or rounded to a multiple of 5 cents** (down or up). 92% of its tips are multiples of 5 cents, against 40% for vendor 2.
- **Vendor 2 (Curb)**: tip to the cent, but the base **excludes the airport fee** ($1.75). 80,629 of 80,636 trips with a gap of -$0.35 paid the airport fee.
- **Classification rule**: a trip is a **button press** if the tip equals button x base within **one cent** (vendor 1: also the 5-cent multiples just below and above).

## Classes of tip_choice (September)
- **No tip**: 6.1%.
- **20%**: 53.1%.
- **25%**: 7.8%.
- **30%**: 2.9%.
- **Custom**: 30.0%, mostly **round dollar amounts** ($1, $2 on short trips).
- **Plan condition holds**: most card payers press a button.
- **Overlaps**: 1 trip in two categories, negligible.

## Vendor effect (key finding)
- **Same buttons** and **similar custom share** (28.7% vs 30.4%).
- **No tip**: **10.5% for vendor 1 vs 4.6% for vendor 2**, with fewer 20% presses.
- **Reading**: a presentation effect of the screen, as in Haggag & Paci.
- **Consequence**: **`VendorID` is a central variable** for the models.

## October check
- **Same shares** as September (differences below one point) and **same spikes**: the rules are not specific to one month.

## Literature to cite
- **Haggag & Paci (2014)**, Default Tips.
- **Hoover (2020)**, vendor and default variation in NYC taxis.
- **Donkor**, job market paper: two payment technologies with different menus.
- **WNYC (2015)**: vendors compute the button base differently.

## For Phase 3
- **Move `screen_base` and `classify_tips`** from the notebook to **`src/nyc_taxi_tipping/clean.py`**.
- **Overlapping trips**: assign them to the button closest to the tip.
