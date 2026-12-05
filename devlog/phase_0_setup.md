# Phase 0: Setup

## Status
- **Done** (5 December 2026). Lead: Dario.

## Environment
- **Language**: Python 3.13.
- **Package manager**: **uv**. `pyproject.toml` lists the packages, `uv.lock` fixes the exact versions. Both are committed.
- **Setup for a new member**: install uv, clone the repo, run **`uv sync`**.
- **Notebooks**: select the project **`.venv`** as kernel (dev dependency `ipykernel`).

## Repository structure
- **src layout**: the code is a package, **`src/nyc_taxi_tipping/`**, installed in the environment by `uv sync`.
- **Imports** work the same everywhere: `from nyc_taxi_tipping.config import SEED`.
- **Run a script** from the repo root: `uv run python -m nyc_taxi_tipping.<script>`.
- **Folders**: `data/raw`, `data/processed`, `notebooks`, `figures`, `report`, `devlog`.

## Rule: scripts vs notebooks
- **Scripts (`src/`)**: every step that **creates or changes data** (download, cleaning, features).
- **Notebooks (`notebooks/`)**: exploration, plots, model comparison. They **only read** `data/processed/` and never download or overwrite data.
- **Why**: reproducibility. A script runs top to bottom, a notebook can be run out of order.

## config.py
- **SEED = 42**, used everywhere.
- **Paths** (`ROOT`, `RAW_DIR`, `PROCESSED_DIR`, `FIGURES_DIR`): `ROOT` is found by looking for `pyproject.toml`, so paths work from any folder.
- **Data settings**: `TLC_BASE` (TLC download server) and **`MONTHS`** (Sep-Oct 2024 train, Nov 2024 test).

## .gitignore
- **Python template** from GitHub.
- **`/data/`** excluded: data are too big, the repo contains the scripts that download them.

## Issues met
- **Wrong root**: `config.py` first used `parents[1]` and created `data/` and `figures/` inside `src/`. Fixed by searching for `pyproject.toml`.
- **`uv init --package`** creates `src/nyc_taxi_tipping/`, so the import is `nyc_taxi_tipping...`, not `src...`.

## Done when
- Every member has cloned the repo and run **`00_Setup_test.ipynb`** (imports from `config.py` and reads a file in `data/raw`).
