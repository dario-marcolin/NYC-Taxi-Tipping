"""Download the raw data of the project into data/raw/.

Usage:
    uv run python -m nyc_taxi_tipping.download_data           # download only missing files
    uv run python -m nyc_taxi_tipping.download_data --force   # download everything again
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import time
import zipfile
from datetime import datetime, timezone
from pathlib import Path

import requests
from tqdm import tqdm

from nyc_taxi_tipping.config import MONTHS, RAW_DIR, TLC_BASE

log = logging.getLogger(__name__)
CHUNK = 1 << 20  # 1 MB
HEADERS = {"User-Agent": "nyc-taxi-tipping (university project)"}


def build_file_list() -> dict[str, str]:
    """Return {file name: URL} for every file the project needs."""
    files = {
        f"yellow_tripdata_{m}.parquet": f"{TLC_BASE}/trip-data/yellow_tripdata_{m}.parquet"
        for m in MONTHS
    } # Yellow Taxi Trip Records Months
    files["taxi_zone_lookup.csv"] = f"{TLC_BASE}/misc/taxi_zone_lookup.csv" # Taxi zone lookup table
    files["taxi_zones.zip"] = f"{TLC_BASE}/misc/taxi_zones.zip"  #Taxi Zone Shapefile
    files["data_dictionary_trip_records_yellow.pdf"] = (
        "https://www.nyc.gov/assets/tlc/downloads/pdf/data_dictionary_trip_records_yellow.pdf"
    ) # Data dictionary
    return files


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(CHUNK), b""):
            h.update(block)
    return h.hexdigest()


def download(url: str, dest: Path, retries: int = 3) -> None:
    """Stream url to dest through a temporary .part file, with retries."""
    tmp = dest.with_suffix(dest.suffix + ".part")
    for attempt in range(1, retries + 1): #it wait if there is a network problem
        try:
            with requests.get(url, stream=True, timeout=60, headers=HEADERS) as r: #download piace after piece 
                r.raise_for_status() #check server status
                total = int(r.headers.get("content-length", 0))
                with open(tmp, "wb") as f, tqdm( #progress bar
                    total=total, unit="B", unit_scale=True, desc=dest.name
                ) as bar:
                    for chunk in r.iter_content(CHUNK):
                        f.write(chunk)
                        bar.update(len(chunk))
            tmp.replace(dest)  # rename only when complete
            return
        except requests.RequestException as e:
            tmp.unlink(missing_ok=True)
            log.warning("attempt %d/%d failed for %s: %s", attempt, retries, dest.name, e)
            if attempt == retries:
                raise
            time.sleep(2**attempt)


def main(force: bool = False) -> None:
    RAW_DIR.mkdir(parents=True, exist_ok=True)  # data/ is gitignored, create it on a fresh clone
    manifest_path = RAW_DIR / "manifest.json"
    manifest = json.loads(manifest_path.read_text()) if manifest_path.exists() else {}

    for name, url in build_file_list().items():
        dest = RAW_DIR / name
        if dest.exists() and not force: #check if you already downloaded the file 
            log.info("skip %s (already present)", name)
            continue
        log.info("downloading %s", name) #progress 
        download(url, dest) 
        manifest[name] = {
            "url": url,
            "downloaded_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "bytes": dest.stat().st_size,
            "sha256": sha256(dest),
        }

    # unzip the shapefile into data/raw/taxi_zones/
    zip_path = RAW_DIR / "taxi_zones.zip"
    with zipfile.ZipFile(zip_path) as z:
        z.extractall(RAW_DIR)

    manifest_path.write_text(json.dumps(manifest, indent=2))
    log.info("done: %d files listed in %s", len(manifest), manifest_path.name)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--force", action="store_true", help="download every file again")
    main(force=parser.parse_args().force)