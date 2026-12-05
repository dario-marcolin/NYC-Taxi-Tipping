# src/config.py
from pathlib import Path

SEED = 42


def _find_root() -> Path:
    for parent in Path(__file__).resolve().parents:
        if (parent / "pyproject.toml").exists():
            return parent
    raise RuntimeError("pyproject.toml not found: is the package inside the repo?")


ROOT = _find_root()   # radice della repo
DATA_DIR = ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"
FIGURES_DIR = ROOT / "figures"
TLC_BASE = "https://d37ci6vzurychx.cloudfront.net"
MONTHS = ["2024-09", "2024-10", "2024-11"]   # Sep-Oct train, Nov test
