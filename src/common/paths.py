from pathlib import Path
from datetime import datetime


def ensure_dir(path: str | Path) -> Path:
    p = Path(path)
    p.mkdir(parents=True, exist_ok=True)
    return p


def timestamp() -> str:
    return datetime.now().strftime("%Y%m%d_%H%M%S")


def run_dir(base: str | Path, name: str) -> Path:
    p = Path(base) / f"{timestamp()}_{name}"
    p.mkdir(parents=True, exist_ok=True)
    return p
