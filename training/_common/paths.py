import os
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
DATA_RAW = ROOT / "data" / "raw"
DATA_PROCESSED = ROOT / "data" / "processed"


def _resolve_weights():
    env = os.environ.get("WEIGHTS_DIR")
    if env:
        return Path(env)
    p = Path(__file__).resolve()
    for parent in [p.parent] + list(p.parents):
        candidate = parent / "models_weights"
        if candidate.exists() and candidate.is_dir():
            return candidate
    return ROOT / "models_weights"


WEIGHTS = _resolve_weights()


def raw_dir(task, lang):
    p = DATA_RAW / f"{task}_{lang}"
    p.mkdir(parents=True, exist_ok=True)
    return p


def processed_path(task, lang):
    DATA_PROCESSED.mkdir(parents=True, exist_ok=True)
    return DATA_PROCESSED / f"{task}_{lang}.parquet"


def weight_dir(name):
    p = WEIGHTS / name
    p.mkdir(parents=True, exist_ok=True)
    return p
