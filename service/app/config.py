import json
from pathlib import Path
from functools import lru_cache

ROOT = Path(__file__).resolve().parent.parent
FRONTEND = ROOT / "frontend"
DATA = ROOT / "data"
MAX_UPLOAD_BYTES = 25 * 1024 * 1024


@lru_cache(maxsize=1)
def category_labels():
    return json.loads((DATA / "categories.json").read_text(encoding="utf-8"))
