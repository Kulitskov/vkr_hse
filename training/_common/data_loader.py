import pandas as pd

from .paths import processed_path


REQUIRED_COLUMNS = {"id", "title", "text", "lang", "category"}


def load(task, lang):
    p = processed_path(task, lang)
    if not p.exists():
        raise FileNotFoundError(
            f"No processed dataset at {p}. "
            f"Run the 01_download notebook for task='{task}', lang='{lang}' first."
        )
    df = pd.read_parquet(p)
    missing = REQUIRED_COLUMNS - set(df.columns)
    if missing:
        raise ValueError(f"Processed file is missing required columns: {missing}")
    return df
