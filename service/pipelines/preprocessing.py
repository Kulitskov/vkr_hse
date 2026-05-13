import io
import uuid
from dataclasses import dataclass, field, asdict

import pandas as pd

_KNOWN = {"id", "url", "title", "text", "source", "published_at", "lang", "category"}


@dataclass
class Document:
    id: str
    title: str = ""
    text: str = ""
    url: str | None = None
    source: str | None = None
    published_at: str | None = None
    lang: str | None = None
    category: str | None = None
    embedding: list[float] | None = field(default=None, repr=False)

    def to_dict(self):
        d = asdict(self)
        d.pop("embedding", None)
        return d

    @property
    def display_text(self):
        title = (self.title or "").strip()
        body = (self.text or "").strip()
        if title and body:
            return f"{title}. {title}. {body}"
        return title or body


def _normalise_columns(df):
    df = df.copy()
    df.columns = [str(c).strip().lower() for c in df.columns]
    keep = [c for c in df.columns if c in _KNOWN]
    return df[keep]


def parse_bytes(data, filename):
    name = filename.lower()
    buf = io.BytesIO(data)
    if name.endswith(".xlsx") or name.endswith(".xls"):
        df = pd.read_excel(buf)
    elif name.endswith(".csv") or name.endswith(".tsv") or name.endswith(".txt"):
        sep = "\t" if name.endswith(".tsv") else ","
        try:
            df = pd.read_csv(io.BytesIO(data), sep=sep)
        except UnicodeDecodeError:
            df = pd.read_csv(io.BytesIO(data), sep=sep, encoding="cp1251")
    else:
        raise ValueError(f"Unsupported file type: {filename}")
    return parse_dataframe(df)


def parse_dataframe(df):
    df = _normalise_columns(df)
    if df.empty:
        return []

    if "title" not in df.columns and "text" not in df.columns:
        raise ValueError("Input must contain at least a 'title' or 'text' column.")

    docs = []
    for _, row in df.iterrows():
        title = _str(row.get("title"))
        text = _str(row.get("text"))
        if not title and not text:
            continue
        doc = Document(
            id=_str(row.get("id")) or uuid.uuid4().hex[:12],
            title=title,
            text=text,
            url=_str(row.get("url")) or None,
            source=_str(row.get("source")) or None,
            published_at=_str(row.get("published_at")) or None,
            lang=_str(row.get("lang")).lower() or None if row.get("lang") is not None else None,
            category=_str(row.get("category")).lower() or None if row.get("category") is not None else None,
        )
        docs.append(doc)
    return docs


def _str(v):
    if v is None:
        return ""
    if isinstance(v, float) and pd.isna(v):
        return ""
    s = str(v).strip()
    return "" if s.lower() == "nan" else s
