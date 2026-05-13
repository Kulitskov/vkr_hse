import re
from .preprocessing import Document

_MIN_CHARS = 30
_WS = re.compile(r"\s+")


def _normalise(s):
    return _WS.sub(" ", s.strip().lower())


def filter_documents(docs, allowed_langs=("ru", "en"), min_chars=_MIN_CHARS):
    seen = set()
    out = []
    for d in docs:
        body = (d.title or "") + " " + (d.text or "")
        if len(body.strip()) < min_chars:
            continue
        if allowed_langs and d.lang not in allowed_langs:
            continue
        key = _normalise(d.title) or _normalise(d.text[:200])
        if key in seen:
            continue
        seen.add(key)
        out.append(d)
    return out
