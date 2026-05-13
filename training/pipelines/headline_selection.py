import numpy as np

from .clustering import Cluster
from models.headline_selector import HeadlineGenerator


def _centroid_title(cluster):
    if not cluster.docs:
        return "", ""
    if len(cluster.docs) == 1:
        d = cluster.docs[0]
        return d.title or d.text[:80], d.id

    mat = np.array([d.embedding for d in cluster.docs], dtype=np.float32)
    mat /= np.linalg.norm(mat, axis=1, keepdims=True) + 1e-12
    centroid = mat.mean(axis=0)
    centroid /= np.linalg.norm(centroid) + 1e-12
    sims = mat @ centroid
    best = int(np.argmax(sims))
    d = cluster.docs[best]
    return (d.title or d.text[:80]), d.id


def select_headlines(clusters, generator=None):
    use_gen = generator is not None and generator.enabled
    for c in clusters:
        title, doc_id = _centroid_title(c)
        if use_gen:
            try:
                title = generator.generate(c) or title
            except Exception:
                pass
        c.headline = title
        c.headline_doc_id = doc_id
        c.docs.sort(key=lambda d: (d.id != doc_id, -(int(_ts(d.published_at)))))
    return clusters


def _ts(s):
    if not s:
        return 0
    try:
        import pandas as pd

        return pd.to_datetime(s, errors="coerce").value or 0
    except Exception:
        return 0
