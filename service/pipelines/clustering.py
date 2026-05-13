from collections import defaultdict
from dataclasses import dataclass, field

import numpy as np
from sklearn.cluster import AgglomerativeClustering

from .preprocessing import Document
from models.embedder import Embedder


@dataclass
class Cluster:
    id: str
    lang: str
    category: str
    headline: str = ""
    headline_doc_id: str | None = None
    docs: list[Document] = field(default_factory=list)

    @property
    def size(self):
        return len(self.docs)


def _ensure_embeddings(docs, embedder):
    missing = [d for d in docs if d.embedding is None]
    if not missing:
        return
    embs = embedder.encode([d.display_text for d in missing])
    for d, e in zip(missing, embs):
        d.embedding = e.tolist()


def _cluster_bucket(docs, threshold):
    if len(docs) == 0:
        return []
    if len(docs) == 1:
        return [docs]
    mat = np.array([d.embedding for d in docs], dtype=np.float32)
    mat /= np.linalg.norm(mat, axis=1, keepdims=True) + 1e-12
    distances = 1.0 - mat @ mat.T
    np.fill_diagonal(distances, 0.0)
    distances = np.clip(distances, 0.0, 2.0)

    model = AgglomerativeClustering(
        n_clusters=None,
        metric="precomputed",
        linkage="average",
        distance_threshold=threshold,
    )
    labels = model.fit_predict(distances)
    by_label = defaultdict(list)
    for d, l in zip(docs, labels):
        by_label[int(l)].append(d)
    return list(by_label.values())


def cluster_documents(docs, threshold=0.30, embedder=None):
    if not docs:
        return []
    embedder = embedder or Embedder()
    _ensure_embeddings(docs, embedder)

    buckets = defaultdict(list)
    for d in docs:
        buckets[(d.lang or "other", d.category or "other")].append(d)

    out = []
    cid = 0
    for (lang, cat), bucket in buckets.items():
        for group in _cluster_bucket(bucket, threshold):
            out.append(
                Cluster(
                    id=f"c{cid:05d}",
                    lang=lang,
                    category=cat,
                    docs=group,
                )
            )
            cid += 1
    out.sort(key=lambda c: (-c.size, c.lang, c.category))
    return out
