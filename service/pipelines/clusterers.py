from collections import defaultdict

import numpy as np

from .clustering import Cluster
from .preprocessing import Document


def _bertopic_labels(texts, embeddings):
    n = len(texts)
    if n < 4:
        return list(range(n))
    try:
        from bertopic import BERTopic
        from sklearn.feature_extraction.text import CountVectorizer
        import umap
        import hdbscan
    except ImportError:
        return list(range(n))

    n_neighbors = max(2, min(15, n - 1))
    n_components = max(2, min(5, n - 2))
    umap_model = umap.UMAP(
        n_neighbors=n_neighbors, n_components=n_components,
        metric="cosine", random_state=42, low_memory=True,
    )
    hdbscan_model = hdbscan.HDBSCAN(
        min_cluster_size=2, metric="euclidean", cluster_selection_method="eom",
    )
    vec = CountVectorizer(min_df=1, ngram_range=(1, 1))
    topic_model = BERTopic(
        umap_model=umap_model, hdbscan_model=hdbscan_model,
        vectorizer_model=vec, calculate_probabilities=False,
        verbose=False, language="multilingual",
    )
    try:
        topics, _ = topic_model.fit_transform(texts, embeddings=embeddings)
        return [int(t) for t in topics]
    except Exception:
        return list(range(n))


def _tfidf_svd(texts):
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.decomposition import TruncatedSVD

    vec = TfidfVectorizer(ngram_range=(1, 2), min_df=1, max_features=20000)
    sparse = vec.fit_transform(texts)
    n_comp = max(2, min(100, sparse.shape[1] - 1, sparse.shape[0] - 1))
    if n_comp < 2:
        return sparse.toarray().astype(np.float32)
    svd = TruncatedSVD(n_components=n_comp, random_state=42)
    return svd.fit_transform(sparse).astype(np.float32)


def _bucket(docs):
    out = defaultdict(list)
    for d in docs:
        out[(d.lang or "other", d.category or "other")].append(d)
    return out


def _assemble(buckets, clusterizer):
    out = []
    cid = 0
    for (lang, cat), bucket in buckets.items():
        if len(bucket) == 1:
            out.append(Cluster(id=f"c{cid:05d}", lang=lang, category=cat, docs=bucket))
            cid += 1
            continue
        labels = clusterizer(bucket)
        groups = defaultdict(list)
        for d, l in zip(bucket, labels):
            groups[int(l)].append(d)
        for group in groups.values():
            out.append(Cluster(id=f"c{cid:05d}", lang=lang, category=cat, docs=group))
            cid += 1
    out.sort(key=lambda c: (-c.size, c.lang, c.category))
    return out


def cluster_light(docs):
    def _go(bucket):
        texts = [d.display_text for d in bucket]
        emb = _tfidf_svd(texts)
        return _bertopic_labels(texts, emb)

    return _assemble(_bucket(docs), _go)


def cluster_base(docs, embedder):
    missing = [d for d in docs if d.embedding is None]
    if missing:
        embs = embedder.encode([d.display_text for d in missing])
        for d, e in zip(missing, embs):
            d.embedding = e.tolist()

    def _go(bucket):
        texts = [d.display_text for d in bucket]
        emb = np.array([d.embedding for d in bucket], dtype=np.float32)
        return _bertopic_labels(texts, emb)

    return _assemble(_bucket(docs), _go)
