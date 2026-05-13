import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

from .data_loader import load
from .metrics import pairwise_prf, b_cubed
from .paths import WEIGHTS, DATA_PROCESSED

warnings.filterwarnings("ignore")


def encode_tfidf(texts):
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.decomposition import TruncatedSVD

    vec = TfidfVectorizer(ngram_range=(1, 2), min_df=1, max_features=20000)
    sparse = vec.fit_transform(texts)
    svd = TruncatedSVD(n_components=min(100, sparse.shape[1] - 1), random_state=42)
    dense = svd.fit_transform(sparse).astype(np.float32)

    def fn(new_texts):
        return svd.transform(vec.transform(new_texts)).astype(np.float32)

    return dense, fn


def encode_fasttext(texts, lang):
    import fasttext
    import tempfile

    out_path = WEIGHTS / f"fasttext_skipgram_{lang}.bin"
    with tempfile.NamedTemporaryFile("w", encoding="utf-8", suffix=".txt", delete=False) as f:
        for t in texts:
            t = t.replace("\n", " ").strip()
            if t:
                f.write(t + "\n")
        tmp_path = f.name

    model = fasttext.train_unsupervised(
        tmp_path, model="skipgram", dim=100, epoch=5, minCount=2, verbose=0
    )
    model.save_model(str(out_path))

    def encode(batch):
        return np.array([model.get_sentence_vector(t.replace("\n", " ")) for t in batch],
                        dtype=np.float32)

    return encode(texts), encode


def encode_sbert(texts):
    from models.embedder import Embedder

    emb = Embedder()

    def encode(batch):
        return emb.encode(batch)

    return encode(texts), encode


def cluster_kmeans(X, k):
    from sklearn.cluster import KMeans
    return KMeans(n_clusters=k, n_init=5, random_state=42).fit_predict(X)


def cluster_slink(X, k):
    from sklearn.cluster import AgglomerativeClustering
    Xn = X / (np.linalg.norm(X, axis=1, keepdims=True) + 1e-12)
    dist = np.clip(1.0 - Xn @ Xn.T, 0.0, 2.0)
    np.fill_diagonal(dist, 0.0)
    return AgglomerativeClustering(
        n_clusters=k, metric="precomputed", linkage="single"
    ).fit_predict(dist)


def cluster_hdbscan(X):
    import hdbscan
    return hdbscan.HDBSCAN(min_cluster_size=2, metric="euclidean").fit_predict(X)


def cluster_bertopic(texts, embeddings):
    from bertopic import BERTopic
    from sklearn.feature_extraction.text import CountVectorizer

    n = len(texts)
    n_neighbors = max(2, min(15, n - 1))
    n_components = max(2, min(5, n - 2))
    vectorizer = CountVectorizer(min_df=1, ngram_range=(1, 1))

    import umap
    import hdbscan

    umap_model = umap.UMAP(
        n_neighbors=n_neighbors, n_components=n_components, metric="cosine",
        random_state=42, low_memory=True,
    )
    hdbscan_model = hdbscan.HDBSCAN(
        min_cluster_size=2, metric="euclidean", cluster_selection_method="eom",
        prediction_data=False,
    )
    topic_model = BERTopic(
        umap_model=umap_model, hdbscan_model=hdbscan_model,
        vectorizer_model=vectorizer, calculate_probabilities=False,
        verbose=False, language="multilingual",
    )
    topics, _ = topic_model.fit_transform(texts, embeddings=embeddings)
    return np.array(topics)


def _safe_metric(gold, pred):
    pred = list(pred)
    next_id = max((int(p) for p in pred if p >= 0), default=-1) + 1
    out = []
    for p in pred:
        p = int(p)
        if p >= 0:
            out.append(p)
        else:
            out.append(next_id)
            next_id += 1
    _, _, pf = pairwise_prf(gold, out)
    _, _, bf = b_cubed(gold, out)
    return pf, bf


def _time_ms(fn, *args, **kwargs):
    t0 = time.perf_counter()
    fn(*args, **kwargs)
    return (time.perf_counter() - t0) * 1000.0


def _pair_f1_from_labels(labels, pairs_df, id2idx):
    from sklearn.metrics import f1_score, accuracy_score

    y_true = []
    y_pred = []
    for _, r in pairs_df.iterrows():
        i = id2idx.get(r["first_id"])
        j = id2idx.get(r["second_id"])
        if i is None or j is None:
            continue
        li, lj = int(labels[i]), int(labels[j])
        same = 1 if (li == lj and li >= 0 and lj >= 0) else 0
        y_true.append(int(r["gold_same"]))
        y_pred.append(same)
    if not y_true:
        return float("nan"), float("nan")
    return (
        round(f1_score(y_true, y_pred, pos_label=1, zero_division=0), 3),
        round(accuracy_score(y_true, y_pred), 3),
    )


def _full_metrics(labels, embeddings, gold_cluster_ids, pairs_df, id2idx):
    from sklearn.metrics import (
        normalized_mutual_info_score,
        adjusted_rand_score,
        silhouette_score,
    )

    pf, acc = _pair_f1_from_labels(labels, pairs_df, id2idx)

    labels_part = labels.astype(int).copy()
    next_id = int(labels_part.max()) + 1 if (labels_part >= 0).any() else 0
    for i in range(len(labels_part)):
        if labels_part[i] < 0:
            labels_part[i] = next_id
            next_id += 1
    nmi = round(normalized_mutual_info_score(gold_cluster_ids, labels_part), 3)
    ari = round(adjusted_rand_score(gold_cluster_ids, labels_part), 3)

    sil = float("nan")
    mask = labels >= 0
    if mask.sum() >= 2:
        sub_labels = labels[mask]
        sub_emb = embeddings[mask]
        uniq, counts = np.unique(sub_labels, return_counts=True)
        if len(uniq) >= 2 and (counts >= 2).sum() >= 2:
            try:
                sil = round(float(silhouette_score(sub_emb, sub_labels, metric="cosine")), 3)
            except Exception:
                sil = float("nan")

    noise_pct = round(100.0 * float((labels < 0).sum()) / max(1, len(labels)), 1)

    return {
        "pair_f1": pf,
        "pair_acc": acc,
        "nmi": nmi,
        "ari": ari,
        "silhouette": sil,
        "noise_pct": noise_pct,
    }


def run_matrix(lang, n_timing=1000, max_docs=3000):
    docs_df = load("clustering", lang)
    pairs_df = pd.read_parquet(DATA_PROCESSED / f"clustering_pairs_{lang}.parquet")

    if len(docs_df) > max_docs:
        docs_df = docs_df.sample(n=max_docs, random_state=42).reset_index(drop=True)
    keep_ids = set(docs_df["id"])
    pairs_df = pairs_df[pairs_df["first_id"].isin(keep_ids) & pairs_df["second_id"].isin(keep_ids)]
    id2idx = {d: i for i, d in enumerate(docs_df["id"].tolist())}

    cid_map = {}
    gold_cluster_ids = []
    for c in docs_df["cluster_id"].astype(str):
        cid_map.setdefault(c, len(cid_map))
        gold_cluster_ids.append(cid_map[c])

    texts = (docs_df["title"].fillna("") + ". " + docs_df["text"].fillna("")).tolist()
    cls_df = load("classification", lang)
    timing_texts = (
        cls_df["title"].fillna("") + ". " + cls_df["text"].fillna("")
    ).head(n_timing).tolist()

    k_true = max(2, docs_df["cluster_id"].nunique())
    print(f"[{lang}] docs={len(docs_df):,}  pairs={len(pairs_df):,}  "
          f"OK={(pairs_df.gold_same == 1).sum():,}  k≈{k_true}  timing={len(timing_texts)}")

    print(f"[{lang}] encoding TF-IDF ...")
    tfidf_emb, tfidf_fn = encode_tfidf(texts + timing_texts)
    print(f"[{lang}] encoding FastText ...")
    ft_emb, ft_fn = encode_fasttext(texts + timing_texts, lang)
    print(f"[{lang}] encoding SBERT ...")
    sb_emb, sb_fn = encode_sbert(texts + timing_texts)
    reps = {"TF-IDF": (tfidf_emb, tfidf_fn),
            "FastText": (ft_emb, ft_fn),
            "SBERT": (sb_emb, sb_fn)}

    rows = []
    for rep_name, (full_emb, encode_fn) in reps.items():
        doc_emb = full_emb[: len(texts)]
        for algo_name in ("KMeans", "SLINK", "HDBSCAN", "BERTopic"):
            try:
                if algo_name == "KMeans":
                    labels = cluster_kmeans(doc_emb, k_true)
                elif algo_name == "SLINK":
                    labels = cluster_slink(doc_emb, k_true)
                elif algo_name == "HDBSCAN":
                    labels = cluster_hdbscan(doc_emb)
                elif algo_name == "BERTopic":
                    labels = cluster_bertopic(texts, doc_emb)
                m = _full_metrics(np.asarray(labels), doc_emb, gold_cluster_ids, pairs_df, id2idx)

                def _full():
                    e = encode_fn(timing_texts)
                    if algo_name == "KMeans":
                        cluster_kmeans(e, min(k_true, max(2, len(timing_texts) // 5)))
                    elif algo_name == "SLINK":
                        cluster_slink(e, min(k_true, max(2, len(timing_texts) // 5)))
                    elif algo_name == "HDBSCAN":
                        cluster_hdbscan(e)
                    elif algo_name == "BERTopic":
                        cluster_bertopic(timing_texts, e)

                ms = _time_ms(_full)
                rows.append({
                    "rep": rep_name, "algo": algo_name,
                    "pair_f1": m["pair_f1"], "pair_acc": m["pair_acc"],
                    "nmi": m["nmi"], "ari": m["ari"],
                    "silhouette": m["silhouette"], "noise_pct": m["noise_pct"],
                    "ms_per_1k": round(ms, 0),
                })
                print(f"  {rep_name:8s} × {algo_name:9s} | "
                      f"pF1={m['pair_f1']:.3f} | NMI={m['nmi']:.3f} | "
                      f"ARI={m['ari']:.3f} | sil={m['silhouette']!s:>6} | "
                      f"noise={m['noise_pct']:>4.1f}% | {ms:6.0f} ms/1k")
            except Exception as e:
                rows.append({
                    "rep": rep_name, "algo": algo_name,
                    "pair_f1": float("nan"), "pair_acc": float("nan"),
                    "nmi": float("nan"), "ari": float("nan"),
                    "silhouette": float("nan"), "noise_pct": float("nan"),
                    "ms_per_1k": float("nan"), "error": str(e)[:80],
                })
                print(f"  {rep_name} × {algo_name}: FAILED — {e!s}"[:120])

    out = pd.DataFrame(rows)
    csv_path = WEIGHTS / f"clustering_matrix_{lang}.csv"
    out.to_csv(csv_path, index=False)
    print(f"\n[{lang}] saved → {csv_path}")
    return out


if __name__ == "__main__":
    import sys

    lang = sys.argv[1] if len(sys.argv) > 1 else "ru"
    df = run_matrix(lang)
    print("\n" + df.to_markdown(index=False))
