import argparse

import sys
from pathlib import Path
_p = Path(__file__).resolve()
while _p != _p.parent and not (_p / "pipelines").exists():
    _p = _p.parent
sys.path.insert(0, str(_p))

import numpy as np
import pandas as pd
from sklearn.cluster import AgglomerativeClustering

from models.embedder import Embedder
from training._common.metrics import b_cubed, pairwise_prf


def _cosine_distance(mat):
    mat = mat / (np.linalg.norm(mat, axis=1, keepdims=True) + 1e-12)
    return np.clip(1.0 - mat @ mat.T, 0.0, 2.0)


def _cluster(distances, threshold):
    np.fill_diagonal(distances, 0.0)
    model = AgglomerativeClustering(
        n_clusters=None,
        metric="precomputed",
        linkage="average",
        distance_threshold=threshold,
    )
    return list(map(int, model.fit_predict(distances)))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--csv", required=True)
    p.add_argument("--thresholds", default="0.10,0.15,0.20,0.25,0.30,0.35,0.40,0.45,0.50")
    p.add_argument("--text-col", default="text")
    p.add_argument("--title-col", default="title")
    p.add_argument("--label-col", default="cluster_id")
    args = p.parse_args()

    df = pd.read_csv(args.csv).dropna(subset=[args.label_col])
    df = df.dropna(subset=[args.title_col, args.text_col], how="all")
    titles = df[args.title_col].fillna("").astype(str).tolist()
    bodies = df[args.text_col].fillna("").astype(str).tolist()
    texts = [f"{t}. {t}. {b}" if t and b else (t or b) for t, b in zip(titles, bodies)]

    label_to_id = {}
    gold = []
    for v in df[args.label_col].astype(str).tolist():
        if v not in label_to_id:
            label_to_id[v] = len(label_to_id)
        gold.append(label_to_id[v])

    print(f"Encoding {len(texts)} documents …")
    embs = Embedder().encode(texts)
    dist = _cosine_distance(embs)

    best = (None, -1.0)
    print(f"{'thr':>6} | {'pair P':>7} {'R':>7} {'F1':>7} | {'B3 P':>7} {'R':>7} {'F1':>7}")
    for thr_str in args.thresholds.split(","):
        thr = float(thr_str)
        pred = _cluster(dist.copy(), thr)
        pp, pr, pf = pairwise_prf(gold, pred)
        bp, br, bf = b_cubed(gold, pred)
        print(f"{thr:6.3f} | {pp:7.3f} {pr:7.3f} {pf:7.3f} | {bp:7.3f} {br:7.3f} {bf:7.3f}")
        if pf > best[1]:
            best = (thr, pf)
    print(f"\nBest pairwise F1: {best[1]:.3f} at threshold {best[0]:.3f}")


if __name__ == "__main__":
    main()
