import argparse
from collections import defaultdict

import sys
from pathlib import Path
_p = Path(__file__).resolve()
while _p != _p.parent and not (_p / "pipelines").exists():
    _p = _p.parent
sys.path.insert(0, str(_p))

import numpy as np
import pandas as pd

from models.embedder import Embedder


def _select_centroid(embs):
    embs = embs / (np.linalg.norm(embs, axis=1, keepdims=True) + 1e-12)
    centroid = embs.mean(axis=0)
    centroid /= np.linalg.norm(centroid) + 1e-12
    return int(np.argmax(embs @ centroid))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--csv", required=True)
    args = p.parse_args()

    df = pd.read_csv(args.csv)
    if "cluster_id" not in df.columns:
        raise SystemExit("Need a `cluster_id` column.")

    embedder = Embedder()
    titles = df["title"].fillna("").astype(str).tolist()
    bodies = df["text"].fillna("").astype(str).tolist() if "text" in df else [""] * len(df)
    texts = [f"{t}. {t}. {b}" if t and b else (t or b) for t, b in zip(titles, bodies)]
    embs = embedder.encode(texts)

    by_cluster = defaultdict(list)
    for i, c in enumerate(df["cluster_id"].astype(str).tolist()):
        by_cluster[c].append(i)

    correct = total = 0
    rouge_scores = []
    rouge = None
    try:
        from rouge_score import rouge_scorer

        rouge = rouge_scorer.RougeScorer(["rouge1"], use_stemmer=False)
    except ImportError:
        pass

    for ids in by_cluster.values():
        if len(ids) < 2:
            continue
        idx = _select_centroid(embs[ids])
        chosen_row = ids[idx]

        if "is_gold_headline" in df.columns:
            gold_idxs = [i for i in ids if df.at[i, "is_gold_headline"] == 1]
            if gold_idxs:
                total += 1
                if chosen_row in gold_idxs:
                    correct += 1

        if rouge is not None and "gold_headline" in df.columns:
            gold_text = str(df.at[ids[0], "gold_headline"])
            score = rouge.score(gold_text, titles[chosen_row])["rouge1"].fmeasure
            rouge_scores.append(score)

    if total:
        print(f"Centroid top-1 accuracy: {correct}/{total} = {correct / total:.3f}")
    else:
        print("No `is_gold_headline` labels found — skipped accuracy.")
    if rouge_scores:
        avg = sum(rouge_scores) / len(rouge_scores)
        print(f"Average ROUGE-1 vs gold_headline ({len(rouge_scores)} clusters): {avg:.3f}")
    elif rouge is None:
        print("Install `rouge-score` to compute ROUGE.")


if __name__ == "__main__":
    main()
