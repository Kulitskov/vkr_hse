import json
from pathlib import Path

import numpy as np

from .preprocessing import Document
from models.embedder import Embedder

_DATA = Path(__file__).resolve().parent.parent / "data" / "categories.json"


def _load_anchors():
    cfg = json.loads(_DATA.read_text(encoding="utf-8"))
    cats = cfg["categories"]
    anchors = cfg["anchors"]
    return cats, [anchors[c] for c in cats]


class ZeroShotCategorizer:
    def __init__(self, embedder=None):
        self.embedder = embedder or Embedder()
        cats, anchor_lists = _load_anchors()
        self.categories = cats
        flat = [a for lst in anchor_lists for a in lst]
        flat_emb = self.embedder.encode(flat)
        self.anchor_embs = []
        i = 0
        for lst in anchor_lists:
            chunk = flat_emb[i : i + len(lst)]
            i += len(lst)
            self.anchor_embs.append(chunk.mean(axis=0))
        self.anchor_matrix = np.vstack(self.anchor_embs)
        self.anchor_matrix /= np.linalg.norm(self.anchor_matrix, axis=1, keepdims=True) + 1e-12

    def assign(self, docs):
        if not docs:
            return docs
        missing = [d for d in docs if d.embedding is None]
        if missing:
            embs = self.embedder.encode([d.display_text for d in missing])
            for d, e in zip(missing, embs):
                d.embedding = e.tolist()

        mat = np.array([d.embedding for d in docs], dtype=np.float32)
        mat /= np.linalg.norm(mat, axis=1, keepdims=True) + 1e-12
        sim = mat @ self.anchor_matrix.T
        best = sim.argmax(axis=1)
        for d, idx, row in zip(docs, best, sim):
            if not d.category:
                d.category = self.categories[idx] if row[idx] > 0.10 else "other"
        return docs


def classify(docs, categorizer=None):
    return (categorizer or ZeroShotCategorizer()).assign(docs)
