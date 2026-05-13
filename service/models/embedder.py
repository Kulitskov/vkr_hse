import hashlib
import os
import threading
from pathlib import Path

import numpy as np

_FALLBACK_DIM = 256


def _find_weights_dir():
    p = Path(__file__).resolve()
    for parent in [p.parent] + list(p.parents):
        candidate = parent / "models_weights"
        if candidate.exists() and candidate.is_dir():
            return candidate
    return Path("models_weights")


WEIGHTS_DIR = Path(os.environ.get("WEIGHTS_DIR", str(_find_weights_dir())))
DEFAULT_MODEL_DIR = os.environ.get(
    "EMBEDDER_MODEL_DIR", str(WEIGHTS_DIR / "embedder")
)
DEFAULT_MODEL = os.environ.get(
    "EMBEDDER_MODEL", "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
)


def _detect_device():
    if os.environ.get("EMBEDDER_DEVICE"):
        return os.environ["EMBEDDER_DEVICE"]
    try:
        import torch

        if torch.cuda.is_available():
            return "cuda"
    except Exception:
        pass
    return "cpu"


class Embedder:
    _lock = threading.Lock()

    def __init__(self, model_name=DEFAULT_MODEL):
        self.model_name = model_name
        self.device = _detect_device()
        self._model = None
        self._fallback = False

    def _load(self):
        if self._model is not None or self._fallback:
            return
        with self._lock:
            if self._model is not None or self._fallback:
                return
            try:
                from sentence_transformers import SentenceTransformer

                local_dir = Path(DEFAULT_MODEL_DIR)
                src = str(local_dir) if local_dir.exists() and any(local_dir.iterdir()) else self.model_name
                self._model = SentenceTransformer(src, device=self.device)
            except Exception as exc:
                print(f"[embedder] falling back to hashing embedder: {exc}")
                self._fallback = True

    def encode(self, texts):
        if not texts:
            return np.zeros((0, _FALLBACK_DIM), dtype=np.float32)
        self._load()
        if self._fallback:
            return _hashing_encode(texts, _FALLBACK_DIM)
        emb = self._model.encode(
            texts,
            batch_size=64 if self.device == "cuda" else 32,
            show_progress_bar=False,
            convert_to_numpy=True,
            normalize_embeddings=False,
        )
        return emb.astype(np.float32)


def _hashing_encode(texts, dim):
    out = np.zeros((len(texts), dim), dtype=np.float32)
    for i, t in enumerate(texts):
        for tok in (t or "").lower().split():
            h = int(hashlib.md5(tok.encode("utf-8")).hexdigest(), 16)
            sign = 1.0 if (h & 1) else -1.0
            out[i, h % dim] += sign
    norms = np.linalg.norm(out, axis=1, keepdims=True) + 1e-12
    return out / norms
