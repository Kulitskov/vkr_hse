from pathlib import Path

import numpy as np

from .preprocessing import Document
from models.embedder import WEIGHTS_DIR


class FastTextCategorizer:
    def __init__(self):
        self.models = {}
        try:
            import fasttext
        except ImportError:
            return
        for lang in ("ru", "en"):
            path = Path(WEIGHTS_DIR) / f"fasttext_clf_{lang}.bin"
            if path.exists():
                try:
                    self.models[lang] = fasttext.load_model(str(path))
                except Exception as exc:
                    print(f"[FastTextCategorizer] failed to load {path}: {exc}")

    @property
    def available(self):
        return bool(self.models)

    def assign(self, docs):
        by_lang = {}
        for i, d in enumerate(docs):
            if d.category:
                continue
            by_lang.setdefault(d.lang or "", []).append((i, d))

        for lang, items in by_lang.items():
            model = self.models.get(lang)
            if model is None:
                for _, d in items:
                    d.category = "other"
                continue
            texts = [d.display_text.replace("\n", " ").strip() or " " for _, d in items]
            try:
                labels_batch, _ = model.predict(texts)
            except Exception:
                for _, d in items:
                    d.category = "other"
                continue
            for (_, d), labels in zip(items, labels_batch):
                d.category = labels[0].replace("__label__", "") if labels else "other"
        return docs


class BERTCategorizer:
    _MODEL_DIRS = {"ru": "rubert_tiny2", "en": "distilbert_base_uncased"}

    def __init__(self):
        self._encoders = {}
        self._heads = {}
        try:
            import joblib
        except ImportError:
            return
        for lang in ("ru", "en"):
            head_path = Path(WEIGHTS_DIR) / f"bert_lr_head_{lang}.joblib"
            if head_path.exists():
                try:
                    self._heads[lang] = joblib.load(head_path)
                except Exception as exc:
                    print(f"[BERTCategorizer] failed to load {head_path}: {exc}")

    @property
    def available(self):
        return bool(self._heads)

    def _get_encoder(self, lang):
        if lang in self._encoders:
            return self._encoders[lang]
        subdir = self._MODEL_DIRS.get(lang)
        if subdir is None:
            return None
        model_dir = Path(WEIGHTS_DIR) / subdir
        if not model_dir.exists():
            return None
        try:
            from transformers import AutoModel, AutoTokenizer
            import torch
        except ImportError:
            return None
        device = "cuda" if torch.cuda.is_available() else "cpu"
        tok = AutoTokenizer.from_pretrained(str(model_dir))
        model = AutoModel.from_pretrained(str(model_dir)).to(device).eval()
        self._encoders[lang] = (tok, model, device)
        return self._encoders[lang]

    def _encode(self, texts, lang):
        enc = self._get_encoder(lang)
        if enc is None:
            return None
        import torch

        tok, model, device = enc
        out = []
        bs = 64 if device == "cuda" else 16
        with torch.no_grad():
            for i in range(0, len(texts), bs):
                batch = texts[i : i + bs]
                e = tok(batch, padding=True, truncation=True, max_length=128, return_tensors="pt").to(device)
                h = model(**e).last_hidden_state
                mask = e["attention_mask"].unsqueeze(-1).float()
                mean = (h * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1)
                out.append(mean.cpu().numpy())
        return np.vstack(out).astype(np.float32) if out else np.zeros((0, 1), dtype=np.float32)

    def assign(self, docs):
        by_lang = {}
        for i, d in enumerate(docs):
            if d.category:
                continue
            by_lang.setdefault(d.lang or "", []).append((i, d))

        for lang, items in by_lang.items():
            head = self._heads.get(lang)
            if head is None:
                for _, d in items:
                    d.category = "other"
                continue
            texts = [d.display_text for _, d in items]
            embs = self._encode(texts, lang)
            if embs is None or len(embs) != len(items):
                for _, d in items:
                    d.category = "other"
                continue
            preds = head.predict(embs)
            for (_, d), pred in zip(items, preds):
                d.category = str(pred)
        return docs
