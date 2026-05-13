import os
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from .data_loader import load
from .paths import WEIGHTS

warnings.filterwarnings("ignore")
os.environ.setdefault("TRANSFORMERS_VERBOSITY", "error")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")


def _split(df, n_train=None, n_test=None, seed=42):
    df = df.dropna(subset=["text", "category"]).copy()
    df["X"] = (df["title"].fillna("") + ". " + df["text"].fillna("")).str.strip()
    counts = df["category"].value_counts()
    keep = counts[counts >= 4].index
    df = df[df["category"].isin(keep)]

    if "split" in df.columns and {"train", "test"}.issubset(set(df["split"].unique())):
        tr = df[df["split"] == "train"]
        te = df[df["split"] == "test"]
        common = set(tr["category"]) & set(te["category"])
        tr = tr[tr["category"].isin(common)]
        te = te[te["category"].isin(common)]
        return tr["X"].tolist(), tr["category"].astype(str).tolist(), \
               te["X"].tolist(), te["category"].astype(str).tolist()

    from sklearn.model_selection import train_test_split

    n_train = n_train or 1500
    n_test = n_test or 500
    take = max(1, (n_train + n_test) // len(keep))
    df = df.groupby("category", group_keys=False).head(take + 50)
    if len(df) > n_train + n_test:
        df, _ = train_test_split(
            df, train_size=n_train + n_test, stratify=df["category"], random_state=seed
        )
    X_tr, X_te, y_tr, y_te = train_test_split(
        df["X"].tolist(), df["category"].astype(str).tolist(),
        test_size=min(n_test, len(df) // 4), random_state=seed, stratify=df["category"],
    )
    return X_tr, y_tr, X_te, y_te


def _f1(y_true, y_pred):
    from sklearn.metrics import f1_score, accuracy_score
    return (
        round(f1_score(y_true, y_pred, average="macro", zero_division=0), 3),
        round(accuracy_score(y_true, y_pred), 3),
    )


def _time_ms_per_1k(predict_fn, texts):
    n = len(texts)
    t0 = time.perf_counter()
    predict_fn(texts)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return round(elapsed_ms * (1000.0 / n), 0)


def run_logreg(X_tr, y_tr, X_te, y_te, timing_texts):
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import Pipeline

    pipe = Pipeline([
        ("tfidf", TfidfVectorizer(ngram_range=(1, 2), min_df=2, max_features=100_000)),
        ("clf", LogisticRegression(max_iter=2000, n_jobs=-1)),
    ])
    pipe.fit(X_tr, y_tr)
    f1, acc = _f1(y_te, pipe.predict(X_te))
    ms = _time_ms_per_1k(pipe.predict, timing_texts)
    return f1, acc, ms


def run_fasttext(X_tr, y_tr, X_te, y_te, timing_texts, lang):
    import fasttext
    import tempfile

    out_path = WEIGHTS / f"fasttext_clf_{lang}.bin"
    with tempfile.NamedTemporaryFile("w", encoding="utf-8", suffix=".txt", delete=False) as f:
        for x, y in zip(X_tr, y_tr):
            f.write(f"__label__{y} {x.replace(chr(10), ' ').strip()}\n")
        train_path = f.name

    model = fasttext.train_supervised(
        train_path, epoch=20, lr=0.5, wordNgrams=2, dim=100, verbose=0
    )
    model.save_model(str(out_path))

    def predict(texts):
        cleaned = [t.replace("\n", " ") for t in texts]
        labels, _ = model.predict(cleaned)
        return [l[0].replace("__label__", "") for l in labels]

    f1, acc = _f1(y_te, predict(X_te))
    ms = _time_ms_per_1k(predict, timing_texts)
    return f1, acc, ms


def _encode_bert(model_dir, texts, batch_size=32, max_len=128):
    from transformers import AutoModel, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(str(model_dir))
    model = AutoModel.from_pretrained(str(model_dir))
    model.eval()

    out = []
    with torch.no_grad():
        for i in range(0, len(texts), batch_size):
            batch = texts[i : i + batch_size]
            enc = tok(batch, padding=True, truncation=True, max_length=max_len, return_tensors="pt")
            h = model(**enc).last_hidden_state
            mask = enc["attention_mask"].unsqueeze(-1).float()
            mean = (h * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1)
            out.append(mean.cpu().numpy())
    return np.vstack(out).astype(np.float32)


def run_bert(X_tr, y_tr, X_te, y_te, timing_texts, lang):
    from sklearn.linear_model import LogisticRegression

    model_dir = WEIGHTS / ("rubert_tiny2" if lang == "ru" else "distilbert_base_uncased")
    print(f"  encoding train ({len(X_tr)}) with {model_dir.name} ...")
    Xtr = _encode_bert(model_dir, X_tr)
    print(f"  encoding test  ({len(X_te)}) ...")
    Xte = _encode_bert(model_dir, X_te)

    clf = LogisticRegression(max_iter=2000, n_jobs=-1)
    clf.fit(Xtr, y_tr)
    f1, acc = _f1(y_te, clf.predict(Xte))

    import joblib
    joblib.dump(clf, WEIGHTS / f"bert_lr_head_{lang}.joblib")

    def predict(texts):
        emb = _encode_bert(model_dir, texts)
        return clf.predict(emb)

    ms = _time_ms_per_1k(predict, timing_texts)
    return f1, acc, ms


_LABELS = {
    "ru": {
        "society": "общество и политика",
        "economy": "экономика и финансы",
        "technology": "технологии и компьютеры",
        "sports": "спорт",
        "entertainment": "развлечения и культура",
        "science": "наука и медицина",
        "other": "прочее",
        "not_news": "не новость, реклама или развлечение",
    },
    "en": {
        "society": "society and politics",
        "economy": "economy and finance",
        "technology": "technology and computers",
        "sports": "sports",
        "entertainment": "entertainment and culture",
        "science": "science and medicine",
        "other": "other",
        "not_news": "not news, advertisement or entertainment fluff",
    },
}


def run_zeroshot(X_te, y_te, timing_texts, lang, timing_subset=200):
    from transformers import pipeline

    model_dir = WEIGHTS / "xlmr_zeroshot"
    nli = pipeline(
        "zero-shot-classification", model=str(model_dir), tokenizer=str(model_dir),
        device=-1,
    )

    classes = sorted(set(y_te))
    label_map = _LABELS[lang]
    candidate_labels = [label_map.get(c, c) for c in classes]
    inv = {label_map.get(c, c): c for c in classes}

    template = ("Этот текст про: {}." if lang == "ru" else "This text is about: {}.")

    def predict(texts):
        out = []
        for r in nli(texts, candidate_labels=candidate_labels, hypothesis_template=template):
            out.append(inv[r["labels"][0]])
        return out

    print(f"  scoring zero-shot on {len(X_te)} test samples ...")
    f1, acc = _f1(y_te, predict(X_te))

    print(f"  timing zero-shot on {timing_subset} samples ...")
    sub = timing_texts[:timing_subset]
    t0 = time.perf_counter()
    predict(sub)
    el_ms = (time.perf_counter() - t0) * 1000.0
    ms_per_1k = round(el_ms * (1000.0 / timing_subset), 0)
    return f1, acc, ms_per_1k


def run_matrix(lang, n_timing=1000):
    df = load("classification", lang)
    X_tr, y_tr, X_te, y_te = _split(df)
    print(f"[{lang}] train={len(X_tr)}, test={len(X_te)}, classes={sorted(set(y_tr))}")

    timing_texts = (
        df["title"].fillna("") + ". " + df["text"].fillna("")
    ).head(n_timing).tolist()
    print(f"[{lang}] timing texts: {len(timing_texts)}")

    rows = []

    print("\n[1/4] LogReg + TF-IDF")
    f1, acc, ms = run_logreg(X_tr, y_tr, X_te, y_te, timing_texts)
    rows.append({"model": "LogReg",  "macro_f1": f1, "accuracy": acc, "ms_per_1k": ms})

    print("\n[2/4] FastText supervised")
    f1, acc, ms = run_fasttext(X_tr, y_tr, X_te, y_te, timing_texts, lang)
    rows.append({"model": "FastText", "macro_f1": f1, "accuracy": acc, "ms_per_1k": ms})

    print(f"\n[3/4] {'RuBERT-tiny2' if lang == 'ru' else 'DistilBERT'} embeddings + LogReg")
    f1, acc, ms = run_bert(X_tr, y_tr, X_te, y_te, timing_texts, lang)
    rows.append({"model": "RuBert" if lang == "ru" else "DistilBERT",
                 "macro_f1": f1, "accuracy": acc, "ms_per_1k": ms})

    print("\n[4/4] Zero-shot multilingual-MiniLMv2-NLI")
    f1, acc, ms = run_zeroshot(X_te, y_te, timing_texts, lang)
    rows.append({"model": "Zero-shot (XLM-R)", "macro_f1": f1, "accuracy": acc, "ms_per_1k": ms})

    out = pd.DataFrame(rows)
    csv_path = WEIGHTS / f"classification_matrix_{lang}.csv"
    out.to_csv(csv_path, index=False)
    print(f"\n[{lang}] saved → {csv_path}")
    return out


if __name__ == "__main__":
    import sys

    lang = sys.argv[1] if len(sys.argv) > 1 else "ru"
    df = run_matrix(lang)
    print("\n" + df.to_markdown(index=False))
