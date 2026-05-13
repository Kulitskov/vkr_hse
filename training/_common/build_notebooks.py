import json
import textwrap
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def md(*lines):
    return {"cell_type": "markdown", "metadata": {}, "source": "\n".join(lines)}


def code(src):
    return {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": textwrap.dedent(src).strip("\n"),
    }


def notebook(*cells):
    return {
        "cells": list(cells),
        "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python", "version": "3"},
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }


def write(path, nb):
    p = ROOT / path
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(nb, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"wrote {path}")


_BOOTSTRAP = """\
# Make the project root importable from anywhere this notebook is launched.
import sys
from pathlib import Path

ROOT = Path.cwd()
while ROOT != ROOT.parent and not (ROOT / "pipelines").exists():
    ROOT = ROOT.parent
sys.path.insert(0, str(ROOT))
print("project root:", ROOT)
"""


def _download_classification_ru():
    return notebook(
        md(
            "# Загрузка данных — классификация (RU)",
            "",
            "Готовит датасет для обучения классификатора по 7 категориям.",
            "Записывает результат в `data/processed/classification_ru.parquet` —",
            "оттуда читают все training-ноутбуки этой папки.",
        ),
        code(_BOOTSTRAP),
        md("## Источник данных", "",
           "Сначала пробуем открытый русскоязычный датасет с HuggingFace. ",
           "Если он недоступен — синтезируем компактный корпус из шаблонов",
           "(`training/_common/synth.py`); этого хватает, чтобы обучить",
           "не-тривиальный baseline и проверить пайплайн."),
        code("""
            from training._common.paths import processed_path
            from training._common import synth
            import pandas as pd

            OUT = processed_path("classification", "ru")
            print("target path:", OUT)
        """),
        code("""
            rows = None
            try:
                from datasets import load_dataset
                ds = load_dataset("data-silence/rus_news_classifier", split="train")
                # Numeric labels (0..10) → our 7 categories. The mapping was
                # inferred from inspecting examples per class.
                LABEL_MAP = {
                    0: "other", 1: "society", 2: "society", 3: "science",
                    4: "entertainment", 5: "science", 6: "society",
                    7: "technology", 8: "entertainment", 9: "sports",
                    10: "entertainment",
                }
                kept = []
                for i, ex in enumerate(ds):
                    text = ex.get("news") or ""
                    if not text:
                        continue
                    title = text.split(".")[0][:120].strip()
                    kept.append({
                        "id": str(i),
                        "title": title,
                        "text": text,
                        "lang": "ru",
                        "category": LABEL_MAP.get(int(ex["labels"]), "other"),
                        "cluster_id": "",
                        "is_headline": 0,
                        "gold_headline": "",
                    })
                rows = kept[:5000]
                print(f"using HuggingFace data: {len(rows)} rows")
            except Exception as exc:
                print(f"HuggingFace download failed ({exc!s}); falling back to synthetic corpus")
        """),
        code("""
            if rows is None:
                rows = synth.generate("ru", copies_per_topic=20, seed=42)
                print(f"synthesised {len(rows)} rows")
        """),
        code("""
            df = pd.DataFrame(rows)
            df.to_parquet(OUT, index=False)
            print(f"saved {len(df):,} rows → {OUT}")
            df.head()
        """),
        code("""
            df["category"].value_counts()
        """),
    )


def _download_classification_en():
    return notebook(
        md("# Data download — classification (EN)", "",
           "Prepares a labelled corpus for the 7-class English classifier.",
           "Result goes to `data/processed/classification_en.parquet`."),
        code(_BOOTSTRAP),
        md("## Source", "",
           "Default: AG News from HuggingFace, mapped onto our 7-category scheme.",
           "Fallback: synthetic templates."),
        code("""
            from training._common.paths import processed_path
            from training._common import synth
            import pandas as pd

            OUT = processed_path("classification", "en")
            print("target path:", OUT)
        """),
        code("""
            rows = None
            try:
                from datasets import load_dataset
                ds = load_dataset("ag_news", split="train")
                # AG News labels: 0=World, 1=Sports, 2=Business, 3=Sci/Tech.
                AG_MAP = {0: "society", 1: "sports", 2: "economy", 3: "technology"}
                rows = []
                for i, ex in enumerate(ds):
                    rows.append({
                        "id": str(i),
                        "title": ex["text"].split(".")[0][:120],
                        "text": ex["text"],
                        "lang": "en",
                        "category": AG_MAP.get(int(ex["label"]), "other"),
                        "cluster_id": "",
                        "is_headline": 0,
                        "gold_headline": "",
                    })
                rows = rows[:8000]
                print(f"using AG News: {len(rows)} rows")
            except Exception as exc:
                print(f"AG News download failed ({exc!s}); falling back to synthetic corpus")
        """),
        code("""
            if rows is None:
                rows = synth.generate("en", copies_per_topic=20, seed=42)
                print(f"synthesised {len(rows)} rows")
        """),
        code("""
            df = pd.DataFrame(rows)
            df.to_parquet(OUT, index=False)
            print(f"saved {len(df):,} rows → {OUT}")
            df.head()
        """),
        code("""
            df["category"].value_counts()
        """),
    )


def _download_clustering(lang):
    title_ru = "Загрузка данных — кластеризация" if lang == "ru" else "Data download — clustering"
    msg_ru = ("Готовит размеченный по кластерам корпус. Используется тем же набором "
              "training-ноутбуков для оценки и для подбора порога.")
    msg_en = ("Prepares a cluster-labelled corpus shared by every clustering training "
              "notebook in this folder (threshold tuning, evaluation, fine-tuning).")
    return notebook(
        md(f"# {title_ru} ({lang.upper()})", "", msg_ru if lang == "ru" else msg_en),
        code(_BOOTSTRAP),
        code(f"""
            from training._common.paths import processed_path
            from training._common import synth
            import pandas as pd

            OUT = processed_path("clustering", "{lang}")
            print("target path:", OUT)
        """),
        md(("## Данные" if lang == "ru" else "## Data"), "",
           ("Открытого компактного корпуса с готовой кластерной разметкой "
            "под рукой нет — используем синтетический генератор. Каждый "
            "«сюжет» представлен 3–5 пересказами одной новости."
            if lang == "ru" else
            "There is no compact public news corpus with ready-made cluster "
            "labels — we use the synthetic generator instead. Every topic is "
            "represented by 3–5 paraphrases of the same story.")),
        code(f"""
            rows = synth.generate("{lang}", copies_per_topic=4, seed=7)
            df = pd.DataFrame(rows)
            df.to_parquet(OUT, index=False)
            print(f"saved {{len(df):,}} rows → {{OUT}}")
            df.head()
        """),
        code("""
            df.groupby("cluster_id").size().describe()
        """),
    )


def _download_headlines(lang):
    task_label = "выбор/генерация заголовков" if lang == "ru" else "headline selection/generation"
    return notebook(
        md(f"# {'Загрузка данных' if lang == 'ru' else 'Data download'} — "
           f"{task_label} ({lang.upper()})", "",
           "Использует те же кластеры, что и `clustering/01_download.ipynb`, "
           "плюс колонки `is_headline` и `gold_headline`."
           if lang == "ru" else
           "Reuses the same clusters as `clustering/01_download.ipynb`, "
           "with the `is_headline` and `gold_headline` columns."),
        code(_BOOTSTRAP),
        code(f"""
            from training._common.paths import processed_path
            from training._common import synth
            import pandas as pd

            OUT_SEL = processed_path("headline_selection", "{lang}")
            OUT_GEN = processed_path("headline_generation", "{lang}")
            print("targets:", OUT_SEL, OUT_GEN)
        """),
        code(f"""
            rows = synth.generate("{lang}", copies_per_topic=5, seed=11)
            df = pd.DataFrame(rows)

            # headline_selection — все колонки шаблона
            df.to_parquet(OUT_SEL, index=False)
            print(f"selection: {{len(df):,}} rows → {{OUT_SEL}}")

            # headline_generation — пары (text, headline) от каждого документа
            gen = df.assign(headline=df["gold_headline"])
            gen.to_parquet(OUT_GEN, index=False)
            print(f"generation: {{len(gen):,}} rows → {{OUT_GEN}}")
            df.head()
        """),
    )


def _train_classification_tfidf(lang):
    return notebook(
        md(f"# Обучение классификатора — TF-IDF + Logistic Regression ({lang.upper()})"
           if lang == "ru" else
           f"# Train classifier — TF-IDF + Logistic Regression ({lang.upper()})", "",
           ("Читает `data/processed/classification_" + lang + ".parquet`, "
            "обучает TF-IDF + LR, сохраняет в "
            "`models_weights/classifier_" + lang + ".joblib`."
            if lang == "ru" else
            "Reads `data/processed/classification_" + lang + ".parquet`, "
            "trains TF-IDF + LR, saves to "
            "`models_weights/classifier_" + lang + ".joblib`.")),
        code(_BOOTSTRAP),
        code(f"""
            from training._common.data_loader import load
            from training._common.paths import WEIGHTS

            df = load("classification", "{lang}")
            print(df.shape)
            df["category"].value_counts()
        """),
        code("""
            from sklearn.feature_extraction.text import TfidfVectorizer
            from sklearn.linear_model import LogisticRegression
            from sklearn.pipeline import Pipeline
            from sklearn.model_selection import train_test_split
            from sklearn.metrics import classification_report, f1_score

            texts = (df["title"].fillna("") + ". " + df["text"].fillna("")).tolist()
            labels = df["category"].astype(str).tolist()

            X_tr, X_te, y_tr, y_te = train_test_split(
                texts, labels, test_size=0.2, random_state=42, stratify=labels
            )

            pipe = Pipeline([
                ("tfidf", TfidfVectorizer(ngram_range=(1, 2), min_df=2, max_features=100_000)),
                ("clf", LogisticRegression(max_iter=2000, n_jobs=-1)),
            ])
            pipe.fit(X_tr, y_tr)

            preds = pipe.predict(X_te)
            print(classification_report(y_te, preds, zero_division=0))
            print(f"macro F1: {f1_score(y_te, preds, average='macro', zero_division=0):.3f}")
        """),
        code(f"""
            import joblib
            OUT = WEIGHTS / "classifier_{lang}.joblib"
            OUT.parent.mkdir(parents=True, exist_ok=True)
            joblib.dump(pipe, OUT)
            print("saved →", OUT)
        """),
        md("### Использование в runtime"
           if lang == "ru" else "### Use it from the runtime", "",
           "```python",
           "from models.classifier import TrainedCategorizer",
           f'cat = TrainedCategorizer.load("models_weights/classifier_{lang}.joblib")',
           'cat.predict(["новый текст"])' if lang == "ru" else 'cat.predict(["new text"])',
           "```"),
    )


def _train_classification_chars(lang):
    return notebook(
        md(f"# Альтернативная модель — char n-grams + LR ({lang.upper()})"
           if lang == "ru" else
           f"# Alt model — char n-grams + LR ({lang.upper()})", "",
           ("Читает тот же `data/processed/classification_" + lang +
            ".parquet`, что и предыдущий ноутбук — пример того, что новая "
            "модель добавляется как новый файл, а не как новый пайплайн."
            if lang == "ru" else
            "Reads the same `data/processed/classification_" + lang +
            ".parquet` — illustration that swapping models is a new "
            "notebook, not a new pipeline.")),
        code(_BOOTSTRAP),
        code(f"""
            from training._common.data_loader import load
            from training._common.paths import WEIGHTS

            df = load("classification", "{lang}")
            print(df.shape)
        """),
        code("""
            from sklearn.feature_extraction.text import TfidfVectorizer
            from sklearn.linear_model import LogisticRegression
            from sklearn.pipeline import Pipeline
            from sklearn.model_selection import train_test_split
            from sklearn.metrics import f1_score

            texts = (df["title"].fillna("") + ". " + df["text"].fillna("")).tolist()
            labels = df["category"].astype(str).tolist()
            X_tr, X_te, y_tr, y_te = train_test_split(
                texts, labels, test_size=0.2, random_state=42, stratify=labels
            )
            pipe = Pipeline([
                ("tfidf", TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5),
                                           min_df=2, max_features=200_000)),
                ("clf", LogisticRegression(max_iter=2000, n_jobs=-1, C=1.0)),
            ])
            pipe.fit(X_tr, y_tr)
            preds = pipe.predict(X_te)
            print(f"macro F1: {f1_score(y_te, preds, average='macro', zero_division=0):.3f}")
        """),
        code(f"""
            import joblib
            OUT = WEIGHTS / "classifier_{lang}_chars.joblib"
            joblib.dump(pipe, OUT)
            print("saved →", OUT)
        """),
    )


def _train_clustering(lang):
    return notebook(
        md(f"# Подбор порога кластеризации ({lang.upper()})"
           if lang == "ru" else
           f"# Tune clustering threshold ({lang.upper()})", "",
           ("Читает `data/processed/clustering_" + lang + ".parquet`, "
            "перебирает порог `distance_threshold` и печатает pairwise + B³ "
            "метрики. Лучший порог стоит вписать в `pipelines/pipeline.py`."
            if lang == "ru" else
            "Reads `data/processed/clustering_" + lang + ".parquet`, sweeps "
            "the agglomerative threshold and prints pairwise + B³ metrics.")),
        code(_BOOTSTRAP),
        code(f"""
            from training._common.data_loader import load
            from training._common.metrics import pairwise_prf, b_cubed
            from models.embedder import Embedder
            import numpy as np
            from sklearn.cluster import AgglomerativeClustering

            df = load("clustering", "{lang}")
            print(df.shape)
        """),
        code("""
            titles = df["title"].fillna("").astype(str).tolist()
            bodies = df["text"].fillna("").astype(str).tolist()
            texts = [f"{t}. {t}. {b}" if t and b else (t or b) for t, b in zip(titles, bodies)]

            embedder = Embedder()
            embs = embedder.encode(texts)
            embs = embs / (np.linalg.norm(embs, axis=1, keepdims=True) + 1e-12)
            dist = np.clip(1.0 - embs @ embs.T, 0.0, 2.0)
            print("distance matrix shape:", dist.shape)
        """),
        code("""
            label_map = {}
            gold = []
            for c in df["cluster_id"].astype(str):
                label_map.setdefault(c, len(label_map))
                gold.append(label_map[c])

            best = (None, -1.0)
            print(f"{'thr':>6} | {'pair P':>7} {'R':>7} {'F1':>7} | {'B3 P':>7} {'R':>7} {'F1':>7}")
            for thr in [0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.45, 0.50]:
                d = dist.copy()
                np.fill_diagonal(d, 0.0)
                model = AgglomerativeClustering(
                    n_clusters=None, metric="precomputed", linkage="average",
                    distance_threshold=thr,
                )
                pred = list(map(int, model.fit_predict(d)))
                pp, pr, pf = pairwise_prf(gold, pred)
                bp, br, bf = b_cubed(gold, pred)
                print(f"{thr:6.3f} | {pp:7.3f} {pr:7.3f} {pf:7.3f} | {bp:7.3f} {br:7.3f} {bf:7.3f}")
                if pf > best[1]:
                    best = (thr, pf)
            print("best:", best)
        """),
    )


def _train_headline_selection(lang):
    return notebook(
        md(f"# Оценка centroid-title ({lang.upper()})"
           if lang == "ru" else
           f"# Evaluate centroid-title ({lang.upper()})", "",
           ("Считает top-1 точность выбора заголовка-центроида "
            "относительно `is_headline`."
            if lang == "ru" else
            "Computes top-1 accuracy of the centroid-title heuristic.")),
        code(_BOOTSTRAP),
        code(f"""
            from training._common.data_loader import load
            from models.embedder import Embedder
            import numpy as np

            df = load("headline_selection", "{lang}")
            print(df.shape)
        """),
        code("""
            embedder = Embedder()
            titles = df["title"].fillna("").astype(str).tolist()
            bodies = df["text"].fillna("").astype(str).tolist()
            texts = [f"{t}. {t}. {b}" if t and b else (t or b) for t, b in zip(titles, bodies)]
            embs = embedder.encode(texts)

            from collections import defaultdict
            groups = defaultdict(list)
            for i, c in enumerate(df["cluster_id"].astype(str)):
                groups[c].append(i)

            correct = total = 0
            for ids in groups.values():
                if len(ids) < 2:
                    continue
                e = embs[ids]
                e = e / (np.linalg.norm(e, axis=1, keepdims=True) + 1e-12)
                centroid = e.mean(axis=0)
                centroid /= np.linalg.norm(centroid) + 1e-12
                idx = int(np.argmax(e @ centroid))
                gold = [j for j, k in enumerate(ids) if df.at[k, "is_headline"] == 1]
                if not gold:
                    continue
                total += 1
                if idx in gold:
                    correct += 1
            print(f"top-1 accuracy: {correct}/{total} = {correct / total:.3f}")
        """),
    )


def _train_headline_generation(lang):
    default_model = "IlyaGusev/mbart_ru_sum_gazeta" if lang == "ru" else "facebook/bart-large-cnn"
    out_subdir = f"headline_gen_{lang}"
    return notebook(
        md(f"# Дообучение seq2seq для генерации заголовков ({lang.upper()})"
           if lang == "ru" else
           f"# Fine-tune seq2seq for headline generation ({lang.upper()})", "",
           ("Тяжёлый ноутбук — нужен GPU и `pip install transformers datasets "
            "accelerate`. Веса сохраняются в `models_weights/" + out_subdir + "/`."
            if lang == "ru" else
            "Heavy notebook — needs a GPU and `pip install transformers datasets "
            "accelerate`. Weights go to `models_weights/" + out_subdir + "/`.")),
        code(_BOOTSTRAP),
        code(f"""
            from training._common.data_loader import load
            from training._common.paths import WEIGHTS

            df = load("headline_generation", "{lang}")
            print(df.shape)
            df.head()
        """),
        code(f"""
            MODEL = "{default_model}"
            OUT = WEIGHTS / "{out_subdir}"
            OUT.mkdir(parents=True, exist_ok=True)
            print("backbone:", MODEL)
            print("output  :", OUT)
        """),
        code("""
            from datasets import Dataset
            from transformers import (
                AutoModelForSeq2SeqLM, AutoTokenizer,
                DataCollatorForSeq2Seq, Seq2SeqTrainer, Seq2SeqTrainingArguments,
            )

            tok = AutoTokenizer.from_pretrained(MODEL)
            model = AutoModelForSeq2SeqLM.from_pretrained(MODEL)

            ds = Dataset.from_pandas(
                df[["text", "headline"]].dropna().reset_index(drop=True)
            )

            def preprocess(batch):
                inp = tok(batch["text"], max_length=512, truncation=True)
                with tok.as_target_tokenizer():
                    lbl = tok(batch["headline"], max_length=64, truncation=True)
                inp["labels"] = lbl["input_ids"]
                return inp

            ds = ds.map(preprocess, batched=True, remove_columns=ds.column_names)
            split = ds.train_test_split(test_size=0.05, seed=42)
        """),
        code("""
            args = Seq2SeqTrainingArguments(
                output_dir=str(OUT),
                num_train_epochs=3,
                per_device_train_batch_size=4,
                per_device_eval_batch_size=4,
                learning_rate=3e-5,
                eval_strategy="epoch",
                save_strategy="epoch",
                save_total_limit=1,
                predict_with_generate=True,
                report_to=[],
            )
            trainer = Seq2SeqTrainer(
                model=model, args=args,
                train_dataset=split["train"], eval_dataset=split["test"],
                tokenizer=tok,
                data_collator=DataCollatorForSeq2Seq(tok, model=model),
            )
            trainer.train()
            trainer.save_model(str(OUT))
            tok.save_pretrained(str(OUT))
            print("saved →", OUT)
        """),
    )


def _matrix_clustering(lang):
    return notebook(
        md(f"# Матрица метрик кластеризации ({lang.upper()})"
           if lang == "ru" else
           f"# Clustering metrics matrix ({lang.upper()})", "",
           ("Запускает 3 представления × 4 алгоритма на "
            "`data/processed/clustering_" + lang + ".parquet` и сохраняет "
            "результаты в `models_weights/clustering_matrix_" + lang + ".csv`. "
            "Время инференса измеряется на 1000 текстах из "
            "classification-датасета (encode + cluster)."
            if lang == "ru" else
            "Runs 3 representations × 4 algorithms on "
            "`data/processed/clustering_" + lang + ".parquet` and saves the "
            "results to `models_weights/clustering_matrix_" + lang + ".csv`. "
            "Inference time is measured on 1 000 classification texts "
            "(encode + cluster).")),
        code(_BOOTSTRAP),
        code(f"""
            # Show cached results if present, otherwise re-run the full matrix.
            import pandas as pd
            from training._common.paths import WEIGHTS

            csv = WEIGHTS / "clustering_matrix_{lang}.csv"
            if csv.exists():
                df = pd.read_csv(csv)
                print(f"loaded cached results from {{csv}}")
            else:
                from training._common.eval_clustering import run_matrix
                df = run_matrix("{lang}")
            df
        """),
        md(("**Замечания:**\n"
            "* TF-IDF на синтетических кластерах даёт F1=1.0, потому что в "
            "пересказах одного сюжета слова повторяются почти буквально — "
            "это особенность данных, а не общая закономерность.\n"
            "* SBERT тяжелее по encode-time, но устойчивее к перифразам.\n"
            "* BERTopic у нас построен поверх каждого представления "
            "(UMAP+HDBSCAN+c-TF-IDF); качество ниже, чем у голого SLINK на "
            "SBERT, но это ожидаемо на короткой выборке.")
           if lang == "ru" else
           ("**Notes:**\n"
            "* TF-IDF reaches F1=1.0 because the synthetic paraphrases "
            "share almost identical word tokens.\n"
            "* SBERT is far slower per text but more robust to wording.\n"
            "* BERTopic on top of each representation suffers on small "
            "datasets (UMAP needs more samples to be stable).")),
    )


def _matrix_classification(lang):
    bert_name = "RuBERT-tiny2" if lang == "ru" else "DistilBERT"
    return notebook(
        md(f"# Матрица метрик классификации ({lang.upper()})"
           if lang == "ru" else
           f"# Classification metrics matrix ({lang.upper()})", "",
           ("Сравнивает 4 модели на стратифицированном сплите "
            "`data/processed/classification_" + lang + ".parquet` "
            f"(1500 train / 500 test). Время инференса — на 1000 текстах. "
            f"BERT-эмбеддер: **{bert_name}** (RU/EN-специфичный). "
            "Zero-shot — multilingual MiniLMv2-NLI."
            if lang == "ru" else
            "Compares 4 models on a stratified split of "
            "`data/processed/classification_" + lang + ".parquet` "
            f"(1500 train / 500 test). Inference time on 1 000 texts. "
            f"BERT encoder: **{bert_name}**. "
            "Zero-shot: multilingual MiniLMv2-NLI.")),
        code(_BOOTSTRAP),
        code(f"""
            import pandas as pd
            from training._common.paths import WEIGHTS

            csv = WEIGHTS / "classification_matrix_{lang}.csv"
            if csv.exists():
                df = pd.read_csv(csv)
                print(f"loaded cached results from {{csv}}")
            else:
                from training._common.eval_classification import run_matrix
                df = run_matrix("{lang}")
            df
        """),
        md(("**Замечания:**\n"
            "* RuBERT-tiny2 — компактная модель (~30 MB) для CPU; "
            "полноразмерный RuBERT (~700 MB) даст +2-4 пункта F1 при "
            "x10 росте времени инференса.\n"
            "* Zero-shot работает «без обучения», но платит за это "
            "временем (NLI-проход для каждой кандидатной метки) и "
            "качеством на тонких категориях.")
           if lang == "ru" else
           ("**Notes:**\n"
            "* DistilBERT-base-uncased; full BERT-base would gain a few "
            "points of F1 at ~3× the inference cost.\n"
            "* Zero-shot needs no training data but is slow (NLI per "
            "candidate label) and weaker on fine-grained classes.")),
    )


def main():
    write("training/ru/classification/01_download.ipynb", _download_classification_ru())
    write("training/ru/classification/02_train_tfidf_lr.ipynb", _train_classification_tfidf("ru"))
    write("training/ru/classification/03_train_char_ngrams.ipynb", _train_classification_chars("ru"))

    write("training/en/classification/01_download.ipynb", _download_classification_en())
    write("training/en/classification/02_train_tfidf_lr.ipynb", _train_classification_tfidf("en"))
    write("training/en/classification/03_train_char_ngrams.ipynb", _train_classification_chars("en"))

    write("training/ru/clustering/01_download.ipynb", _download_clustering("ru"))
    write("training/ru/clustering/02_tune_threshold.ipynb", _train_clustering("ru"))
    write("training/ru/clustering/03_metrics_matrix.ipynb", _matrix_clustering("ru"))
    write("training/en/clustering/01_download.ipynb", _download_clustering("en"))
    write("training/en/clustering/02_tune_threshold.ipynb", _train_clustering("en"))
    write("training/en/clustering/03_metrics_matrix.ipynb", _matrix_clustering("en"))

    write("training/ru/classification/04_metrics_matrix.ipynb", _matrix_classification("ru"))
    write("training/en/classification/04_metrics_matrix.ipynb", _matrix_classification("en"))

    write("training/ru/headline_selection/01_download.ipynb", _download_headlines("ru"))
    write("training/ru/headline_selection/02_evaluate_centroid.ipynb", _train_headline_selection("ru"))
    write("training/en/headline_selection/01_download.ipynb", _download_headlines("en"))
    write("training/en/headline_selection/02_evaluate_centroid.ipynb", _train_headline_selection("en"))

    write("training/ru/headline_generation/01_download.ipynb", _download_headlines("ru"))
    write("training/ru/headline_generation/02_finetune_seq2seq.ipynb", _train_headline_generation("ru"))
    write("training/en/headline_generation/01_download.ipynb", _download_headlines("en"))
    write("training/en/headline_generation/02_finetune_seq2seq.ipynb", _train_headline_generation("en"))


if __name__ == "__main__":
    main()
