import csv
import hashlib
import json
import sys
from pathlib import Path

import pandas as pd

csv.field_size_limit(min(sys.maxsize, 2**31 - 1))

from .paths import DATA_PROCESSED, ROOT

DATA_REP = ROOT / "training" / "data_rep" / "markup"


def _doc_id(url, fallback=""):
    if url:
        return hashlib.md5(url.encode("utf-8")).hexdigest()[:12]
    return hashlib.md5(fallback.encode("utf-8")).hexdigest()[:12]


CATEGORIES_8 = (
    "society", "economy", "technology", "sports",
    "entertainment", "science", "other", "not_news",
)


def _read_annot_json(path, lang, split):
    with path.open(encoding="utf-8") as f:
        items = json.load(f)
    rows = []
    for it in items:
        title = (it.get("title") or "").strip()
        text = (it.get("text") or "").strip()
        if not title and not text:
            continue
        cat = (it.get("category") or "other").strip().lower()
        rows.append({
            "id": _doc_id(it.get("url") or "", title + text[:80]),
            "title": title,
            "text": text,
            "lang": lang,
            "category": cat if cat in CATEGORIES_8 else "other",
            "url": it.get("url"),
            "split": split,
        })
    return rows


def build_classification(lang):
    train = _read_annot_json(DATA_REP / f"{lang}_cat_v4_train_annot.json", lang, "train")
    test = _read_annot_json(DATA_REP / f"{lang}_cat_v4_test_annot.json", lang, "test")
    df = pd.DataFrame(train + test)
    out = DATA_PROCESSED / f"classification_{lang}.parquet"
    DATA_PROCESSED.mkdir(parents=True, exist_ok=True)
    df.to_parquet(out, index=False)
    print(f"  classification_{lang}: {len(df):,} rows "
          f"(train={(df.split == 'train').sum():,}, test={(df.split == 'test').sum():,}) → {out}")
    return out


def _read_pairs_tsv(path, lang):
    docs = {}
    pair_rows = []
    with path.open(encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f, delimiter="\t")
        for row in reader:
            quality = (row.get("OUTPUT:quality") or "").strip().upper()
            if quality not in ("OK", "BAD"):
                continue
            for prefix in ("first", "second"):
                url = (row.get(f"INPUT:{prefix}_url") or "").strip()
                title = (row.get(f"INPUT:{prefix}_title") or "").strip()
                text = (row.get(f"INPUT:{prefix}_text") or "").strip()
                if not (title or text):
                    continue
                did = _doc_id(url, title + text[:80])
                if did not in docs:
                    docs[did] = {
                        "id": did, "title": title, "text": text, "lang": lang, "url": url,
                    }
            fid = _doc_id(row.get("INPUT:first_url") or "",
                          (row.get("INPUT:first_title") or "") + (row.get("INPUT:first_text") or "")[:80])
            sid = _doc_id(row.get("INPUT:second_url") or "",
                          (row.get("INPUT:second_title") or "") + (row.get("INPUT:second_text") or "")[:80])
            if fid == sid:
                continue
            pair_rows.append({"first_id": fid, "second_id": sid,
                              "gold_same": 1 if quality == "OK" else 0})

    docs_df = pd.DataFrame(list(docs.values()))
    pairs_df = pd.DataFrame(pair_rows).drop_duplicates(subset=["first_id", "second_id"])
    return docs_df, pairs_df


def build_clustering(lang):
    src = DATA_REP / f"{lang}_pairs_raw_markup.tsv"
    docs_df, pairs_df = _read_pairs_tsv(src, lang)

    parent = {d: d for d in docs_df["id"]}

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for _, r in pairs_df.iterrows():
        if r["gold_same"] != 1:
            continue
        a, b = r["first_id"], r["second_id"]
        if a not in parent or b not in parent:
            continue
        parent[find(a)] = find(b)

    docs_df["cluster_id"] = docs_df["id"].map(lambda d: find(d) if d in parent else d)
    docs_df["category"] = "other"
    docs_df["is_headline"] = 0
    docs_df["gold_headline"] = ""

    docs_path = DATA_PROCESSED / f"clustering_{lang}.parquet"
    pairs_path = DATA_PROCESSED / f"clustering_pairs_{lang}.parquet"
    DATA_PROCESSED.mkdir(parents=True, exist_ok=True)
    docs_df.to_parquet(docs_path, index=False)
    pairs_df.to_parquet(pairs_path, index=False)
    print(f"  clustering_{lang}: {len(docs_df):,} unique docs, "
          f"{len(pairs_df):,} pairs ({(pairs_df.gold_same == 1).sum():,} OK) → "
          f"{docs_path.name}, {pairs_path.name}")
    return docs_path, pairs_path


def build_clustering_singleday():
    src = DATA_REP / "ru_clustering_0517.tsv"
    docs_df, pairs_df = _read_pairs_tsv(src, "ru")
    docs_path = DATA_PROCESSED / "clustering_0517_ru.parquet"
    pairs_path = DATA_PROCESSED / "clustering_pairs_0517_ru.parquet"
    DATA_PROCESSED.mkdir(parents=True, exist_ok=True)
    docs_df["cluster_id"] = docs_df["id"]
    docs_df.to_parquet(docs_path, index=False)
    pairs_df.to_parquet(pairs_path, index=False)
    print(f"  clustering_0517_ru: {len(docs_df):,} docs, {len(pairs_df):,} pairs → {docs_path.name}")
    return docs_path, pairs_path


def main():
    print("Loading user-supplied datasets from data_rep/ …")
    for lang in ("ru", "en"):
        build_classification(lang)
    for lang in ("ru", "en"):
        build_clustering(lang)
    build_clustering_singleday()
    print("\nDone.")


if __name__ == "__main__":
    main()
