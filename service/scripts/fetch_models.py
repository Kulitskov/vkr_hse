import argparse
import sys
from pathlib import Path


def _default_weights():
    p = Path(__file__).resolve()
    for parent in p.parents:
        candidate = parent / "models_weights"
        if candidate.exists():
            return candidate
    return p.parent.parent.parent / "models_weights"


_DEFAULT_WEIGHTS = _default_weights()

HF_MODELS = [
    ("embedder", "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2", "sbert"),
    ("rubert_tiny2", "cointegrated/rubert-tiny2", "automodel"),
    ("distilbert_base_uncased", "distilbert-base-uncased", "automodel"),
    ("xlmr_zeroshot", "MoritzLaurer/multilingual-MiniLMv2-L6-mnli-xnli", "auto_seqclass"),
]


def _is_populated(d):
    return d.exists() and any(d.iterdir())


def fetch_one(target, hf_id, kind, force):
    if _is_populated(target) and not force:
        print(f"  ✓ {target.name}: already present")
        return True
    target.mkdir(parents=True, exist_ok=True)
    print(f"  ⬇  {target.name}: downloading {hf_id} ...")
    try:
        if kind == "sbert":
            from sentence_transformers import SentenceTransformer

            m = SentenceTransformer(hf_id)
            m.save(str(target))
        else:
            from transformers import AutoTokenizer

            AutoTokenizer.from_pretrained(hf_id).save_pretrained(str(target))
            if kind == "automodel":
                from transformers import AutoModel

                AutoModel.from_pretrained(hf_id).save_pretrained(str(target))
            elif kind == "auto_seqclass":
                from transformers import AutoModelForSequenceClassification

                AutoModelForSequenceClassification.from_pretrained(hf_id).save_pretrained(str(target))
        print(f"  ✓ {target.name}")
        return True
    except Exception as exc:
        print(f"  ✗ {target.name}: {exc}", file=sys.stderr)
        return False


def main():
    parser = argparse.ArgumentParser(description="Download all model weights the service needs into models_weights/.")
    parser.add_argument("--weights-dir", default=str(_DEFAULT_WEIGHTS),
                        help=f"Target directory (default: {_DEFAULT_WEIGHTS})")
    parser.add_argument("--force", action="store_true",
                        help="Re-download even if the target subdirectory is non-empty")
    parser.add_argument("--skip", default="",
                        help="Comma-separated subdirs to skip, e.g. xlmr_zeroshot")
    args = parser.parse_args()

    weights = Path(args.weights_dir)
    weights.mkdir(parents=True, exist_ok=True)
    skip = {s.strip() for s in args.skip.split(",") if s.strip()}
    print(f"target: {weights}")

    failed = 0
    for name, hf_id, kind in HF_MODELS:
        if name in skip:
            print(f"  · {name}: skipped")
            continue
        if not fetch_one(weights / name, hf_id, kind, force=args.force):
            failed += 1

    print()
    print("Optional trained artefacts (produced by `training/`):")
    for f in (
        "fasttext_clf_ru.bin",
        "fasttext_clf_en.bin",
        "bert_lr_head_ru.joblib",
        "bert_lr_head_en.joblib",
    ):
        path = weights / f
        mark = "✓" if path.exists() else "·"
        print(f"  {mark} {f}")
    if not (weights / "fasttext_clf_ru.bin").exists():
        print("    → Light mode will fall back to zero-shot until these are present.")
    if not (weights / "bert_lr_head_ru.joblib").exists():
        print("    → Base mode will fall back to zero-shot until these are present.")

    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
