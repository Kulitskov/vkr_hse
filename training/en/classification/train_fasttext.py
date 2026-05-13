import argparse
import tempfile
from pathlib import Path

import pandas as pd

import sys
from pathlib import Path
_p = Path(__file__).resolve()
while _p != _p.parent and not (_p / "pipelines").exists():
    _p = _p.parent
sys.path.insert(0, str(_p))


def _to_fasttext_format(df, text_col, label_col, dst):
    with dst.open("w", encoding="utf-8") as f:
        for _, row in df.iterrows():
            label = str(row[label_col]).strip().replace(" ", "_")
            text = str(row[text_col]).replace("\n", " ").strip()
            if not text:
                continue
            f.write(f"__label__{label} {text}\n")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--csv", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--text-col", default="text")
    p.add_argument("--label-col", default="label")
    p.add_argument("--epoch", type=int, default=20)
    p.add_argument("--lr", type=float, default=0.5)
    p.add_argument("--word-ngrams", type=int, default=2)
    p.add_argument("--dim", type=int, default=100)
    args = p.parse_args()

    try:
        import fasttext
    except ImportError:
        raise SystemExit("Install fasttext first: pip install fasttext")

    df = pd.read_csv(args.csv).dropna(subset=[args.text_col, args.label_col])

    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td) / "train.txt"
        _to_fasttext_format(df, args.text_col, args.label_col, tmp)

        model = fasttext.train_supervised(
            input=str(tmp),
            epoch=args.epoch,
            lr=args.lr,
            wordNgrams=args.word_ngrams,
            dim=args.dim,
            verbose=2,
        )
        model.save_model(args.out)
        print(f"Saved → {args.out}")


if __name__ == "__main__":
    main()
