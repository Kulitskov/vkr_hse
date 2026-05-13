import argparse

import sys
from pathlib import Path
_p = Path(__file__).resolve()
while _p != _p.parent and not (_p / "pipelines").exists():
    _p = _p.parent
sys.path.insert(0, str(_p))

import pandas as pd
from sklearn.metrics import classification_report
from sklearn.model_selection import train_test_split

from models.classifier import TrainedCategorizer


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--csv", required=True, help="CSV with `text` and `label` columns")
    p.add_argument("--out", required=True, help="Path to .joblib output")
    p.add_argument("--text-col", default="text")
    p.add_argument("--label-col", default="label")
    p.add_argument("--test-size", type=float, default=0.2)
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()

    df = pd.read_csv(args.csv).dropna(subset=[args.text_col, args.label_col])
    X = df[args.text_col].astype(str).tolist()
    y = df[args.label_col].astype(str).tolist()

    X_tr, X_te, y_tr, y_te = train_test_split(
        X, y, test_size=args.test_size, random_state=args.seed, stratify=y
    )
    cat = TrainedCategorizer.train(X_tr, y_tr)
    print(classification_report(y_te, cat.predict(X_te)))
    cat.save(args.out)
    print(f"Saved → {args.out}")


if __name__ == "__main__":
    main()
