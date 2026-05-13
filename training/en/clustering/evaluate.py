import argparse

import sys
from pathlib import Path
_p = Path(__file__).resolve()
while _p != _p.parent and not (_p / "pipelines").exists():
    _p = _p.parent
sys.path.insert(0, str(_p))

import pandas as pd

from pipelines.pipeline import Pipeline, PipelineConfig
from pipelines.preprocessing import parse_dataframe
from training._common.metrics import b_cubed, pairwise_prf


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--csv", required=True)
    p.add_argument("--threshold", type=float, default=0.30)
    p.add_argument("--label-col", default="cluster_id")
    args = p.parse_args()

    df = pd.read_csv(args.csv).dropna(subset=[args.label_col])
    docs = parse_dataframe(df.drop(columns=[args.label_col], errors="ignore"))

    label_map = {}
    gold_by_id = {}
    for d, lbl in zip(docs, df[args.label_col].astype(str).tolist()):
        label_map.setdefault(lbl, len(label_map))
        gold_by_id[d.id] = label_map[lbl]

    pipeline = Pipeline(PipelineConfig(cluster_threshold=args.threshold))
    result = pipeline.run(docs)

    pred_by_id = {}
    for cid, c in enumerate(result.clusters):
        for d in c.docs:
            pred_by_id[d.id] = cid

    common_ids = [d.id for d in result.documents if d.id in gold_by_id]
    gold = [gold_by_id[i] for i in common_ids]
    pred = [pred_by_id[i] for i in common_ids]

    pp, pr, pf = pairwise_prf(gold, pred)
    bp, br, bf = b_cubed(gold, pred)
    print(f"Documents evaluated: {len(common_ids)}")
    print(f"Pairwise: P={pp:.3f}  R={pr:.3f}  F1={pf:.3f}")
    print(f"B-cubed : P={bp:.3f}  R={br:.3f}  F1={bf:.3f}")


if __name__ == "__main__":
    main()
