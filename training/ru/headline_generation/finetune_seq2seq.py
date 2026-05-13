import argparse

import sys
from pathlib import Path
_p = Path(__file__).resolve()
while _p != _p.parent and not (_p / "pipelines").exists():
    _p = _p.parent
sys.path.insert(0, str(_p))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--csv", required=True)
    p.add_argument("--model", default="IlyaGusev/mbart_ru_sum_gazeta")
    p.add_argument("--out", required=True)
    p.add_argument("--epochs", type=int, default=3)
    p.add_argument("--batch-size", type=int, default=4)
    p.add_argument("--lr", type=float, default=3e-5)
    p.add_argument("--max-source-len", type=int, default=512)
    p.add_argument("--max-target-len", type=int, default=64)
    p.add_argument("--text-col", default="text")
    p.add_argument("--target-col", default="headline")
    args = p.parse_args()

    try:
        import pandas as pd
        from datasets import Dataset
        from transformers import (
            AutoModelForSeq2SeqLM,
            AutoTokenizer,
            DataCollatorForSeq2Seq,
            Seq2SeqTrainer,
            Seq2SeqTrainingArguments,
        )
    except ImportError as exc:
        raise SystemExit(f"Missing deps. Run: pip install transformers datasets accelerate ({exc})")

    df = pd.read_csv(args.csv).dropna(subset=[args.text_col, args.target_col])
    ds = Dataset.from_pandas(df[[args.text_col, args.target_col]].reset_index(drop=True))

    tok = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForSeq2SeqLM.from_pretrained(args.model)

    def preprocess(batch):
        inputs = tok(
            batch[args.text_col],
            max_length=args.max_source_len,
            truncation=True,
        )
        with tok.as_target_tokenizer():
            labels = tok(
                batch[args.target_col],
                max_length=args.max_target_len,
                truncation=True,
            )
        inputs["labels"] = labels["input_ids"]
        return inputs

    ds = ds.map(preprocess, batched=True, remove_columns=ds.column_names)
    split = ds.train_test_split(test_size=0.05, seed=42)

    targs = Seq2SeqTrainingArguments(
        output_dir=args.out,
        num_train_epochs=args.epochs,
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=args.batch_size,
        learning_rate=args.lr,
        eval_strategy="epoch",
        save_strategy="epoch",
        save_total_limit=1,
        predict_with_generate=True,
        fp16=False,
        report_to=[],
    )
    trainer = Seq2SeqTrainer(
        model=model,
        args=targs,
        train_dataset=split["train"],
        eval_dataset=split["test"],
        tokenizer=tok,
        data_collator=DataCollatorForSeq2Seq(tok, model=model),
    )
    trainer.train()
    trainer.save_model(args.out)
    tok.save_pretrained(args.out)
    print(f"Saved → {args.out}")


if __name__ == "__main__":
    main()
