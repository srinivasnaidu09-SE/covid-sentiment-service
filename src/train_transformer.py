"""Fine-tune DistilBERT for 3-class COVID tweet sentiment.

This is the transformer upgrade path. It is GPU-bound, so run it on Google
Colab (Runtime -> Change runtime type -> GPU) or any CUDA machine rather than
on CPU. On a T4 GPU one epoch over ~41k tweets takes a few minutes.

    pip install "transformers>=4.40" datasets torch scikit-learn pandas
    python -m src.train_transformer --data-dir data --epochs 2

It writes a HuggingFace model directory to models/distilbert-sentiment/ and
appends its test metrics to models/metrics.json so the README table can be
filled with your own measured numbers (do NOT hand-copy numbers you did not
produce).
"""
import argparse
import json
import os

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score

from src.preprocess import CLASSES, clean_tweet, map_label


def load_split(path):
    df = pd.read_csv(path, encoding="ISO-8859-1")
    df["label_str"] = df["Sentiment"].map(map_label)
    df["text"] = df["OriginalTweet"].apply(clean_tweet)
    df = df[df["text"].str.len() > 0].reset_index(drop=True)
    label2id = {c: i for i, c in enumerate(CLASSES)}
    df["label"] = df["label_str"].map(label2id)
    return df, label2id


def main():
    import torch
    from datasets import Dataset
    from transformers import (
        AutoModelForSequenceClassification,
        AutoTokenizer,
        Trainer,
        TrainingArguments,
    )

    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default="data")
    ap.add_argument("--model-name", default="distilbert-base-uncased")
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--out", default="models/distilbert-sentiment")
    args = ap.parse_args()

    train_df, label2id = load_split(
        os.path.join(args.data_dir, "Corona_NLP_train.csv")
    )
    test_df, _ = load_split(os.path.join(args.data_dir, "Corona_NLP_test.csv"))
    id2label = {i: c for c, i in label2id.items()}

    tok = AutoTokenizer.from_pretrained(args.model_name)

    def tokenize(batch):
        return tok(batch["text"], truncation=True, max_length=96)

    train_ds = Dataset.from_pandas(train_df[["text", "label"]]).map(
        tokenize, batched=True
    )
    test_ds = Dataset.from_pandas(test_df[["text", "label"]]).map(
        tokenize, batched=True
    )

    model = AutoModelForSequenceClassification.from_pretrained(
        args.model_name,
        num_labels=len(CLASSES),
        id2label=id2label,
        label2id=label2id,
    )

    def metrics(eval_pred):
        logits, labels = eval_pred
        preds = np.argmax(logits, axis=-1)
        return {
            "accuracy": accuracy_score(labels, preds),
            "macro_f1": f1_score(labels, preds, average="macro"),
        }

    targs = TrainingArguments(
        output_dir="_hf_out",
        num_train_epochs=args.epochs,
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=args.batch_size,
        eval_strategy="epoch",
        save_strategy="no",
        logging_steps=100,
        fp16=torch.cuda.is_available(),
        report_to=[],
    )

    trainer = Trainer(
        model=model,
        args=targs,
        train_dataset=train_ds,
        eval_dataset=test_ds,
        compute_metrics=metrics,
    )
    trainer.train()
    eval_metrics = trainer.evaluate()
    print("TEST METRICS:", eval_metrics)

    os.makedirs(args.out, exist_ok=True)
    trainer.save_model(args.out)
    tok.save_pretrained(args.out)

    # Append transformer metrics so the README table reflects real numbers.
    mp = "models/metrics.json"
    existing = json.load(open(mp)) if os.path.exists(mp) else {}
    existing["distilbert"] = {
        "accuracy": round(float(eval_metrics["eval_accuracy"]), 4),
        "macro_f1": round(float(eval_metrics["eval_macro_f1"]), 4),
    }
    json.dump(existing, open(mp, "w"), indent=2)
    print(f"saved -> {args.out}")


if __name__ == "__main__":
    main()
