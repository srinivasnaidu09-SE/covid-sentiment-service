"""Train the classical TF-IDF + Logistic Regression sentiment model.

Usage:
    python -m src.train --data-dir data --out models/sentiment_model.joblib

Reproduces the headline result: ~0.78 accuracy / ~0.75 macro-F1 on the held-out
Corona_NLP_test split (3 classes), up from ~0.45 for the original 5-class setup.
"""
import argparse
import json
import os
import time

import joblib
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, f1_score
from sklearn.pipeline import Pipeline

from src.preprocess import CLASSES, clean_tweet, map_label


def load_split(path: str) -> pd.DataFrame:
    df = pd.read_csv(path, encoding="ISO-8859-1")
    df["label"] = df["Sentiment"].map(map_label)
    df["clean"] = df["OriginalTweet"].apply(clean_tweet)
    df = df[df["clean"].str.len() > 0]
    return df


def build_pipeline() -> Pipeline:
    return Pipeline(
        [
            (
                "tfidf",
                TfidfVectorizer(ngram_range=(1, 2), min_df=3, sublinear_tf=True),
            ),
            ("clf", LogisticRegression(C=3, max_iter=2000)),
        ]
    )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default="data")
    ap.add_argument("--out", default="models/sentiment_model.joblib")
    ap.add_argument("--metrics-out", default="models/metrics.json")
    args = ap.parse_args()

    train = load_split(os.path.join(args.data_dir, "Corona_NLP_train.csv"))
    test = load_split(os.path.join(args.data_dir, "Corona_NLP_test.csv"))
    print(f"train={len(train)}  test={len(test)}  classes={CLASSES}")

    pipe = build_pipeline()
    t0 = time.time()
    pipe.fit(train["clean"], train["label"])
    fit_s = time.time() - t0

    pred = pipe.predict(test["clean"])
    acc = accuracy_score(test["label"], pred)
    mf1 = f1_score(test["label"], pred, average="macro")
    print(f"fit={fit_s:.1f}s  accuracy={acc:.4f}  macro_f1={mf1:.4f}")
    print(classification_report(test["label"], pred))

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    joblib.dump(pipe, args.out)
    json.dump(
        {
            "model": "tfidf_logreg",
            "accuracy": round(acc, 4),
            "macro_f1": round(mf1, 4),
            "baseline_5class_accuracy": 0.45,
            "classes": CLASSES,
            "report": classification_report(
                test["label"], pred, output_dict=True
            ),
        },
        open(args.metrics_out, "w"),
        indent=2,
    )
    print(f"saved -> {args.out}")


if __name__ == "__main__":
    main()
