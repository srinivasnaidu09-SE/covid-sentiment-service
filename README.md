# COVID-19 Tweet Sentiment — Trained Model → API → Container → CI

An end-to-end NLP sentiment classifier for pandemic-era tweets, built as a
**deployable service** rather than a notebook. A tuned TF-IDF + Logistic
Regression model is trained, serialized, served behind a FastAPI endpoint,
containerized with Docker, and tested in GitHub Actions CI.

Sentiment classes: **Negative / Neutral / Positive**.

---

## Why this repo exists

Most tweet-sentiment projects stop at a notebook with a confusion matrix. This
one carries a model the whole way to something you could actually run in
production, and it's honest about a real modeling decision that most write-ups
skip:

> The original Kaggle dataset ships **5 sentiment classes**. Training on all
> five caps a linear model at **~45% accuracy** — because "Extremely Negative"
> vs "Negative" (and the positive equivalent) are not reliably separable, even
> for human annotators. **Collapsing to 3 classes** lifts the same class of
> model to **~78% accuracy / 0.75 macro-F1** — a model that is genuinely useful.

That decision — recognizing an unlearnable label split and fixing the problem
framing instead of over-engineering the model — is the point of the project.

## Results

| Model | Classes | Accuracy | Macro-F1 |
|-------|:-------:|:--------:|:--------:|
| TF-IDF + Logistic Regression (original framing) | 5 | ~0.45 | ~0.42 |
| **TF-IDF + Logistic Regression (tuned)** | **3** | **0.78** | **0.75** |
| DistilBERT (fine-tuned) | 3 | _run on GPU — see below_ | |

Measured on the held-out `Corona_NLP_test` split (3,796 tweets after cleaning).
Per-class: Negative and Positive reach ~0.80 F1; **Neutral** is the hard class
(~0.63 F1) — fewest examples and the most genuinely ambiguous tweets.

Live predictions from the running service:

```
POST /predict  {"text": "grateful for grocery workers keeping shelves stocked"}
  -> Positive  (0.86)

POST /predict  {"text": "panic buying has emptied every store, prices are insane"}
  -> Negative  (1.00)

POST /predict  {"text": "government issued new guidance today"}
  -> Neutral   (0.58)
```

## Architecture

```
raw tweet
   │
   ▼
preprocess.clean_tweet()          ← single source of truth, shared by train + serve
   │
   ▼
TF-IDF (1–2 grams, sublinear)  →  Logistic Regression (C=3)
   │
   ▼
sentiment_model.joblib            ← serialized pipeline
   │
   ▼
FastAPI  /predict  /health        ← src/api/main.py
   │
   ▼
Docker image                      ← serving deps only, no torch
   │
   ▼
GitHub Actions CI                 ← lint → test → build image → smoke-test /predict
```

## Repo layout

```
├── src/
│   ├── preprocess.py          # cleaning + label mapping (shared train/serve)
│   ├── train.py               # train + evaluate the classical model
│   ├── train_transformer.py   # DistilBERT fine-tune (GPU / Colab)
│   └── api/main.py            # FastAPI service
├── tests/test_api.py          # preprocessing + endpoint tests
├── notebooks/
│   └── covid_sentiment_analysis.ipynb   # EDA + the 5→3 class story
├── models/
│   ├── sentiment_model.joblib # trained pipeline (ships with the repo)
│   └── metrics.json           # measured test metrics
├── Dockerfile
├── .github/workflows/ci.yml
├── requirements.txt
└── pyproject.toml             # ruff + pytest config
```

## Quickstart

```bash
# 1. install
pip install -r requirements.txt

# 2. serve the pre-trained model
uvicorn src.api.main:app --reload --port 8000

# 3. call it
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{"text": ["stay safe everyone", "these prices are outrageous"]}'
```

Or with Docker:

```bash
docker build -t covid-sentiment-service .
docker run -p 8000:8000 covid-sentiment-service
curl http://localhost:8000/health
```

## Reproduce the training

The raw CSVs are not committed (see `.gitignore`). Download the
[Coronavirus tweets NLP dataset](https://www.kaggle.com/datasets/datatattle/covid-19-nlp-text-classification)
from Kaggle and drop `Corona_NLP_train.csv` / `Corona_NLP_test.csv` into `data/`, then:

```bash
python -m src.train --data-dir data --out models/sentiment_model.joblib
```

## Transformer upgrade path (DistilBERT)

The classical model is the production default because it's tiny, fast, and needs
no GPU. To push accuracy further, fine-tune DistilBERT on a GPU (Google Colab
works — Runtime → GPU):

```bash
pip install "transformers>=4.40" datasets torch
python -m src.train_transformer --data-dir data --epochs 2
```

This writes its **own measured** metrics into `models/metrics.json` — fill the
transformer row of the results table above with the numbers you actually get,
not numbers copied from anywhere.

## Tech stack

Python · scikit-learn · pandas · FastAPI · Docker · GitHub Actions · (optional)
HuggingFace Transformers / PyTorch

## Dataset & license

Dataset: *Coronavirus tweets NLP* (Kaggle, Aman Miglani / datatattle),
released under CC BY-NC-SA 4.0 — used here for non-commercial, educational
portfolio purposes.
