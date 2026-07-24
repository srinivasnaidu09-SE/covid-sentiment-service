# Data

The raw CSVs are **not committed** (they're gitignored and NC-licensed).

Download the **Coronavirus tweets NLP** dataset from Kaggle:
https://www.kaggle.com/datasets/datatattle/covid-19-nlp-text-classification

Place the two files here:

```
data/Corona_NLP_train.csv
data/Corona_NLP_test.csv
```

Then run `python -m src.train --data-dir data`.
