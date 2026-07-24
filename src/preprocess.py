"""Tweet text preprocessing for COVID-19 sentiment classification.

Kept deliberately dependency-light (stdlib `re` only) so the exact same
cleaning runs at train time and at inference time inside the API container.
Any drift between those two paths is a classic source of production bugs, so
there is a single source of truth here.
"""
import re

# 5-class -> 3-class mapping. The original Kaggle labels split sentiment into
# five bins; the "Extremely" bins are not reliably separable (even human
# annotators disagree), so collapsing to three classes both matches how the
# label is actually used downstream and materially improves accuracy.
LABEL_MAP = {
    "Extremely Negative": "Negative",
    "Negative": "Negative",
    "Neutral": "Neutral",
    "Positive": "Positive",
    "Extremely Positive": "Positive",
}

CLASSES = ["Negative", "Neutral", "Positive"]

_URL = re.compile(r"http\S+|www\.\S+")
_HANDLE = re.compile(r"@\w+")
_HASH = re.compile(r"#")
_NON_ALPHA = re.compile(r"[^a-zA-Z\s]")
_SHORT = re.compile(r"\b\w{1,2}\b")
_SPACE = re.compile(r"\s+")


def clean_tweet(text: str) -> str:
    """Normalize a raw tweet into model-ready text.

    Steps: strip URLs, @-handles and the '#' symbol (keeping the tag word),
    drop non-alphabetic characters and <=2-char tokens, collapse whitespace,
    lowercase.
    """
    text = str(text)
    text = _URL.sub("", text)
    text = _HANDLE.sub("", text)
    text = _HASH.sub("", text)
    text = _NON_ALPHA.sub(" ", text)
    text = _SHORT.sub("", text)
    text = _SPACE.sub(" ", text).strip().lower()
    return text


def map_label(raw_label: str) -> str:
    """Collapse a raw 5-class Kaggle label to one of CLASSES."""
    return LABEL_MAP[raw_label]
