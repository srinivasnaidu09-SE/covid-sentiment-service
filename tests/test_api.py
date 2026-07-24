"""Unit + integration tests for preprocessing and the FastAPI service."""
from fastapi.testclient import TestClient

from src.api.main import app
from src.preprocess import CLASSES, clean_tweet, map_label

client = TestClient(app)


def test_clean_removes_urls_and_handles():
    raw = "@user Check https://t.co/abc #COVID19 is SCARY!!! 123"
    out = clean_tweet(raw)
    assert "http" not in out
    assert "@user" not in out
    assert "#" not in out
    assert out == out.lower()
    # short tokens (<=2 chars) and digits are stripped
    assert "123" not in out


def test_clean_keeps_hashtag_word():
    assert "covid" in clean_tweet("#covid vaccine rollout")


def test_label_mapping_collapses_to_three():
    assert map_label("Extremely Negative") == "Negative"
    assert map_label("Extremely Positive") == "Positive"
    assert map_label("Neutral") == "Neutral"
    raw = ["Extremely Negative", "Negative", "Neutral",
           "Positive", "Extremely Positive"]
    assert {map_label(x) for x in raw} == set(CLASSES)


def test_health_endpoint():
    r = client.get("/health")
    assert r.status_code == 200
    body = r.json()
    assert body["status"] == "ok"
    assert set(body["classes"]) == set(CLASSES)


def test_predict_single():
    r = client.post("/predict", json={"text": "I am so grateful and happy today"})
    assert r.status_code == 200
    preds = r.json()["predictions"]
    assert len(preds) == 1
    assert preds[0]["sentiment"] in CLASSES
    assert 0.0 <= preds[0]["confidence"] <= 1.0


def test_predict_batch():
    r = client.post(
        "/predict",
        json={"text": ["prices are going up everywhere", "stay safe everyone"]},
    )
    assert r.status_code == 200
    assert len(r.json()["predictions"]) == 2
