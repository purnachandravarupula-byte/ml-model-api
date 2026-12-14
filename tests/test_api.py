from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from sklearn.datasets import load_breast_cancer

from train import train


@pytest.fixture(scope="session")
def model_path(tmp_path_factory) -> Path:
    out = tmp_path_factory.mktemp("models")
    train(out)
    return out / "model.joblib"


@pytest.fixture()
def client(model_path, monkeypatch):
    monkeypatch.setenv("MODEL_PATH", str(model_path))
    from app.main import app
    with TestClient(app) as c:
        yield c


def sample(i: int = 0) -> dict[str, float]:
    data = load_breast_cancer()
    return {str(n): float(v) for n, v in zip(data.feature_names, data.data[i], strict=True)}


def test_health(client):
    r = client.get("/health")
    assert r.status_code == 200
    assert r.json() == {"status": "ok", "model_loaded": True}


def test_model_info(client):
    body = client.get("/model").json()
    assert len(body["features"]) == 30
    assert body["classes"] == ["malignant", "benign"]
    assert body["metrics"]["test_accuracy"] > 0.9


def test_predict_known_samples(client):
    data = load_breast_cancer()
    for i in (0, 19):  # sample 0 is malignant, sample 19 is benign
        r = client.post("/predict", json={"features": sample(i)})
        assert r.status_code == 200
        body = r.json()
        assert body["label"] == data.target_names[data.target[i]]
        assert abs(sum(body["probabilities"].values()) - 1) < 1e-3


def test_batch(client):
    r = client.post("/predict/batch", json={"samples": [{"features": sample(i)} for i in range(5)]})
    assert r.status_code == 200
    assert len(r.json()["predictions"]) == 5


def test_missing_feature_is_422(client):
    features = sample()
    features.pop("mean radius")
    r = client.post("/predict", json={"features": features})
    assert r.status_code == 422
    assert "mean radius" in r.json()["detail"]


def test_unknown_feature_is_422(client):
    r = client.post("/predict", json={"features": {**sample(), "shoe size": 9}})
    assert r.status_code == 422
    assert "shoe size" in r.json()["detail"]


def test_non_numeric_is_422(client):
    r = client.post("/predict", json={"features": {**sample(), "mean radius": "big"}})
    assert r.status_code == 422


def test_no_model_is_503(tmp_path, monkeypatch):
    monkeypatch.setenv("MODEL_PATH", str(tmp_path / "missing.joblib"))
    from app.main import app
    with TestClient(app) as c:
        assert c.get("/health").json()["model_loaded"] is False
        assert c.post("/predict", json={"features": sample()}).status_code == 503
