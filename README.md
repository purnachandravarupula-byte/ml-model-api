# ML Model API

A scikit-learn classifier taken all the way from training script to a tested, containerised REST API.

The model predicts whether a breast tumour sample is **malignant** or **benign** from 30 measurements (the Wisconsin Diagnostic Breast Cancer dataset that ships with scikit-learn). The point of the project is the path around the model: reproducible training, a typed API with input validation, tests, a Docker image and CI.

> Demo project for learning ML engineering. Not for medical use.

## Results

| Metric (held-out test set, 114 samples) | Value |
| --- | --- |
| Accuracy | 0.982 |
| F1 | 0.986 |
| ROC AUC | 0.995 |
| 5-fold CV accuracy (train set) | 0.980 ± 0.013 |

Training writes these to `models/metrics.json`, and the API serves them at `GET /model`.

## How it works

```
train.py ──> models/model.joblib  (pipeline + feature names + classes + metrics)
                     │
                     ▼
app/model.py   loads it once at startup, checks every request has exactly the 30 features
                     │
                     ▼
app/main.py    FastAPI: /health  /model  /predict  /predict/batch
```

- **Model:** `StandardScaler` + `LogisticRegression` in one scikit-learn `Pipeline`, so scaling can never drift between training and serving.
- **Validation:** Pydantic rejects non-numeric values; the service rejects missing or unknown feature names with a clear `422` message.
- **Failure mode:** if no model file exists the API still starts, `/health` reports `model_loaded: false`, and predictions return `503` instead of crashing.

## Quick start

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate    macOS/Linux: source .venv/bin/activate
pip install -r requirements-dev.txt

python train.py                 # train and save the model
uvicorn app.main:app --reload   # serve it
```

Open http://127.0.0.1:8000/docs for interactive API docs.

### With Docker

```bash
docker build -t ml-model-api .   # trains the model during the build
docker run -p 8000:8000 ml-model-api
```

## API

| Method | Path | What it does |
| --- | --- | --- |
| GET | `/health` | Liveness, and whether a model is loaded |
| GET | `/model` | Model version, class names, the 30 feature names, test metrics |
| POST | `/predict` | One sample in, label and probabilities out |
| POST | `/predict/batch` | Up to 1,000 samples at once |

Example response from `POST /predict`:

```json
{"label": "malignant", "probability": 1.0, "probabilities": {"malignant": 1.0, "benign": 0.0}}
```

The request body is `{"features": {"mean radius": 17.99, "mean texture": 10.38, ...}}` with all 30 features; get the exact names from `GET /model`.

## Tests and CI

```bash
pytest -q        # 8 tests: endpoints, known samples, bad input, missing model
ruff check .     # lint
```

GitHub Actions runs lint and tests on every push, then builds the Docker image and smoke-tests the running container.

## Project layout

```
app/
  main.py      FastAPI app and routes
  model.py     loads the model, validates features, predicts
  schemas.py   request and response models
tests/
  test_api.py
train.py       training script
Dockerfile
.github/workflows/ci.yml
```

## Tech

Python, scikit-learn, FastAPI, Pydantic, Uvicorn, pytest, Ruff, Docker, GitHub Actions
