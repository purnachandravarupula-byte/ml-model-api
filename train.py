"""Train the breast-cancer classifier and save the model plus its test metrics.

Usage:
    python train.py                 # writes models/model.joblib and models/metrics.json
    python train.py --out some/dir  # write somewhere else
"""
from __future__ import annotations

import argparse
import json
from datetime import UTC, datetime
from pathlib import Path

import joblib
from sklearn.datasets import load_breast_cancer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
from sklearn.model_selection import cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

SEED = 42


def build_pipeline() -> Pipeline:
    return Pipeline([
        ("scale", StandardScaler()),
        ("clf", LogisticRegression(max_iter=1000, random_state=SEED)),
    ])


def train(out_dir: Path) -> dict:
    data = load_breast_cancer()
    X, y = data.data, data.target
    feature_names = [str(n) for n in data.feature_names]
    class_names = [str(n) for n in data.target_names]  # 0 = malignant, 1 = benign

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=SEED)

    pipeline = build_pipeline()
    cv_scores = cross_val_score(pipeline, X_train, y_train, cv=5, scoring="accuracy")
    pipeline.fit(X_train, y_train)

    proba = pipeline.predict_proba(X_test)[:, 1]
    pred = pipeline.predict(X_test)
    metrics = {
        "test_accuracy": round(float(accuracy_score(y_test, pred)), 4),
        "test_f1": round(float(f1_score(y_test, pred)), 4),
        "test_roc_auc": round(float(roc_auc_score(y_test, proba)), 4),
        "cv_accuracy_mean": round(float(cv_scores.mean()), 4),
        "cv_accuracy_std": round(float(cv_scores.std()), 4),
        "n_train": int(len(y_train)),
        "n_test": int(len(y_test)),
    }

    out_dir.mkdir(parents=True, exist_ok=True)
    bundle = {
        "pipeline": pipeline,
        "feature_names": feature_names,
        "class_names": class_names,
        "version": datetime.now(UTC).strftime("%Y%m%d%H%M%S"),
        "metrics": metrics,
    }
    joblib.dump(bundle, out_dir / "model.joblib")
    (out_dir / "metrics.json").write_text(json.dumps(metrics, indent=2))
    return metrics


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("models"))
    args = parser.parse_args()
    metrics = train(args.out)
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
