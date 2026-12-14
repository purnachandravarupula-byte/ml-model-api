"""Loads the trained bundle once and turns validated requests into predictions."""
from __future__ import annotations

import os
from pathlib import Path

import joblib
import numpy as np

DEFAULT_MODEL_PATH = Path(__file__).resolve().parent.parent / "models" / "model.joblib"


class FeatureError(ValueError):
    """The request's features don't match what the model was trained on."""


class ModelService:
    def __init__(self, path: Path):
        bundle = joblib.load(path)
        self.pipeline = bundle["pipeline"]
        self.features: list[str] = bundle["feature_names"]
        self.classes: list[str] = bundle["class_names"]
        self.version: str = bundle["version"]
        self.metrics: dict = bundle["metrics"]

    @classmethod
    def from_env(cls) -> ModelService:
        return cls(Path(os.environ.get("MODEL_PATH", DEFAULT_MODEL_PATH)))

    def _to_matrix(self, samples: list[dict[str, float]]) -> np.ndarray:
        expected = set(self.features)
        for i, sample in enumerate(samples):
            got = set(sample)
            missing, extra = sorted(expected - got), sorted(got - expected)
            if missing or extra:
                raise FeatureError(
                    f"sample {i}: missing {missing[:5]}{'...' if len(missing) > 5 else ''}; "
                    f"unknown {extra[:5]}{'...' if len(extra) > 5 else ''}")
        return np.array([[s[name] for name in self.features] for s in samples], dtype=float)

    def predict(self, samples: list[dict[str, float]]) -> list[dict]:
        proba = self.pipeline.predict_proba(self._to_matrix(samples))
        results = []
        for row in proba:
            best = int(np.argmax(row))
            probs = {c: round(float(p), 4) for c, p in zip(self.classes, row, strict=True)}
            results.append({
                "label": self.classes[best],
                "probability": round(float(row[best]), 4),
                "probabilities": probs,
            })
        return results
