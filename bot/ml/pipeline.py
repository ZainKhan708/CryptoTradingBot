from __future__ import annotations

import math
import time
from dataclasses import dataclass, field
from typing import Any

from bot.models import FeatureVector
from bot.services.storage import BotStorage


_FEATURE_KEYS = [
    "r_1h",
    "r_4h",
    "r_24h",
    "r_3d",
    "r_7d",
    "atr_4h_ratio",
    "vol_z",
    "spread_bps",
    "depth_50bps",
    "depth_100bps",
    "slippage_est",
    "ofi_5m",
    "ofi_15m",
    "trade_intensity_5m",
    "feed_health",
    "rate_limit_stress",
]

ML_RANKING_THRESHOLD = 15
ML_GATING_THRESHOLD = 50


@dataclass
class MLPipeline:
    storage: BotStorage
    enabled: bool = True
    threshold: float = 0.5
    min_samples: int = 30
    learning_rate: float = 0.05
    epochs: int = 200
    l2: float = 0.001

    weights: dict[str, float] = field(default_factory=dict)
    bias: float = 0.0
    sample_count: int = 0
    last_train_ts: int = 0
    version: str = "baseline"
    means: list[float] = field(default_factory=lambda: [0.0 for _ in _FEATURE_KEYS])
    stds: list[float] = field(default_factory=lambda: [1.0 for _ in _FEATURE_KEYS])

    def __post_init__(self) -> None:
        if not self.weights:
            self.weights = {k: 0.0 for k in _FEATURE_KEYS}
        m = self.storage.latest_model()
        if m:
            self.version = m.get("version", self.version)
            self.threshold = float(m.get("threshold", self.threshold))
            w = m.get("weights", {})
            self.bias = float(w.get("bias", 0.0))
            self.weights.update({k: float(v) for k, v in w.items() if k in self.weights})
            raw_means = w.get("means")
            raw_stds = w.get("stds")
            if isinstance(raw_means, list) and len(raw_means) == len(_FEATURE_KEYS):
                self.means = [float(x) for x in raw_means]
            if isinstance(raw_stds, list) and len(raw_stds) == len(_FEATURE_KEYS):
                self.stds = [float(x) if float(x) != 0.0 else 1.0 for x in raw_stds]
            self.sample_count = int(m.get("sample_count", 0))
            self.last_train_ts = int(m.get("ts", 0))

    gate_enabled: bool = False

    @property
    def mode(self) -> str:
        """off → ranking_assist → full_gate based on sample count.
        When gate_enabled=False, never advances to full_gate (logger+ranking only)."""
        if not self.enabled:
            return "off"
        if self.sample_count < ML_RANKING_THRESHOLD:
            return "off"
        if not self.gate_enabled:
            return "ranking_assist"
        if self.sample_count < ML_GATING_THRESHOLD:
            return "ranking_assist"
        return "full_gate"

    def _vector(self, features: dict[str, Any]) -> list[float]:
        return [float(features.get(k, 0.0) or 0.0) for k in _FEATURE_KEYS]

    @staticmethod
    def _sigmoid(z: float) -> float:
        if z >= 0:
            ez = math.exp(-z)
            return 1.0 / (1.0 + ez)
        ez = math.exp(z)
        return ez / (1.0 + ez)

    def _predict_raw(self, x: list[float]) -> float:
        z = self.bias
        for i, k in enumerate(_FEATURE_KEYS):
            z += self.weights[k] * x[i]
        return z

    def predict_proba(self, features: FeatureVector) -> float:
        raw = [float(getattr(features, k, 0.0)) for k in _FEATURE_KEYS]
        x = [(raw[i] - self.means[i]) / (self.stds[i] if self.stds[i] else 1.0) for i in range(len(raw))]
        return self._sigmoid(self._predict_raw(x))

    def reject(self, features: FeatureVector) -> bool:
        """Only hard-rejects when in full_gate mode with enough samples."""
        if self.mode != "full_gate":
            return False
        p = self.predict_proba(features)
        return p < self.threshold

    def ranking_score(self, features: FeatureVector) -> float:
        """Soft ranking influence: 0.0 to 1.0. Used in ranking_assist and full_gate modes."""
        if self.mode == "off":
            return 0.5
        return self.predict_proba(features)

    def size_multiplier(self, features: FeatureVector) -> float:
        if self.mode == "off":
            return 1.0
        p = self.predict_proba(features)
        return max(0.6, min(1.4, 0.6 + p * 0.8))

    def train(self) -> dict[str, Any]:
        rows = self.storage.training_rows(limit=5000)
        effective_min = ML_RANKING_THRESHOLD if self.enabled else self.min_samples
        if len(rows) < effective_min:
            return {"trained": False, "reason": "not_enough_samples", "samples": len(rows),
                    "needed": effective_min, "mode": self.mode}

        X = [self._vector(r["features"]) for r in rows]
        y = [float(r["label_hit_2r_before_stop"]) for r in rows]

        means = [sum(x[j] for x in X) / len(X) for j in range(len(_FEATURE_KEYS))]
        stds = []
        for j in range(len(_FEATURE_KEYS)):
            var = sum((x[j] - means[j]) ** 2 for x in X) / max(1, len(X) - 1)
            stds.append(var ** 0.5 if var > 1e-12 else 1.0)

        Xn = [[(x[j] - means[j]) / stds[j] for j in range(len(_FEATURE_KEYS))] for x in X]

        w = [self.weights[k] for k in _FEATURE_KEYS]
        b = self.bias
        n = float(len(Xn))

        for _ in range(self.epochs):
            grad_w = [0.0 for _ in w]
            grad_b = 0.0
            for i, x in enumerate(Xn):
                z = b + sum(w[j] * x[j] for j in range(len(w)))
                p = self._sigmoid(z)
                err = p - y[i]
                grad_b += err
                for j in range(len(w)):
                    grad_w[j] += err * x[j]

            grad_b /= n
            for j in range(len(w)):
                grad_w[j] = grad_w[j] / n + self.l2 * w[j]

            b -= self.learning_rate * grad_b
            for j in range(len(w)):
                w[j] -= self.learning_rate * grad_w[j]

        self.bias = b
        self.means = means
        self.stds = stds
        for j, k in enumerate(_FEATURE_KEYS):
            self.weights[k] = w[j]

        correct = 0
        for i, x in enumerate(Xn):
            p = self._sigmoid(self.bias + sum(self.weights[_FEATURE_KEYS[j]] * x[j] for j in range(len(w))))
            pred = 1.0 if p >= self.threshold else 0.0
            if pred == y[i]:
                correct += 1
        acc = correct / len(Xn)

        ts = int(time.time() * 1000)
        self.sample_count = len(rows)
        self.last_train_ts = ts
        self.version = f"ml-{ts}"
        self.storage.save_model(
            version=self.version,
            threshold=self.threshold,
            sample_count=self.sample_count,
            weights={**self.weights, "bias": self.bias, "means": means, "stds": stds},
            metrics={"accuracy": acc, "mode": self.mode},
        )

        return {"trained": True, "samples": self.sample_count, "accuracy": acc,
                "version": self.version, "mode": self.mode}
