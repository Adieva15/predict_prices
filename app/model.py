"""Загрузка артефакта модели, препроцессинг, инференс.

Артефакт mlp_housing.pt — это словарь PyTorch:
    state_dict  : веса MLP
    n_in        : число входных признаков
    hidden      : размеры скрытых слоёв
    scaler_mean, scaler_scale : параметры StandardScaler (fit только на train!)
    features    : список признаков в порядке обучения
    metadata    : версия, дата обучения, метрики на test

ВАЖНО: scaler — часть модели. Если на проде данные нормализуются
другими средними/стандартами, предсказания тихо поплывут.
"""
from __future__ import annotations

import datetime as dt
from typing import Any

import numpy as np
import torch
import torch.nn as nn
from sklearn.preprocessing import StandardScaler

from .config import FEATURES, MODEL_PATH, CAT_COLS
import pandas as pd

class MLP(nn.Module):
    """Многослойный персептрон для регрессии.

    Архитектура: Linear -> ReLU [-> Dropout] -> ... -> Linear(1).
    На табличных данных dropout часто вредит — по умолчанию выключен.
    """

    def __init__(self, n_in: int, hidden: tuple[int, ...] = (64, 32), p_drop: float = 0.0):
        super().__init__()
        layers: list[nn.Module] = []
        prev = n_in
        for h in hidden:
            layers.append(nn.Linear(prev, h))
            layers.append(nn.ReLU())
            if p_drop > 0:
                layers.append(nn.Dropout(p_drop))
            prev = h
        layers.append(nn.Linear(prev, 1))
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x).squeeze(-1)


def save_artifact(path, model: MLP, scaler: StandardScaler, features: list[str], metadata: dict[str, Any]) -> None:
    torch.save(
        {
            "state_dict": model.state_dict(),
            "n_in": len(features),
            "hidden": (64, 32),
            "scaler_mean": scaler.mean_,
            "scaler_scale": scaler.scale_,
            "features": features,
            "metadata": metadata,
        },
        path,
    )


def load_artifact(path=MODEL_PATH) -> dict[str, Any] | None:
    if not path.exists():
        return None
    raw = torch.load(path, map_location="cpu", weights_only=False)
    model = MLP(n_in=raw["n_in"], hidden=raw["hidden"])
    model.load_state_dict(raw["state_dict"])
    model.eval()

    scaler = StandardScaler()
    scaler.mean_ = np.asarray(raw["scaler_mean"], dtype=np.float64)
    scaler.scale_ = np.asarray(raw["scaler_scale"], dtype=np.float64)
    scaler.var_ = scaler.scale_ ** 2
    scaler.n_features_in_ = len(raw["features"])

    return {
        "model": model,
        "scaler": scaler,
        "features": raw["features"],
        "metadata": raw["metadata"],
    }


def prepare_features(record: dict[str, Any], scaler: StandardScaler, features: list[str]) -> torch.Tensor:
    """Словарь признаков -> тензор (1, n) в том же порядке, что при обучении."""
    target_cols = list(FEATURES)
    df = pd.DataFrame([record])
    if any(col in df.columns for col in CAT_COLS):
        df = pd.get_dummies(df, columns=CAT_COLS, dtype=np.float64)
    df = df.reindex(columns=features, fill_value=0.0)

    x_scaled = scaler.transform(df.to_numpy(dtype=np.float64))
    return torch.tensor(x_scaled, dtype=torch.float32)


def predict_batch(model: MLP, x: torch.Tensor) -> torch.Tensor:
    """Инференс. inference_mode экономит память и отключает автоградиент."""
    with torch.inference_mode():
        return model(x)


def default_metadata(metrics: dict[str, float]) -> dict[str, Any]:
    return {
        "model_version": "1.0.0",
        "trained_at": dt.datetime.now().isoformat(timespec="seconds"),
        "metrics_on_test": metrics,
        "n_features": len(FEATURES),
        "leaked_features_dropped": ["rent_price_krub_sqm"],
    }
