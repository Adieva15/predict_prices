"""FastAPI-сервис предсказания цены жилья.

Модель загружается ОДИН раз при старте приложения (lifespan),
а не при каждом запросе: загрузка PyTorch-модели занимает секунды.
"""
from contextlib import asynccontextmanager

import time

import torch
from fastapi import FastAPI, HTTPException

from .config import MODEL_PATH, MODEL_VERSION
from .metrics import metrics
from .model import load_artifact, prepare_features, predict_batch
from .schemas import ExplainResponse, BatchRequest, BatchResponse, FlatFeatures, PredictionResponse

state: dict = {"artifact": None}


@asynccontextmanager
async def lifespan(app: FastAPI):
    state["artifact"] = load_artifact(MODEL_PATH)
    if state["artifact"] is None:
        print(f"[WARN] Модель не найдена: {MODEL_PATH}")
        print("       Сначала выполните: python scripts/train_model.py")
    yield
    state["artifact"] = None


app = FastAPI(
    title="Housing Price API",
    description="Учебный микросервис ML: предсказание цены м2 по районам Москвы",
    version=MODEL_VERSION,
    lifespan=lifespan,
)


def _require_model() -> dict:
    if state["artifact"] is None:
        raise HTTPException(
            status_code=503,
            detail="Модель не загружена. Запустите python scripts/train_model.py и перезапустите сервис.",
        )
    return state["artifact"]


# ---------- Health / Readiness ----------

@app.get("/health", tags=["system"])
def health():
    """Liveness: сервис жив и отвечает. Отвечает всегда, даже без модели."""
    return {"status": "alive"}


@app.get("/ready", tags=["system"])
def ready():
    """Readiness: готов ли сервис к инференсу (модель загружена)."""
    if state["artifact"] is None:
        return {"status": "not_ready", "reason": "model_not_loaded"}
    return {"status": "ready"}


# ---------- Info ----------

@app.get("/info", tags=["system"])
def info():
    """Метаданные модели: версия, дата обучения, признаки, метрики на test."""
    artifact = _require_model()
    meta = artifact["metadata"]
    return {
        "model_version": meta.get("model_version"),
        "trained_at": meta.get("trained_at"),
        "features": artifact["features"],
        "metrics_on_test": meta.get("metrics_on_test"),
        "note": "Порядок признаков фиксирован обучением; сверяйтесь с этим списком.",
    }


# ---------- Predict ----------

@app.post("/predict", response_model=PredictionResponse, tags=["ml"])
def predict(feat: FlatFeatures):
    """Предсказание цены м2 для одного объекта."""
    artifact = _require_model()
    t0 = time.perf_counter()
    x = prepare_features(feat.model_dump(), artifact["scaler"], artifact["features"])
    pred = predict_batch(artifact["model"], x).item()
    latency = (time.perf_counter() - t0) * 1000
    metrics.inc("predict_total")
    metrics.observe_latency(latency / 1000)
    return PredictionResponse(
        price_per_sqm_krub=round(pred, 1),
        model_version=artifact["metadata"].get("model_version", MODEL_VERSION),
        latency_ms=round(latency, 2),
    )


@app.post("/predict/batch", response_model=BatchResponse, tags=["ml"])
def predict_batch_endpoint(batch: BatchRequest):
    """Пакетное предсказание: до 1000 объектов за один прогон через модель."""
    artifact = _require_model()
    t0 = time.perf_counter()
    rows = [item.model_dump() for item in batch.items]
    x = torch.cat([prepare_features(r, artifact["scaler"], artifact["features"]) for r in rows], dim=0)
    preds = predict_batch(artifact["model"], x).tolist()
    latency = (time.perf_counter() - t0) * 1000
    metrics.inc("batch_total")
    metrics.observe_latency(latency / 1000)
    return BatchResponse(
        predictions=[round(p, 1) for p in preds],
        model_version=artifact["metadata"].get("model_version", MODEL_VERSION),
        total_latency_ms=round(latency, 2),
        count=len(preds),
    )


# ---------- Metrics ----------

@app.get("/metrics", tags=["system"])
def service_metrics():
    """Счётчики сервиса: число предсказаний, средняя латентность, ошибки."""
    return metrics.snapshot()


# explain
@app.post("/predict/explain", tags=["ml"])
def predict_explain(feat:FlatFeatures):
    """объяснение предсказания, вклад каждого признака в цену м2, с помощью permutation importance """
    artifact = _require_model()
    features = artifact["features"]

    x = prepare_features(feat.model_dump(), artifact["scaler"], features)
    pred = predict_batch(artifact["model"], x).item()
    # по одному обнуляем признаки
    n_feat = len(features)
    x_pertubed = x.repeat(n_feat, 1)
    for i in range(n_feat):
        x_pertubed[i, i]=0.0

    preds = predict_batch(artifact["model"], x_pertubed).tolist()
    impacts = {
        name: round(pred-p, 2) for name, p in zip(features, preds)
    }

    top_impacts = dict(
        sorted(impacts.items(), key=lambda item: abs(item[1]), reverse=True)[:10]
    )

    return ExplainResponse(
        price_per_sqm_krub=round(pred, 1),
        model_version=artifact["metadata"].get("model_version", MODEL_VERSION),
        top_contributors=top_impacts
        )
