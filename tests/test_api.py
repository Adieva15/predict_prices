"""Тесты API через TestClient.

Требуют обученной модели (models/mlp_housing.pt).
Если артефакта нет — тесты предсказания пропускаются с пояснением.
"""
from pathlib import Path

import pytest

MODEL_PATH = Path(__file__).resolve().parent.parent / "models" / "mlp_housing.pt"
has_model = MODEL_PATH.exists()

from fastapi.testclient import TestClient

from app.main import app

# client = TestClient(app)
@pytest.fixture(scope="module")
def client():
  with TestClient(app) as c:
    yield c

VALID = {
    "district":"Арбат", "dist_to_center_km": 3, "metro_stations_1km": 4, "commute_time_min": 16,
    "avg_salary_krub": 115, "crime_index_1_10": 4, "schools_count": 6,
    "schools_avg_rating": 4.4, "clinics_count": 4, "parks_area_ha": 6.5,
    "eco_index_1_10": 9, "building_density_pct": 20,
    "new_buildings_share_pct": 2.5, "transport_accessibility_1_10": 7,
}


def test_health_always_alive(client):
    assert client.get("/health").json()["status"] == "alive"


@pytest.mark.skipif(not has_model, reason="Сначала выполните scripts/train_model.py")
def test_ready_with_model(client):
    assert client.get("/ready").json()["status"] == "ready"


@pytest.mark.skipif(not has_model, reason="Сначала выполните scripts/train_model.py")
def test_predict_valid_returns_reasonable_price(client):
    r = client.post("/predict", json=VALID)
    assert r.status_code == 200
    price = r.json()["price_per_sqm_krub"]
    assert 100 <= price <= 900  # реалистичный диапазон датасета


@pytest.mark.skipif(not has_model, reason="Сначала выполните scripts/train_model.py")
def test_predict_invalid_gets_422(client):
    bad = dict(VALID, crime_index_1_10=42)  # вне диапазона
    assert client.post("/predict", json=bad).status_code == 422


@pytest.mark.skipif(not has_model, reason="Сначала выполните scripts/train_model.py")
def test_predict_batch(client):
    # данные: центр, средний вар, удаленный район
    items=[dict(VALID, dist_to_center_km=1),
    dict(VALID, dist_to_center_km=5),
    dict(VALID, dist_to_center_km=60)]
    r = client.post("/predict/batch", json={'items':items})
    assert r.status_code == 200

    data = r.json()
    assert data['count']==3
    assert len(data['predictions'])==3
    assert data['total_latency_ms']>0
