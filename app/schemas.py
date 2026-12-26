"""Pydantic-модели: контракт API.

Ограничения ge/le перенесены из диапазонов датасета case01_housing_A.
Невалидный запрос получает 422 с указанием поля, а не NaN в ответе.
"""
from pydantic import BaseModel, Field


class FlatFeatures(BaseModel):
    district:str = Field(default="Арбат", description="Район Москвы")
    dist_to_center_km: float = Field(..., ge=0, le=100, description="До центра, км")
    metro_stations_1km: int = Field(..., ge=0, le=50, description="Станций метро в радиусе 1 км")
    commute_time_min: int = Field(..., ge=1, le=300, description="Время до работы, мин")
    avg_salary_krub: int = Field(..., ge=0, description="Средняя зарплата жителей, тыс. руб")
    crime_index_1_10: int = Field(..., ge=0, le=10, description="Индекс преступности")
    schools_count: int = Field(..., ge=0, description="Число школ")
    schools_avg_rating: float = Field(..., ge=0, le=5, description="Средний рейтинг школ")
    clinics_count: int = Field(..., ge=0, description="Число поликлиник")
    parks_area_ha: float = Field(..., ge=0, description="Парки, га")
    eco_index_1_10: int = Field(..., ge=0, le=10, description="Экология")
    building_density_pct: int = Field(..., ge=0, le=100, description="Плотность застройки, %")
    new_buildings_share_pct: float = Field(..., ge=0, le=100, description="Доля новостроек, %")
    transport_accessibility_1_10: int = Field(..., ge=0, le=10, description="Транспортная доступность")

    model_config = {"json_schema_extra": {
        "example": {
            "district":"Арбат",
            "dist_to_center_km": 3,
            "metro_stations_1km": 4,
            "commute_time_min": 16,
            "avg_salary_krub": 115,
            "crime_index_1_10": 4,
            "schools_count": 6,
            "schools_avg_rating": 4.4,
            "clinics_count": 4,
            "parks_area_ha": 6.5,
            "eco_index_1_10": 9,
            "building_density_pct": 20,
            "new_buildings_share_pct": 2.5,
            "transport_accessibility_1_10": 7,
        }
    }}


class PredictionResponse(BaseModel):
    price_per_sqm_krub: float
    model_version: str
    latency_ms: float


class BatchRequest(BaseModel):
    items: list[FlatFeatures] = Field(..., min_length=1, max_length=1000)


class BatchResponse(BaseModel):
    predictions: list[float]
    model_version: str
    total_latency_ms: float
    count: int

class ExplainResponse(BaseModel):
    price_per_sqm_krub: float
    model_version: str
    top_contributors: dict[str, float]=Field(..., description="топ признаков, сильнее всего повлиявших на цену (в тыс. руб./м^2)")