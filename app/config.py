"""Конфигурация сервиса: пути, имена признаков, константы."""
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent

DATA_PATH = BASE_DIR / "data" / "case01_housing_A.csv"
MODEL_PATH = BASE_DIR / "models" / "mlp_housing.pt"

MODEL_VERSION = "1.0.0"

# Целевая переменная (цена м2, тыс. руб.)
TARGET = "price_per_sqm_krub"

# Признак-спойлер: цена аренды м2 (корреляция с таргетом ~0.97).
# В API его быть НЕ должно: реальный клиент не знает цену аренды,
# когда хочет узнать цену покупки. Это классическая утечка данных.
DROP_LEAK = ["rent_price_krub_sqm"]

# Категориальный признак, исключён из baseline-версии модели.
# Задание со звёздочкой: добавить one-hot через pd.get_dummies.
CAT_COLS = ["district"]

# Числовые признаки в порядке, зафиксированном при обучении.
# ПОРЯДОК МЕНЯТЬ НЕЛЬЗЯ: модель обучена именно на такой последовательности.
FEATURES = [
    "dist_to_center_km",
    "metro_stations_1km",
    "commute_time_min",
    "avg_salary_krub",
    "crime_index_1_10",
    "schools_count",
    "schools_avg_rating",
    "clinics_count",
    "parks_area_ha",
    "eco_index_1_10",
    "building_density_pct",
    "new_buildings_share_pct",
    "transport_accessibility_1_10",
]
