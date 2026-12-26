# Учебный ML-микросервис: FastAPI + PyTorch

Предсказание цены м2 по районам Москвы (кейс 1 курса).
Модель — MLP из лабораторной 6, артефакт + StandardScaler сохраняются вместе.

## Структура проекта

```
ml-service/
├── app/
│   ├── main.py       # FastAPI: эндпоинты, lifespan
│   ├── schemas.py    # Pydantic: контракт запросов/ответов
│   ├── model.py      # MLP, загрузка артефакта, препроцессинг
│   ├── config.py     # пути, список признаков, DROP_LEAK
│   └── metrics.py    # счётчики (учебная замена Prometheus)
├── data/case01_housing_A.csv
├── models/           # сюда падает mlp_housing.pt
├── scripts/train_model.py
├── tests/test_api.py
├── requirements.txt
└── Dockerfile
```

## Быстрый старт (без Docker)

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt

python scripts/train_model.py    # обучит модель и создаст models/mlp_housing.pt

uvicorn app.main:app --reload    # сервис на http://127.0.0.1:8000
```

Swagger-документация: http://127.0.0.1:8000/docs

## Эндпоинты

| Эндпоинт | Метод | Назначение |
|---|---|---|
| /health | GET | Жив ли сервис (liveness) |
| /ready | GET | Загружена ли модель (readiness) |
| /info | GET | Версия, признаки, метрики на test |
| /predict | POST | Предсказание для одного объекта |
| /predict/batch | POST | Пакетное предсказание (до 1000) |
| /metrics | GET | Счётчики запросов и латентность |

## Пример запроса

```bash
curl -X POST http://127.0.0.1:8000/predict \
  -H "Content-Type: application/json" \
  -d '{
    "dist_to_center_km": 3, "metro_stations_1km": 4, "commute_time_min": 16,
    "avg_salary_krub": 115, "crime_index_1_10": 4, "schools_count": 6,
    "schools_avg_rating": 4.4, "clinics_count": 4, "parks_area_ha": 6.5,
    "eco_index_1_10": 9, "building_density_pct": 20,
    "new_buildings_share_pct": 2.5, "transport_accessibility_1_10": 7
  }'
```

Ответ:

```json
{"price_per_sqm_krub": 512.4, "model_version": "1.0.0", "latency_ms": 1.8}
```

## Данные

`case01_housing_A.csv`: 500 строк, 36 районов Москвы, целевая — `price_per_sqm_krub`.

Признак `rent_price_krub_sqm` **исключён из модели** (DROP_LEAK в config.py):
его корреляция с таргетом ~0.97 — классическая утечка данных. В реальном
сервисе клиент не знает цену аренды м2, поэтому контракт API её не содержит.

## Задания для самостоятельной работы

1. Запустите обучение, сравните MLP и Ridge в выводе scripts/train_model.py.  

убрала повторный transform(), R2 стал адекватным положительным числом
    ```bash  
    ridge = Ridge().fit(x_tr.numpy(), y_tr.numpy())
    ```  
  Ridge R2= 0.630  
  MLP R2= 0.660  

2. Проверьте: что будет, если убрать weight_decay? (train/val разойдутся)
``` bash

epoch  50 | train MSE   8466.2 | val MSE  10003.9
epoch 100 | train MSE   3605.1 | val MSE   4449.1
epoch 150 | train MSE   3041.2 | val MSE   3512.3
epoch 200 | train MSE   2600.2 | val MSE   3272.3
epoch 250 | train MSE   1839.3 | val MSE   3148.6
epoch 300 | train MSE   2747.0 | val MSE   3071.2
epoch 350 | train MSE   2720.7 | val MSE   3033.5
epoch 400 | train MSE   1568.5 | val MSE   2996.6
Ранняя остановка на эпохе 436, лучший val MSE = 2968.4
MLP (test): R2 = 0.660, MAE = 49.0 тыс. руб/м2

без  weight_decay
Ridge baseline (test): R2 = 0.630
epoch  50 | train MSE   6320.7 | val MSE   7826.9
epoch 100 | train MSE   2462.7 | val MSE   3778.9
epoch 150 | train MSE   2902.8 | val MSE   3387.3
epoch 200 | train MSE   2519.2 | val MSE   3243.8
epoch 250 | train MSE   1949.5 | val MSE   3235.6
epoch 300 | train MSE   2447.4 | val MSE   3230.4
Ранняя остановка на эпохе 308, лучший val MSE = 3186.9
MLP (test): R2 = 0.647, MAE = 50.7 тыс. руб/м2

```  
без штрафа тренировочные анные быстрее начали подгоняться ( на 50-ой эпохе train mse упал до 6320.7 вместо 8466.2). рання отсановка произошла намного раньше чем с регуляризацией, ошибка на новых данных выросла, r2 тоже упал.  

3. Замените AdamW на Adam с weight_decay=0.1 и убедитесь, что регуляризация
   почти не работает — объясните, почему (L2-градиент тонет в адаптивных шагах).

``` bash
AdamW (вычисляет шаг градиента без штрафа, затем вычитает долю весов. штраф пропорционален размеру весов)

epoch  50 | train MSE   8466.2 | val MSE  10003.9
epoch 100 | train MSE   3605.1 | val MSE   4449.1
epoch 150 | train MSE   3041.2 | val MSE   3512.3
epoch 200 | train MSE   2600.2 | val MSE   3272.3
epoch 250 | train MSE   1839.3 | val MSE   3148.6
epoch 300 | train MSE   2747.0 | val MSE   3071.2
epoch 350 | train MSE   2720.7 | val MSE   3033.5
epoch 400 | train MSE   1568.5 | val MSE   2996.6
Ранняя остановка на эпохе 436, лучший val MSE = 2968.4
MLP (test): R2 = 0.660, MAE = 49.0 тыс. руб/м2


Adam, weight_decay=0.1 (прибавляет штраф к градиенту функции, потом извлекает корень, поэтому вместе с градиентой растет и штраф)

epoch  50 | train MSE   6320.2 | val MSE   7781.6
epoch 100 | train MSE   2466.4 | val MSE   3769.1
epoch 150 | train MSE   2914.1 | val MSE   3391.6
epoch 200 | train MSE   2547.3 | val MSE   3237.5
epoch 250 | train MSE   1949.6 | val MSE   3239.1
Ранняя остановка на эпохе 281, лучший val MSE = 3191.8
MLP (test): R2 = 0.647, MAE = 50.8 тыс. руб/м2

```  

4. Добавьте `district` через pd.get_dummies: изменятся ли метрики? 
``` bash   

Ridge baseline (test): R2 = 0.630
epoch  50 | train MSE   6320.7 | val MSE   7826.9
epoch 100 | train MSE   2462.7 | val MSE   3778.9
epoch 150 | train MSE   2902.8 | val MSE   3387.3
epoch 200 | train MSE   2519.2 | val MSE   3243.8
epoch 250 | train MSE   1949.5 | val MSE   3235.6
epoch 300 | train MSE   2447.4 | val MSE   3230.4
Ранняя остановка на эпохе 308, лучший val MSE = 3186.9
MLP (test): R2 = 0.647, MAE = 50.7 тыс. руб/м2

with disrtict
Ridge baseline (test): R2 = 0.982
epoch  50 | train MSE   1376.7 | val MSE   2112.8
epoch 100 | train MSE    569.3 | val MSE   1166.8
epoch 150 | train MSE    400.4 | val MSE    786.6
epoch 200 | train MSE    141.2 | val MSE    617.9
epoch 250 | train MSE    204.6 | val MSE    508.0
epoch 300 | train MSE    211.7 | val MSE    446.4
epoch 350 | train MSE    141.7 | val MSE    386.5
epoch 400 | train MSE    116.3 | val MSE    350.3
epoch 450 | train MSE     83.1 | val MSE    317.9
epoch 500 | train MSE     81.7 | val MSE    297.2
MLP (test): R2 = 0.974, MAE = 13.0 тыс. руб/м2
```  
Ridge объясняет 98,2% разброса цен, MLP - 97,4%. При добавлении признака district количество признаков выросло с 13 до 49, из-за чего 500 эпох нейросети не хватало для полной сходимости, после изменения кол-ва эпох на 1500, модель смогла доучиться, и у нее снизились значения ошибок и увеличилась R2   
``` bash
Ridge baseline (test): R2 = 0.982
epoch  50 | train MSE   1376.7 | val MSE   2112.8
epoch 100 | train MSE    569.3 | val MSE   1166.8
epoch 150 | train MSE    400.4 | val MSE    786.6
epoch 200 | train MSE    141.2 | val MSE    617.9
epoch 250 | train MSE    204.6 | val MSE    508.0
epoch 300 | train MSE    211.7 | val MSE    446.4
epoch 350 | train MSE    141.7 | val MSE    386.5
epoch 400 | train MSE    116.3 | val MSE    350.3
epoch 450 | train MSE     83.1 | val MSE    317.9
epoch 500 | train MSE     81.7 | val MSE    297.2
epoch 550 | train MSE     73.4 | val MSE    281.5
epoch 600 | train MSE     84.5 | val MSE    269.0
epoch 650 | train MSE     78.3 | val MSE    269.2
Ранняя остановка на эпохе 691, лучший val MSE = 249.2
MLP (test): R2 = 0.975, MAE = 12.6 тыс. руб/м2
```
  
5. Добавьте эндпоинт `/predict/explain`: вклад признаков (коэффициенты Ridge
или permutation importance).
   
эндпоинт поочерёдно заменяет каждый входной признак на среднее значение по выборке и вычисляет разницу между базовым прогнозом и прогнозом без этого признака.  
{
  "price_per_sqm_krub": 589.7,
  "model_version": "1.0.0",
  "top_contributors": {
    "district_Арбат": 144.27,
    "dist_to_center_km": 92.74,
    "commute_time_min": 30.35,
    "crime_index_1_10": 19.8,
    "district_Некрасовка": 17.92,
    "district_Куркино": 16.24,
    "district_Ясенево": 13.44,
    "district_Бибирево": 12.31,
    "district_Левобережный": 11.34,
    "district_Митино": 11.03
  }
}  
![вклад признаков](image.png)  
итоговая цена 589,7 тыс.руб.  
престижные районы: Арбат (), потом Некрасвока, Ясенево, Бибирево, Левобережный, Митино  

6. Напишите тест, проверяющий корректность `/predict/batch` на 3 объектах.
![test_predict_batch](image-1.png)



```bash
data = r.json()
    assert data['count']==3 #сервер отчитался об обработке 
    assert len(data['predictions'])==3 ровно 3 объектов #сервер действительно вернул 3 цены
    assert data['total_latency_ms']>0 #Время выполнения батча
```  

## Контрольные вопросы к защите

1. Чем liveness отличается от readiness и зачем нужны оба?  
liveness смотрит не завис ли сервер, readiness - готов ли принимать запросы  
2. Почему модель загружается в lifespan, а не при каждом запросе?  
позволяет многвенно получать ответ с файла .pt, хранит модель в оперативной памяти  
3. Почему scaler — часть модели и что случится, если его потерять?  
все поплывет, тк изначально с помощью него были нормализованы числа, на которых обучается модель  
4. Почему признак цены аренды недопустим в API-контракте?  
чтобы модель не подглядывала при обучении ( аренда напрямую связана со стоимостью кв) + клиенты сначала должны узнавать рыночную стоимость кв, а потом уже арендную  
5. Что произойдёт при запросе с `crime_index_1_10 = 42` и почему это хорошо?  
сработает пайдентик валидация, вернет клиенту 422 ошибку. без обработки модель просто выведет бесмысленную цену.     