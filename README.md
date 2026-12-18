# Прогноз почасового трафика на трассе I-94 (Миннеаполис – Сент-Пол)

Финальный проект по курсу классического машинного обучения (`scikit-learn`, без нейросетей).  
**Автор:** Амина

---

## О проекте

* **Задача:** регрессия — прогнозирование почасового потока автомобилей (`traffic_volume`, от `0` до `7 280` машин/ч) на трассе **Interstate 94** (датчик MnDOT ATR 301, западное направление) по календарным и погодным признакам.
* **Датасет:** [Metro Interstate Traffic Volume — UCI ML Repository (ID 492)](https://archive.ics.uci.edu/dataset/492/metro+interstate+traffic+volume), автор John Hogue (2019), лицензия **CC BY 4.0** (`48 204` исходных записей → `40 575` уникальных часов за `2012–2018` гг.).
* **Метрики:** главная — **MAE** (машины в час), вспомогательные — **RMSE** и **R²**.
* **Лучшая модель:** `HistGradientBoostingRegressor` (после подбора гиперпараметров на `TimeSeriesSplit`) — **Test MAE = 235 авто/ч** (`7,1 %` от среднего), **Test RMSE = 392**, **Test R² = 0,961** (−59 % ошибки относительно базовой линейной регрессии).

---

## Презентация

* **PDF в репозитории:** [`presentation.pdf`](presentation.pdf) (36 слайдов)
* **Онлайн в Canva:** [Открыть презентацию](https://www.canva.com/d/do9SJ9I9WAFJJeL)
* **Версия для Google Colab:** [`presentation_colab.ipynb`](presentation_colab.ipynb)

---

## Основные результаты

Хронологическое разбиение: `train` (`31 842` часа, `2012–2017`) и `test` (`8 733` часа, последний полный год `2017–2018`). Вся предобработка (`SimpleImputer`, `QuantileClipper`, `StandardScaler`, `OneHotEncoder`) вынесена в `sklearn.pipeline.Pipeline` — утечка данных исключена.

| Модель | Train MAE | CV MAE (mean ± std) | Test MAE | Test RMSE | Test R² |
|---|---:|---:|---:|---:|---:|
| Dummy (среднее) | 1 743 | 1 737 ± 39 | 1 733 | 1 978 | 0,000 |
| Linear Regression (baseline) | 582 | 591 ± 18 | 575 | 775 | 0,846 |
| kNN (tuned) | 1 | 356 ± 50 | 292 | 478 | 0,942 |
| Decision Tree | 232 | 290 ± 49 | 256 | 436 | 0,951 |
| SVR (RBF) | 196 | 308 ± 68 | 242 | 418 | 0,955 |
| Random Forest | 158 | 275 ± 48 | 241 | 409 | 0,957 |
| **Gradient Boosting (HGB, tuned)** | **225** | **273 ± 46** | **235** | **392** | **0,961** |

### Главные выводы
* В сырых данных устранены `7 629` дублей по `date_time`, ошибки датчика (`temp = 0 K`, `rain_1h = 9 831 мм/ч`) и неполная разметка праздников (`61` строка → `1 203` часа).
* Взаимодействие `hour_daytype` снизило CV MAE линейной модели с `591` до `313`; `Lasso (alpha=0,3)` дал `311,4`, занулив `63` из `146` признаков. По `permutation_importance` `6` календарных признаков улучшают CV MAE бустинга с `275,4` до `266,5`.
* Разбор крупнейших ошибок на `test` (`Error Analysis`) подтвердился архивами NWS Twin Cities: исторический апрельский буран `14–15.04.2018` (`40 см` снега при `snow_1h = 0` в данных), зимние штормы `22.01` и `05.03.2018`, Чёрная пятница `24.11.2017` и различие между рабочими (`Veterans Day`) и нерабочими (`New Years Day`) праздниками.

---

## Структура репозитория

```text
metro-traffic-ml/
├── project.ipynb              # основной ноутбук с полным циклом анализа и обучения
├── REPORT.md                  # подробный отчёт по проекту (4–6 страниц)
├── presentation.pdf           # презентация (36 слайдов, экспорт из Canva)
├── presentation_colab.ipynb   # компактная презентация для Google Colab
├── data/
│   └── Metro_Interstate_Traffic_Volume.csv.gz
├── figures/                   # графики, построенные в project.ipynb
├── results/
│   └── metrics.json           # сводка итоговых метрик
└── requirements.txt           # зависимости Python
```

## Запуск локально или в Google Colab

```bash
pip install -r requirements.txt
jupyter notebook project.ipynb
```

Ноутбук выполняется сверху вниз без ошибок; если локального архива в `data/` нет, данные автоматически скачиваются с UCI ML Repository.
