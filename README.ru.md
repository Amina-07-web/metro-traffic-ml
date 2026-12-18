# Прогноз почасового трафика на трассе I-94 (Миннеаполис – Сент-Пол)

[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-1.4%2B-F7931E?logo=scikitlearn&logoColor=white)](https://scikit-learn.org/)
[![Dataset: UCI CC BY 4.0](https://img.shields.io/badge/Dataset-UCI%20ID%20492%20(CC%20BY%204.0)-0F2942)](https://archive.ics.uci.edu/dataset/492/metro+interstate+traffic+volume)
[![License: MIT](https://img.shields.io/badge/Code%20License-MIT-2ea44f)](LICENSE)
[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Amina-07-web/metro-traffic-ml/blob/main/project.ipynb)

[English](README.md) | **Русский**

End-to-end ML-пайплайн для прогнозирования почасового потока автомобилей (`0–7 280` авто/ч) на федеральной трассе **Interstate 94** (западное направление, датчик MnDOT **ATR 301**, Миннеаполис – Сент-Пол, США) по календарным и погодным признакам.

В репозитории **рядом сохранены обе версии проекта** — чистый базовый цикл (**v1.0**) и вторая итерация с проверкой гипотез в коде (**v2.0**), чтобы каждый шаг улучшения был прозрачным и воспроизводимым.

---

## Версии проекта: в чём отличие v1.0 и v2.0

| Версия | Ноутбук и презентация | Что внутри / ключевые отличия | Test MAE | Test RMSE | Test R² |
|---|---|---|---:|---:|---:|
| **v1.0 · Базовый цикл** | [`project.ipynb`](project.ipynb)<br>[`presentation.pdf`](presentation.pdf) *(36 слайдов, подробная)* | Только исходный датасет **UCI ID 492** (`40 575` чистых часов), полный EDA, `Pipeline` без утечки, сравнение 6 семейств моделей, Ridge/Lasso, тюнинг и Error Analysis по архивам NWS | **235,7**<br>*(−59 % к baseline)* | 392,5 | 0,961 |
| **v2.0 · Апгрейд** | [`experiments_mit_upgrade.ipynb`](experiments_mit_upgrade.ipynb)<br>[`presentation_15slides.pdf`](presentation_15slides.pdf) *(15 слайдов, 10 мин)* | Построен поверх v1.0 без изменения исходного ноутбука: **`TimeSeriesSplit(gap=168)`**, **`loss="absolute_error"`**, разделение **праздников (`major`/`minor`) + «мосты»**, реальный архив снега и ветра **Open-Meteo ERA5 (MSP)**, **Block Bootstrap (2 000)** и **`quantile=0,65`** (смещение `16:00`: `−146 → −27`) | **201,7**<br>*(−65 % к baseline, `p < 0,001`)* | **328,8** | **0,972** |

* **В чём отличие двух презентаций:**
  * [`presentation_15slides.pdf`](presentation_15slides.pdf) (**v2.0 · 15 слайдов** · [Canva](https://www.canva.com/d/7EGIxE4UZRPmLcZ)) — компактная, ритмичная версия ровно на 10 минут защиты (~40 сек/слайд): сохраняет фото городов, карту США, 4-слойную схему датчика ATR 301, фото бурана и включает результаты **v2.0**.
  * [`presentation.pdf`](presentation.pdf) (**v1.0 · 36 слайдов** · [Canva](https://www.canva.com/d/do9SJ9I9WAFJJeL)) — расширенный документальный разбор с детальными карточками улик сырых данных и пошаговой диагностикой v1.0.

---

## Результаты v1.0: сравнение 6 семейств моделей

| Модель | Train MAE | CV MAE (mean ± std) | Test MAE | Test RMSE | Test R² | Время fit |
|---|---:|---:|---:|---:|---:|---:|
| Dummy (среднее) | 1 743 | 1 737 ± 39 | 1 733 | 1 978 | 0,000 | 0,06 с |
| Linear Regression (baseline) | 582 | 591 ± 18 | 575 | 775 | 0,846 | 0,08 с |
| kNN (`k=5`, `distance`) | 1* | 356 ± 50 | 292 | 478 | 0,942 | 0,06 с |
| Decision Tree (`max_depth=12`) | 232 | 290 ± 49 | 256 | 436 | 0,951 | 0,17 с |
| SVR (RBF, `C=3000`, `ε=50`) | 198 | 309 ± 70 | 240 | 418 | 0,955 | 38,31 с |
| Random Forest (`n=300`) | 158 | 275 ± 48 | 241 | 409 | 0,957 | 4,92 с |
| Gradient Boosting (HGB, default) | 229 | 275 ± 46 | 234 | 385 | 0,962 | 1,76 с |
| **Gradient Boosting (HGB, tuned)** | **225** | **273 ± 46** | **235** | **393** | **0,961** | **6,67 с** |

*\*При `weights="distance"` расстояние от обучающей точки до самой себя равно 0, поэтому Train MAE стремится к нулю по формуле.*

<p align="center">
  <img src="figures/07_model_comparison_cv.png" alt="Сравнение моделей на 5-fold TimeSeriesSplit" width="88%">
</p>

---

## Прогноз на живой неделе (1–8 июля 2018)

<p align="center">
  <img src="figures/15_test_week.png" alt="Факт против прогноза на неделе с 4 июля 2018" width="95%">
</p>

Модель точно воспроизводит оба пика будних дней (`7:00` и `16:00`), перестраивается на однопиковый профиль выходных и ловит праздничный спад **4 июля**, при этом наглядно показывая эффект «моста» утром **5 июля** (завышение ~`1 000` авто/ч).

---

## Задача, данные и пайплайн

* **Прикладная задача:** прогноз нагрузки на трассу заранее на дни вперёд для планирования дорожных работ, настройки светофоров на съездах (*ramp metering*) и графика патрулей. Занижение прогноза в час пик опаснее завышения ночью.
* **Метрики:** главная — **MAE** (машины в час, устойчива к сбоям), вспомогательные — **RMSE** и **R²**.
* **Датасет:** [Metro Interstate Traffic Volume — UCI ML Repository (ID 492)](https://archive.ics.uci.edu/dataset/492/metro+interstate+traffic+volume), John Hogue (2019), DOI `10.24432/C5X60B`, лицензия **CC BY 4.0** (`48 204` исходные записи → `40 575` уникальных часов за `2012–2018` гг., `8` признаков + таргет).

### Очистка и валидация
1. **Дедупликация:** удалено `7 629` повторов одного часа, возникавших при нескольких погодных явлениях одновременно (`traffic_volume` в дублях идентичен).
2. **Ошибки датчика:** физически невозможные `10` часов с `0 K` и `1` час с дождём `9 831,3 мм/ч` заменены на `NaN`.
3. **Разметка праздников:** в исходнике праздники стояли только в `00:00` (`61` строка); `53` даты из колонки `holiday` распространены на все 24 часа (`1 203` часа).
4. **Валидация и Pipeline:** хронологическое разбиение — `train` (`31 842` ч, `2012–2017`) и `test` (`8 733` ч, `2017–2018`, полный годовой цикл), `TimeSeriesSplit(5)`. Вся статистическая обработка (`SimpleImputer`, кастомный `QuantileClipper(0.5%/99.5%)` для `temp_c` и `rain_1h` без обнуления `snow_1h`, `StandardScaler`, `OneHotEncoder(min_frequency=20)`) инкапсулирована в `sklearn.pipeline.Pipeline`.

---

## Ключевые инсайты и Error Analysis

* **Взаимодействие «час × тип дня» определяет поток:** в будни трафик меняется в **20,6 раза** (`303` авто/ч в 2:00 → `6 241` в 16:00), в 7:00 в будни поток в **3,8 раза** выше выходных (`6 061` vs `1 600`), а в праздник в 8:00 падает на **−48 %**. Добавление `hour_daytype` снизило CV MAE линейной модели с `591` до `312,5`, а `Lasso (alpha=0,3)` дал `311,4`, обнулив `62` из `146` избыточных колонок.
* **Календарь на порядки важнее погоды:** топ по `permutation_importance` — `hour_cos`, `hour_sin`, `day_type` и `dayofweek`; компактный набор из 6 календарных признаков даёт CV MAE `266,5` против `274,8` на всех 14.
* **Систематическое занижение в час пик:** в `16:00` среднее смещение составляет `−147` авто/ч (потолок прогноза `6 611` при факте до `7 213`), что напрямую обосновывает квантильный бустинг (`loss="quantile", quantile=0.65`) для продакшена.
* **Разбор крупнейших ошибок на `test` (`3 042–4 401` авто/ч, `2,8 %` часов года):**
  * **Снежные бури в Миннесоте** (`14–15.04.2018` — рекордные `40,1 см` снега и первое *Blizzard Warning* с 1991 г.; `22.01.2018` — `31,5 см`; `05.03.2018` — до `2 дюймов/ч` перед вечерним пиком): `snow_1h = 0` в `99,9 %` часов, поэтому модель не видела силу бурана.
  * **Неофициальные «мосты»:** Чёрная пятница (`24.11.2017`) и утро `05.07.2018` формально числятся буднями, но из-за массовых отгулов поток резко падает.
  * **Неоднородность праздников:** День ветеранов (`10.11.2017`, `88 966` авто/сутки — преимущественно рабочий день) vs Новый год (`01.01.2018`, `41 984` — пустые дороги).
  * **Ненаблюдаемый инцидент:** `05.12.2017 07:00` (ошибка `+3 270`, ясно, `−8 °C`) — вероятно ДТП или гололёд, которых нет в исходных данных.

---

## Апгрейд v2.0: проверка гипотез в коде ([`experiments_mit_upgrade.ipynb`](experiments_mit_upgrade.ipynb))

Отдельный ноутбук **v2.0** закрывает цикл *«диагноз → гипотеза → эксперимент»* (не изменяя базовый `v1.0` в `project.ipynb`) со строгой валидацией **`TimeSeriesSplit(n_splits=5, gap=168)`** (буфер 7 дней между фолдами) и **дневным Block Bootstrap (2 000 ресемплов)**:

| Конфигурация | CV MAE (`gap=168`) | Test MAE | Test RMSE | Test R² | Смещение 16:00 | ΔTest MAE к v1 (95% CI, p-value) |
|---|---:|---:|---:|---:|---:|---:|
| `v1`: HGB baseline (`squared_error`) | 273,7 | 235,7 | 392,5 | 0,961 | −146 | — *(vs RF: −3,8, p = 0,062)* |
| `+A`: `loss="absolute_error"` | 263,4 | 228,8 | 405,5 | 0,958 | −109 | −6,8 `[−11,4; −2,0]`, `p = 0,006` |
| `+B`: Праздники (`major`/`minor`) + мосты | 262,0 | 222,1 | 364,4 | 0,966 | −140 | −13,6 `[−22,8; −6,5]`, `p < 0,001` |
| `+C`: Внешняя погода **Open-Meteo ERA5 (MSP)** | 261,7 | 218,4 | 347,9 | 0,969 | −154 | −17,3 `[−25,5; −9,5]`, `p < 0,001` |
| **`v2`: Полный апгрейд (`A + B + C`)** | **244,6** | **201,7** | **328,8** | **0,972** | **−136** | **−33,9 `[−43,2; −25,4]`, `p < 0,001`** |
| `v2-Q65`: Квантиль (`q=0,65`) + `B + C` | 258,7 | 215,1 | 346,2 | 0,969 | **−27** | Срезает смещение в `16:00` в 5,4×, крупные занижения −40 % |

<p align="center">
  <img src="figures/mit_01_ablation_bootstrap.png" alt="Ablation Study и 95% доверительные интервалы по Block Bootstrap" width="95%">
</p>

На всех 8 сложнейших днях тестового года `v2` сократила дневной MAE на **26–70 %**: День ветеранов **−70 %**, Чёрная пятница **−51 %**, мост 5 июля **−46 %**, Новый год **−44 %**, буран 14 апреля **−35 %**, буря 22 января **−32 %**, шторм 5 марта **−26 %**.

---

## Материалы проекта

* **Основной ноутбук:** [`project.ipynb`](project.ipynb) · [Открыть в Google Colab](https://colab.research.google.com/github/Amina-07-web/metro-traffic-ml/blob/main/project.ipynb)
* **Вторая итерация (Gap CV, Open-Meteo, Bootstrap, Quantile):** [`experiments_mit_upgrade.ipynb`](experiments_mit_upgrade.ipynb) · [Открыть в Google Colab](https://colab.research.google.com/github/Amina-07-web/metro-traffic-ml/blob/main/experiments_mit_upgrade.ipynb)
* **Подробный отчёт:** [`REPORT.md`](REPORT.md)
* **Лаконичная презентация (15 слайдов, 10 мин):** [`presentation_15slides.pdf`](presentation_15slides.pdf) · [Открыть в Canva](https://www.canva.com/d/7EGIxE4UZRPmLcZ)
* **Расширенная презентация (36 слайдов):** [`presentation.pdf`](presentation.pdf) · [Открыть в Canva](https://www.canva.com/d/do9SJ9I9WAFJJeL)
* **Компактная версия для Colab:** [`presentation_colab.ipynb`](presentation_colab.ipynb) · [Открыть в Google Colab](https://colab.research.google.com/github/Amina-07-web/metro-traffic-ml/blob/main/presentation_colab.ipynb)

---

## Структура репозитория

```text
metro-traffic-ml/
├── README.md                      # обзор проекта (English)
├── README.ru.md                   # обзор проекта (Русский)
├── REPORT.md                      # подробный отчёт по проекту
├── project.ipynb                  # основной воспроизводимый ноутбук
├── experiments_mit_upgrade.ipynb  # вторая итерация: Ablation, Open-Meteo ERA5, Bootstrap, Quantile
├── presentation_15slides.pdf      # лаконичная презентация (15 слайдов, 10 мин, Canva)
├── presentation.pdf               # расширенная презентация (36 слайдов, Canva)
├── presentation_colab.ipynb       # компактная презентация для Google Colab
├── data/
│   ├── Metro_Interstate_Traffic_Volume.csv.gz   # UCI ID 492 (CC BY 4.0)
│   └── msp_weather_openmeteo.csv.gz             # архив Open-Meteo ERA5 MSP (CC BY 4.0)
├── figures/                       # 17 графиков из ноутбуков
├── results/
│   ├── metrics.json               # метрики базового цикла
│   └── mit_experiments.json       # результаты второй итерации и бутстрепа
├── requirements.txt               # зависимости Python
└── LICENSE                        # лицензия MIT на код
```

## Быстрый запуск

```bash
git clone https://github.com/Amina-07-web/metro-traffic-ml.git
cd metro-traffic-ml
pip install -r requirements.txt
jupyter notebook project.ipynb
```

Локальная копия датасета UCI лежит в `data/` (лицензия CC BY 4.0); при её отсутствии ноутбук скачивает данные автоматически.

---

**Автор:** Амина ([@Amina-07-web](https://github.com/Amina-07-web))
