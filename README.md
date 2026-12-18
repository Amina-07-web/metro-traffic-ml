# I-94 Hourly Traffic Volume Forecasting

[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-1.4%2B-F7931E?logo=scikitlearn&logoColor=white)](https://scikit-learn.org/)
[![Dataset: UCI CC BY 4.0](https://img.shields.io/badge/Dataset-UCI%20ID%20492%20(CC%20BY%204.0)-0F2942)](https://archive.ics.uci.edu/dataset/492/metro+interstate+traffic+volume)
[![License: MIT](https://img.shields.io/badge/Code%20License-MIT-2ea44f)](LICENSE)
[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Amina-07-web/metro-traffic-ml/blob/main/project.ipynb)

**English** | [Русский](README.ru.md)

End-to-end machine learning pipeline for forecasting hourly westbound vehicle volume (`0–7,280` cars/h) on **Interstate 94** between Minneapolis and St. Paul, Minnesota (MnDOT sensor station **ATR 301**) using calendar and weather features.

Built around a strict chronological validation setup (`2012–2017` train → full `2017–2018` test year), `HistGradientBoostingRegressor` cuts test error by **59%** vs. the linear baseline — reaching **Test MAE = 235 cars/h** (`7.1%` of mean volume) and **R² = 0.961** — backed by a real-world error analysis cross-checked against NWS Twin Cities storm archives.

---

## Key Results

| Model | Train MAE | CV MAE (mean ± std) | Test MAE | Test RMSE | Test R² | Fit Time |
|---|---:|---:|---:|---:|---:|---:|
| Dummy (mean) | 1,743 | 1,737 ± 39 | 1,733 | 1,978 | 0.000 | 0.06 s |
| Linear Regression (baseline) | 582 | 591 ± 18 | 575 | 775 | 0.846 | 0.08 s |
| kNN (`k=5`, `distance`) | 1* | 356 ± 50 | 292 | 478 | 0.942 | 0.06 s |
| Decision Tree (`max_depth=12`) | 232 | 290 ± 49 | 256 | 436 | 0.951 | 0.17 s |
| SVR (RBF, `C=3000`, `ε=50`) | 198 | 309 ± 70 | 240 | 418 | 0.955 | 38.31 s |
| Random Forest (`n=300`) | 158 | 275 ± 48 | 241 | 409 | 0.957 | 4.92 s |
| Gradient Boosting (HGB, default) | 229 | 275 ± 46 | 234 | 385 | 0.962 | 1.76 s |
| **Gradient Boosting (HGB, tuned)** | **225** | **273 ± 46** | **235** | **393** | **0.961** | **6.67 s** |

*\*With `weights="distance"`, each training point has zero distance to itself, driving Train MAE near 0 by construction.*

<p align="center">
  <img src="figures/07_model_comparison_cv.png" alt="Model comparison on 5-fold TimeSeriesSplit CV" width="88%">
</p>

---

## Forecast in Action (Test Week: July 1–8, 2018)

<p align="center">
  <img src="figures/15_test_week.png" alt="Actual vs predicted hourly traffic on I-94 during Independence Day week 2018" width="95%">
</p>

The model captures weekday twin peaks (`7:00` and `16:00`), transitions smoothly to the single-peak weekend profile, and follows the mid-week **July 4th** drop — while also exposing a clear post-holiday "bridge" overprediction on **July 5th** morning (~`+1,000` cars/h).

---

## Problem & Data

* **Practical use case:** forecasting highway load days ahead supports lane-closure scheduling, ramp metering, and patrol staffing. Underestimating rush-hour demand is asymmetrically riskier than overestimating quiet overnight hours.
* **Primary metric:** **MAE** (directly interpretable in *cars/hour* and robust to rare sensor anomalies), complemented by **RMSE** and **R²**.
* **Dataset:** [Metro Interstate Traffic Volume — UCI ML Repository (ID 492)](https://archive.ics.uci.edu/dataset/492/metro+interstate+traffic+volume), John Hogue (2019), DOI `10.24432/C5X60B`, license **CC BY 4.0** (`48,204` raw rows → `40,575` unique hours across `2012–2018`, 8 features + target).

### Data Cleaning & Validation Strategy
1. **Deduplication:** removed `7,629` duplicate timestamps caused by multiple simultaneous weather tags per hour (`traffic_volume` is identical across duplicates).
2. **Sensor anomalies:** replaced physically impossible readings (`10` hours at `0 K` and `1` hour at `9,831.3 mm/h` rain) with `NaN` via domain rules.
3. **Holiday coverage:** in the raw data, US holidays were only labeled at `00:00` (`61` rows); propagated the `53` holiday dates across all 24 hours (`1,203` hours).
4. **Chronological split & pipeline:** `train` = `31,842` hours (`2012-10` – `2017-09`), `test` = `8,733` hours (`2017-10` – `2018-09`, one full seasonal cycle), validated via `TimeSeriesSplit(5)`. All fitted transforms (`SimpleImputer`, custom `QuantileClipper(0.5%/99.5%)` scoped strictly to `temp_c` & `rain_1h` so sparse `snow_1h` is preserved, `StandardScaler`, `OneHotEncoder(min_frequency=20)`) live inside a single `sklearn.pipeline.Pipeline`.

---

## Key Analytical Findings & Error Analysis

* **Time × Day-Type interaction drives traffic:** weekday volume swings **20.6×** (`303` cars/h at `02:00` → `6,241` at `16:00`), `07:00` weekday traffic is **3.8×** higher than weekends (`6,061` vs. `1,600`), and weekday holidays drop `08:00` load by **−48%**. Adding explicit `hour_daytype` interactions alone dropped linear model CV MAE from `591` to `312.5`; `Lasso (alpha=0.3)` reached `311.4` while zeroing `62/146` redundant features.
* **Calendar features dominate weather by orders of magnitude:** top permutation importances are `hour_cos`, `hour_sin`, `day_type`, and `dayofweek`; a compact 6-feature calendar subset reaches `CV MAE = 266.5` vs. `274.8` on all 14 features.
* **Systematic rush-hour ceiling:** at `16:00`, predictions show a `−147` cars/h mean bias (capping near `6,611` when actuals reach `7,213`), motivating quantile boosting (`loss="quantile", quantile=0.65`) for production risk control.
* **Real-world forensic audit of top test errors (`3,042–4,401` cars/h, `2.8%` of test hours):**
  * **Major Minnesota blizzards** (`Apr 14–15, 2018` — historic `15.8"` / `40.1 cm` April blizzard & first Blizzard Warning since 1991; `Jan 22, 2018` — `12.4"` snow; `Mar 5, 2018` — `2"/hr` wet snow before evening rush), invisible to the model because `snow_1h = 0` in `99.9%` of hours.
  * **Unofficial bridge days:** Black Friday (`Nov 24, 2017`) and `Jul 5, 2018` morning behave like partial holidays despite being marked `workday`.
  * **Heterogeneous federal holidays:** Veterans Day (`Nov 10, 2017`, `88,966` daily cars — largely a working day) vs. New Year's Day (`Jan 1, 2018`, `41,984` — nearly empty).
  * **Unobserved road incident:** `Dec 5, 2017 07:00` (`+3,270` error on a clear `−8 °C` Tuesday — likely a crash or lane closure absent from the dataset).

---

## Project Artifacts & Links

* **Full Analysis Notebook:** [`project.ipynb`](project.ipynb) · [Open in Google Colab](https://colab.research.google.com/github/Amina-07-web/metro-traffic-ml/blob/main/project.ipynb)
* **Technical Report (RU):** [`REPORT.md`](REPORT.md)
* **Presentation Deck (36 slides, RU):** [`presentation.pdf`](presentation.pdf) · [View in Canva](https://www.canva.com/d/do9SJ9I9WAFJJeL)
* **Compact Colab Presentation:** [`presentation_colab.ipynb`](presentation_colab.ipynb) · [Open in Google Colab](https://colab.research.google.com/github/Amina-07-web/metro-traffic-ml/blob/main/presentation_colab.ipynb)

---

## Repository Structure

```text
metro-traffic-ml/
├── README.md                  # project overview (English)
├── README.ru.md               # project overview (Russian)
├── REPORT.md                  # detailed technical report
├── project.ipynb              # full reproducible EDA, modeling & error analysis notebook
├── presentation.pdf           # 36-slide visual presentation (Canva export)
├── presentation_colab.ipynb   # lightweight presentation notebook for Google Colab
├── data/
│   └── Metro_Interstate_Traffic_Volume.csv.gz
├── figures/                   # generated publication-ready charts (15 PNGs)
├── results/
│   └── metrics.json           # serialized CV, test, regularization & importance metrics
├── requirements.txt           # Python dependencies
└── LICENSE                    # MIT license for code
```

## Quick Start

```bash
git clone https://github.com/Amina-07-web/metro-traffic-ml.git
cd metro-traffic-ml
pip install -r requirements.txt
jupyter notebook project.ipynb
```

A local copy of the UCI dataset is bundled in `data/` (CC BY 4.0) for offline reproducibility; if absent, the notebook fetches it automatically from UCI.

---

**Author:** Amina ([@Amina-07-web](https://github.com/Amina-07-web))
