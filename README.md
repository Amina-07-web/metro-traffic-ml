# I-94 Hourly Traffic Volume Forecasting

[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-1.4%2B-F7931E?logo=scikitlearn&logoColor=white)](https://scikit-learn.org/)
[![Dataset: UCI CC BY 4.0](https://img.shields.io/badge/Dataset-UCI%20ID%20492%20(CC%20BY%204.0)-0F2942)](https://archive.ics.uci.edu/dataset/492/metro+interstate+traffic+volume)
[![License: MIT](https://img.shields.io/badge/Code%20License-MIT-2ea44f)](LICENSE)
[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Amina-07-web/metro-traffic-ml/blob/main/project.ipynb)

**English** | [Русский](README.ru.md)

End-to-end machine learning pipeline for forecasting hourly westbound vehicle volume (`0–7,280` cars/h) on **Interstate 94** between Minneapolis and St. Paul, Minnesota (MnDOT sensor station **ATR 301**) using calendar and weather features.

The repository preserves **both stages of the project side by side** — the clean core cycle (**v1.0**) and the hypothesis-driven follow-up upgrade (**v2.0**) — so every improvement is directly auditable and reproducible.

---

## Project Versions: v1.0 vs v2.0

| Version | Notebook & Presentation | What's Inside / Key Differences | Test MAE | Test RMSE | Test R² |
|---|---|---|---:|---:|---:|
| **v1.0 · Core Pipeline** | [`project.ipynb`](project.ipynb)<br>[`presentation.pdf`](presentation.pdf) *(36 slides, extended)* | Pure **UCI ID 492** dataset (`40,575` clean hours), full EDA, leakage-free `Pipeline`, comparison of 6 classical ML families, Ridge/Lasso, tuning, and NWS Error Analysis | **235.7**<br>*(−59% vs. linear)* | 392.5 | 0.961 |
| **v2.0 · Upgrade** | [`experiments_mit_upgrade.ipynb`](experiments_mit_upgrade.ipynb)<br>[`presentation_15slides.pdf`](presentation_15slides.pdf) *(15 slides, 10 min)* | Built on top of v1.0 without altering it: **`TimeSeriesSplit(gap=168)`**, **`loss="absolute_error"`**, split **major/minor holidays + bridges**, external **Open-Meteo ERA5 (MSP)** snowfall/wind data, **2,000-resample Block Bootstrap**, and **`quantile=0.65`** (`16:00` bias `−146 → −27`) | **201.7**<br>*(−65% vs. linear, `p < 0.001`)* | **328.8** | **0.972** |

* **Why two presentations?**
  * [`presentation_15slides.pdf`](presentation_15slides.pdf) (**v2.0 · 15 slides** · [Canva](https://www.canva.com/d/7EGIxE4UZRPmLcZ)) — crisp 10-minute defense deck (~40 s/slide) keeping the city photos, ATR 301 sensor cutaway, and adding the **v2.0** experimental results.
  * [`presentation.pdf`](presentation.pdf) (**v1.0 · 36 slides** · [Canva](https://www.canva.com/d/do9SJ9I9WAFJJeL)) — extended documentary deep-dive covering raw CSV evidence boards and step-by-step v1.0 diagnostics.

---

## v1.0 Results: 6 Classical ML Families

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

## v2.0 Upgrade: Closing the Hypothesis Loop ([`experiments_mit_upgrade.ipynb`](experiments_mit_upgrade.ipynb))

To close the *diagnosis → hypothesis → experiment* loop without modifying `v1.0` (`project.ipynb`), **v2.0** tests every finding from Error Analysis under a stricter **`TimeSeriesSplit(n_splits=5, gap=168)`** (7-day buffer between folds) and **daily Block Bootstrap (2,000 resamples)**:

| Configuration | CV MAE (`gap=168`) | Test MAE | Test RMSE | Test R² | 16:00 Bias | ΔTest MAE vs. v1 (95% CI, p-value) |
|---|---:|---:|---:|---:|---:|---:|
| `v1`: HGB baseline (`squared_error`) | 273.7 | 235.7 | 392.5 | 0.961 | −146 | — *(vs. RF: −3.8, p = 0.062)* |
| `+A`: `loss="absolute_error"` | 263.4 | 228.8 | 405.5 | 0.958 | −109 | −6.8 `[−11.4, −2.0]`, `p = 0.006` |
| `+B`: Split holidays (`major`/`minor`) + bridges | 262.0 | 222.1 | 364.4 | 0.966 | −140 | −13.6 `[−22.8, −6.5]`, `p < 0.001` |
| `+C`: External weather **Open-Meteo ERA5 (MSP)** | 261.7 | 218.4 | 347.9 | 0.969 | −154 | −17.3 `[−25.5, −9.5]`, `p < 0.001` |
| **`v2`: Full Upgrade (`A + B + C`)** | **244.6** | **201.7** | **328.8** | **0.972** | **−136** | **−33.9 `[−43.2, −25.4]`, `p < 0.001`** |
| `v2-Q65`: Quantile (`q=0.65`) + `B + C` | 258.7 | 215.1 | 346.2 | 0.969 | **−27** | Cuts `16:00` bias 5.4× & large underpredictions −40% |

<p align="center">
  <img src="figures/mit_01_ablation_bootstrap.png" alt="Ablation study and 2,000-resample daily Block Bootstrap 95% CIs" width="95%">
</p>

Across all 8 hardest days of the test year, `v2` cuts daily MAE by **26–70%**: Veterans Day **−70%**, Black Friday **−51%**, July 5 bridge **−46%**, New Year's Day **−44%**, April 14 blizzard **−35%**, Jan 22 storm **−32%**, and March 5 storm **−26%**.

---

## Project Artifacts & Links

* **Core Analysis Notebook:** [`project.ipynb`](project.ipynb) · [Open in Google Colab](https://colab.research.google.com/github/Amina-07-web/metro-traffic-ml/blob/main/project.ipynb)
* **Follow-up Experiments (Gap CV, Open-Meteo, Bootstrap, Quantile):** [`experiments_mit_upgrade.ipynb`](experiments_mit_upgrade.ipynb) · [Open in Google Colab](https://colab.research.google.com/github/Amina-07-web/metro-traffic-ml/blob/main/experiments_mit_upgrade.ipynb)
* **Technical Report (RU):** [`REPORT.md`](REPORT.md)
* **Concise Presentation (15 slides, 10 min, RU):** [`presentation_15slides.pdf`](presentation_15slides.pdf) · [View in Canva](https://www.canva.com/d/7EGIxE4UZRPmLcZ)
* **Extended Deep-Dive Presentation (36 slides, RU):** [`presentation.pdf`](presentation.pdf) · [View in Canva](https://www.canva.com/d/do9SJ9I9WAFJJeL)
* **Compact Colab Presentation:** [`presentation_colab.ipynb`](presentation_colab.ipynb) · [Open in Google Colab](https://colab.research.google.com/github/Amina-07-web/metro-traffic-ml/blob/main/presentation_colab.ipynb)

---

## Repository Structure

```text
metro-traffic-ml/
├── README.md                      # project overview (English)
├── README.ru.md                   # project overview (Russian)
├── REPORT.md                      # detailed technical report
├── project.ipynb                  # core reproducible EDA, modeling & error analysis notebook
├── experiments_mit_upgrade.ipynb  # follow-up ablation study, Open-Meteo ERA5, bootstrap & quantile loss
├── presentation_15slides.pdf      # concise 15-slide presentation (10 min, Canva export)
├── presentation.pdf               # extended 36-slide deep-dive presentation (Canva export)
├── presentation_colab.ipynb       # lightweight presentation notebook for Google Colab
├── data/
│   ├── Metro_Interstate_Traffic_Volume.csv.gz   # UCI ID 492 (CC BY 4.0)
│   └── msp_weather_openmeteo.csv.gz             # Open-Meteo ERA5 MSP airport archive (CC BY 4.0)
├── figures/                       # generated publication-ready charts (17 PNGs)
├── results/
│   ├── metrics.json               # core notebook metrics
│   └── mit_experiments.json       # follow-up ablation & bootstrap results
├── requirements.txt               # Python dependencies
└── LICENSE                        # MIT license for code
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
