# AirSense MA — Air Quality Estimation in Moroccan Cities

**Centralized machine learning, federated learning with Flower, and an interactive Flask analytics application**

**Doha Belghadi** · Master BDSI — Big Data & Intelligent Systems

![Python](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-1.8-F7931E?logo=scikitlearn&logoColor=white)
![Flower](https://img.shields.io/badge/Flower-FedAvg-7B2CBF)
![Flask](https://img.shields.io/badge/Flask-3.1-164E63?logo=flask)
![SQLite](https://img.shields.io/badge/SQLite-local_storage-003B57?logo=sqlite)

AirSense MA is an end-to-end educational air-quality data science project that connects weather and pollutant data collection, feature engineering, supervised learning, city-partitioned federated learning, and a local interactive application. The original research dataset contains **6,020 observations across 10 Moroccan cities**. A new chronological evaluation and corrected Flower experiments provide a more realistic assessment of the approach.

> **Scope:** The models estimate same-time PM2.5 and grouped AQI from weather and pollutant measurements. This is **not a future pollution forecasting system**, an official air-quality monitoring service, or a health decision tool. The AQI task reconstructs a pollutant-derived index; high classification scores should be interpreted accordingly.

## Table of contents
- [1. Project overview](#1-project-overview)
- [2. System architecture](#2-system-architecture)
- [3. Dataset and collection](#3-dataset-and-collection)
- [4. Feature engineering](#4-feature-engineering)
- [5. Evaluation protocol](#5-evaluation-protocol)
- [6. Centralized results](#6-centralized-results)
- [7. Flower federated learning](#7-flower-federated-learning)
- [8. Historical experiments](#8-historical-experiments)
- [9. Web application](#9-web-application)
- [10. Repository structure](#10-repository-structure)
- [11. Installation and execution](#11-installation-and-execution)
- [12. Validation and reproducibility](#12-validation-and-reproducibility)
- [13. Limitations and future work](#13-limitations-and-future-work)
- [14. Author and attribution](#14-author-and-attribution)

## 1. Project overview

The project addresses two related supervised learning tasks:

| Task | Target | Baseline | Pollutant-assisted formulation |
|---|---|---|---|
| Regression | PM2.5 concentration (µg/m³) | Weather-only features | Weather + other pollutant concentrations and ratios; PM2.5 excluded |
| Classification | Grouped AQI (1, 2, 3–5) | Weather-only features | Weather + contemporaneous pollutants, including PM2.5 |

The original experiments evaluated multiple classical regressors, classifiers, and ensemble methods. The publication edition retains those aggregate results, adds a validation-selected chronological benchmark, and runs a real local Flower server/client simulation with ten city clients. It also separates the runnable synthetic UI demo from live provider ingestion.

## 2. System architecture

![AirSense MA system architecture](docs/architecture.png)

### Components

| Layer | Responsibility |
|---|---|
| Acquisition | OpenWeather current weather and air pollution; optional periodic collection; UTC slot and city deduplication |
| Preparation | Numerical conversion, target validity checks, feature contract, one global chronological split |
| Centralized ML | Validation-only model selection, then refit using train + validation; fixed chronological holdout |
| Federated ML | Ten process clients, local SGD, Flower FedAvg server, sample-weighted parameter aggregation and fixed global test set |
| Inference | Flask model hub computes the same ordered features and loads trusted locally trained model files in live mode |
| Reporting | SQLite per-account observations, dashboard, estimate history, statistical summaries, JSON and CSV |

Federated models are evaluated separately; the live web inference path uses the centralized pollutant-assisted artifacts. The default demo builds compact models using generated fictional data instead.

## 3. Dataset and collection

The supplied academic archive contains the following observed data inventory, verified from its raw CSV.

| Property | Value |
|---|---:|
| Raw records | 6,020 |
| Raw columns | 26 |
| Engineered dataset columns in original notebook | 45 |
| Cities | 10 |
| Distinct UTC collection slots | 606 |
| Start | 2026-05-24 12:00 UTC |
| End | 2026-06-21 01:00 UTC |
| Duplicate city/time pairs | 0 |
| Missing cells in source CSV | 0 |
| Negative recorded pollutant concentrations | 0 |

The approximate one-month collection window is not a complete continuous hourly series. The original data source is OpenWeather's [Current Weather API](https://openweathermap.org/current) and [Air Pollution API](https://openweathermap.org/api/air-pollution), as documented in the supplied project. Values are provider estimates/measurements, not independently verified station ground truth.

### Geographic distribution

| City | Records | City | Records |
|---|---:|---|---:|
| Agadir | 601 | Meknes | 601 |
| Casablanca | 602 | Oujda | 602 |
| Fes | 603 | Rabat | 603 |
| Kenitra | 602 | Tangier | 600 |
| Marrakech | 604 | Tetouan | 602 |

![Collected observations by city](reports/figures/01_observations_by_city.png)

### Class distribution and target grouping

| Original provider AQI | Observations | Share |
|---|---:|---:|
| 1 | 239 | 3.97% |
| 2 | 4,198 | 69.73% |
| 3 | 1,579 | 26.23% |
| 4 | 4 | 0.07% |
| 5 | 0 | 0.00% |

![Original class distribution](reports/figures/01_aqi_distribution.png)

The new benchmark uses three groups: **1 = Good**, **2 = Fair**, **3 = classes 3–5 combined**. This avoids attempting to estimate a separate class with only four samples or a class absent from the data. The historical four-class results are preserved separately and cannot be compared directly to the grouped task.

### Data access

Raw provider CSVs, duplicate files, API response logs, and SQLite databases are excluded from the publication package. The included [daily-city historical summary](data/historical/daily_city_summary.csv) contains only derived counts, sums and valid-value counts from the original real collection. The Historical Data page therefore works immediately using real aggregate statistics, without requiring the source CSV. Redistribution permission for provider records was not established. The original archive is needed to replicate the collected-data results, or an authorized replacement dataset can be collected locally. No credentials are needed for the fictional demo or the synthetic benchmark. See [data schema](data/raw/README.md).

## 4. Feature engineering

The model feature contract is versioned in [feature_metadata.json](data/processed/feature_metadata.json). Current training, serving and Flower code import the same [feature transformations](src/airsense/features.py).

| Feature family | Construction |
|---|---|
| Thermal | Temperature, apparent temperature, min/max, temperature range |
| Atmospheric | Pressure, humidity, cloudiness, visibility |
| Wind | Speed and cyclic sine/cosine of direction |
| Time | UTC hour and weekday sine/cosine |
| Pollutants | CO, NO, NO₂, O₃, SO₂, PM10, NH₃; PM2.5 only for the AQI task |
| Derived | Gas sum, log1p gas sum and PM10, NO₂/SO₂, O₃/PM10, pressure/humidity; PM total, PM2.5/PM10 and pollution sum only for AQI |

For a periodic variable x with period T:

```text
sin_feature = sin(2π × x / T)
cos_feature = cos(2π × x / T)
```

- **Weather-only:** 16 predictors.
- **PM2.5 pollutant-assisted:** 29 predictors. Direct PM2.5, AQI, total particulate matter and other PM2.5-derived inputs are explicitly excluded.
- **AQI pollutant-assisted:** 33 predictors. AQI itself is excluded; pollutant concentrations are allowed by design because this is same-time index estimation.

City, latitude, longitude and raw timestamps are retained as identifiers, not model predictors. Time-of-day and weekday cyclic features remain. Geographic exclusion does not establish unseen-city generalization. Median imputation and scaling are fitted only on the respective training partition.

## 5. Evaluation protocol

The historical notebooks used randomized 80/20 splits and compared models on test metrics before choosing a winner. That is useful exploratory evidence but optimistically biased as a final evaluation. The new experiment uses common **chronological UTC boundaries**, then chooses model families on validation only.

| Split | Rows | UTC interval |
|---|---:|---|
| Train | 3,590 | May 24 12:00 – June 8 17:00 |
| Validation | 1,210 | June 8 18:00 – June 14 07:00 |
| Test | 1,220 | June 14 08:00 – June 21 01:00 |

1. Engineer features before splitting using deterministic row-local transformations (no statistics fitted on the full dataset).
2. Fit candidate pipelines on train only.
3. Select separately for each task and each feature set using minimum validation RMSE for regression or maximum validation macro F1 for grouped classification.
4. Refit the selected candidate using train + validation.
5. Evaluate the fixed test block; no selection on test scores.
6. For Flower, use the same final train + validation rows, same feature contract and test period, with 30 rounds fixed in advance. Record holdout curves as descriptive monitoring, not a round selection rule.

Candidate models: median/majority dummy baseline; Ridge/logistic regression; histogram gradient boosting. This is a compact audit benchmark, not the original larger model search.

[Split inventory](reports/chronological/split.csv) · [Validation scores](reports/chronological/validation.csv) · [Test scores](reports/chronological/test.csv)

### Metrics

- **MAE**: mean absolute error, in µg/m³.
- **RMSE**: root mean squared error, emphasizing larger errors.
- **R²**: explanatory performance relative to a mean baseline; negative values are possible.
- **Accuracy**: correctly classified fraction.
- **Balanced accuracy**: mean per-class recall.
- **Macro F1**: arithmetic mean of per-class F1, treating each group equally.

## 6. Centralized results

### 6.1 PM2.5 regression — chronological holdout

| Feature set | Validation-selected model | MAE ↓ | RMSE ↓ | R² ↑ |
|---|---|---:|---:|---:|
| Weather-only | Ridge | 3.558 | 4.351 | −0.057 |
| Pollutant-assisted | HistGradientBoosting | **1.346** | **1.829** | **0.813** |

Pollutant-assisted inputs reduce RMSE by about 58% compared with the weather-only candidate on this held-out period. The negative weather-only R² is important: this short dataset does not support a strong weather-only estimator on the later period. The assisted result is a contemporaneous estimation result, not a next-hour forecast.

### 6.2 Grouped AQI classification — chronological holdout

| Feature set | Validation-selected model | Accuracy ↑ | Balanced accuracy ↑ | Macro F1 ↑ |
|---|---|---:|---:|---:|
| Weather-only | HistGradientBoosting | 74.43% | 45.35% | 0.422 |
| Pollutant-assisted | HistGradientBoosting | **99.75%** | **98.48%** | **0.992** |

Pollutant-assisted errors: 3 of 1,220 records, all actual group 1 estimated as group 2. Group 2 dominates the test set (986 of 1,220), so balanced accuracy and macro F1 are needed in addition to overall accuracy. The high assisted performance is expected given that AQI is derived from pollutant concentrations.

![Current chronological model comparison](docs/chronological_results.png)

Exact confusion matrices: [weather-only](reports/chronological/confusion_weather_only.csv) · [pollutant-assisted](reports/chronological/confusion_pollutant_assisted.csv).

## 7. Flower federated learning

### 7.1 Implementation

The revised experiment uses the Flower NumPyClient API and real server/client processes over loopback:

- One client per city; ten city partitions.
- Global feature imputer, scaler and (for PM2.5) target scaling fitted on pooled train + validation; shared class weights for AQI.
- Linear regression for PM2.5 and weighted three-class softmax regression for AQI. Both are deliberately lightweight.
- 2 local epochs, batch size 64, learning rate 0.02, deterministic seeds.
- All ten clients participate in each of 30 communication rounds.
- Server aggregates client parameters weighted by the number of local training examples.

At round t, the server broadcasts global parameters, clients perform local SGD, and the next global parameters are computed by sample-weighted averaging:

```text
w(t+1) = Σ_k [n_k / Σ_j n_j] × w_k(t+1)
```

The local runner uses one shared dataset to create partitions and common preprocessing. This is an actual **multi-process Flower simulation**, not a cross-organization privacy-preserving deployment: each process can read the local source file, and the centralized preprocessing is explicitly shared. No differential privacy or secure aggregation is implemented.

### 7.2 Results (fixed round 30, chronological test)

| Task | Model | MAE | RMSE | R² |
|---|---|---:|---:|---:|
| PM2.5 | Flower linear regression | 1.894 | 2.380 | 0.684 |

| Task | Model | Accuracy | Balanced accuracy | Macro F1 |
|---|---|---:|---:|---:|
| Grouped AQI | Flower weighted softmax | 77.05% | 82.62% | 0.658 |

Compared with centralized histogram boosting, Flower's linear models underperform on these tasks. This is not a controlled estimate of the cost of federation because model families differ. For grouped AQI the weighting improves the attention to minority classes; the lower accuracy relative to the centralized assisted model reflects actual limitations. The final AQI macro precision is 0.606, macro recall 0.826 and log loss 0.585. No placeholder metric values are used.

![Actual Flower convergence on the chronological holdout](docs/flower_convergence.png)

Both reruns completed 30 rounds, with 10 client results and no reported aggregation failures in every round. See [PM2.5 curve](reports/federated_chronological/pm25_history.csv), [AQI curve](reports/federated_chronological/aqi_group_history.csv), and [run metadata](reports/federated_chronological/).

## 8. Historical experiments

The original project compared random-split linear models, SVMs, neighbours, tree-based methods, voting and stacking. Original aggregate figures, model comparison tables and notebooks are retained for traceability. Notebook outputs have been removed to avoid exposing raw provider records; rerunning them requires data and can be expensive.

| Historical task / split | Selected model | Reported result |
|---|---|---|
| PM2.5, random 80/20 | Stacking, pollutant-assisted | R² 0.9721; RMSE 0.7589; MAE 0.5208 |
| PM2.5, random 80/20 | Stacking, weather-only | R² 0.7164; RMSE 2.4192 |
| Original four-class AQI, random 80/20 | GradientBoosting, pollutant-assisted | Accuracy 99.92%; macro F1 0.9972 |
| Original four-class AQI, random 80/20 | VotingSoft, weather-only | Accuracy 87.29%; macro F1 0.8053 |
| Historical Flower PM2.5, 30 rounds | Linear FedAvg | R² 0.7589; RMSE 2.1835 |
| Historical Flower AQI, 30 rounds | Softmax FedAvg | Accuracy 86.02%; macro F1 0.4881 |

**Do not present these as independent-validation or forecasting results.** Original model selection used test scores. The historical AQI Flower implementation also failed to pass the intended class-weight vector and included incorrect zero-valued precision/recall placeholders; the current implementation corrects both. The revised grouped task/split is different, so the numerical change cannot be attributed solely to the correction.

Historical details: [Regression model comparison](reports/tables/02_pm25_model_comparison.csv), [AQI comparison](reports/tables/03_aqi_model_comparison.csv), [historical Flower source](experiments/historical_flower/README.md).

## 9. Web application

The Flask application retains the original AirSense MA visual interface and adds a fully offline demo and a read-only historical data explorer.

| Page | Functionality |
|---|---|
| Dashboard | Observation totals, city summaries, model availability |
| Historical Data | Real original-study aggregate statistics, date/city filters, daily PM2.5/PM10 trends, AQI distribution, optional detailed local CSV records and saved experiment scores |
| Observation data | Collect fictional samples or live OpenWeather observations, inspect pollutant fields |
| Predictions | Select a city and compare PM2.5 and AQI group estimates against same-time references |
| Statistics | Per-city averages, PM2.5 MAE/RMSE and grouped AQI accuracy on saved observations |
| Settings | Runtime mode, credential availability and model status |
| JSON / CSV | Per-account history from `/api/latest` and `/export/history.csv` |

**Demo (default):** the app deterministically generates a fictional dataset, fits two small models at startup and uses independent-seed fictional observations. No external API calls or internet charts. The dashboard metrics refer to saved demonstration observations, not the research dataset or test benchmark.

**Historical Data (no credentials):** select the Historical Data tab. It loads the bundled daily-city aggregates of the 6,020 collected observations (24 May–21 June 2026 UTC) by default. If you place an authorized CSV at `data/raw/openweather_air_quality.csv`, it automatically recomputes the view from the local CSV and displays up to 100 latest filtered individual rows. The read-only explorer never mixes historical values with demo/live SQLite data. The study scores refer to the fixed original chronological holdout; they do not change with the dashboard filters. See [historical aggregate provenance](data/historical/README.md).

**Live (opt-in):** configure a valid OpenWeather key and use trusted locally trained model artifacts. API failures do not leak credentials in user-facing errors. Missing/incompatible models return an explicit unavailable result rather than fake predictions. Demo and live use separate default SQLite files.

Local account passwords are hashed; POST routes use CSRF tokens and data queries are scoped to the signed-in account. These controls are intended for a local prototype, not a public production security certification.

## 10. Repository structure

```text
air-quality-prediction-morocco/
├── README.md
├── .env.example
├── .gitignore
├── requirements.txt
├── requirements-federated.txt
├── requirements-notebooks.txt
├── run_windows.bat / run_linux_mac.sh
├── data/
│   ├── raw/README.md
│   ├── processed/feature_metadata.json
│   ├── historical/daily_city_summary.csv
│   └── demo/README.md
├── src/airsense/
│   ├── config.py
│   ├── features.py
│   ├── demo.py
│   └── history.py
├── scripts/
│   ├── collect_data.py
│   ├── benchmark.py
│   ├── run_flower.py
│   ├── make_historical_aggregate.py
│   └── make_figures.py
├── federated/
│   ├── task.py
│   └── experiment.py
├── air_quality_web_app/
│   ├── app.py
│   ├── templates/
│   └── static/
├── notebooks/                 # original academic workflow, historical
├── experiments/historical_flower/
├── models/README.md           # local trusted model placement
├── reports/
│   ├── chronological/
│   ├── federated_chronological/
│   ├── tables/                # historical aggregate tables
│   └── figures/               # historical plots
├── docs/
│   ├── architecture.png
│   ├── chronological_results.png
│   ├── flower_convergence.png
│   └── TECHNICAL_REPORT.md
├── tests/test_project.py
└── .github/workflows/ci.yml
```

## 11. Installation and execution

### Option A — Windows quick start

Extract this project into its own directory. Install Python 3.11 or 3.12, then double-click `run_windows.bat`. It prefers Python 3.12 and falls back to Python 3.11, creates a virtual environment, installs requirements and starts the Flask server. Open **http://127.0.0.1:5000**, create a local account, log in and click **Collect fictional sample**. Open Predictions and choose any city. To inspect the original collected-data study, click **Historical Data**; the bundled aggregate works without a key.

### Option B — Manual setup

Windows PowerShell:

```powershell
py -3.12 -m venv .venv  # use py -3.11 if 3.12 is unavailable
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe air_quality_web_app\app.py
```

Linux/macOS:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python air_quality_web_app/app.py
```

### Run the reproducible synthetic benchmark

Using the activated environment:

```bash
python scripts/benchmark.py
```

Results go to ignored `reports/rerun/`. This uses generated fictional data, not the original research records.

### Reproduce the collected-data study locally

Copy the authorized CSV from your original archive to `data/raw/openweather_air_quality.csv`, then:

```bash
python scripts/benchmark.py --input data/raw/openweather_air_quality.csv --models models
```

This creates model artifacts and new aggregate results in ignored directories, without overwriting the evidence included in the repository.

### Run Flower

```bash
python -m pip install -r requirements-federated.txt
python scripts/run_flower.py --task pm25 --rounds 30
python scripts/run_flower.py --task aqi_group --rounds 30 --port 8092
```

These commands launch ten independent city clients and an actual loopback Flower server, using fictional input by default. To reproduce the actual-data run, add `--input data/raw/openweather_air_quality.csv` to each command. To change the destination use `--output reports/federated_rerun`. Each run writes a CSV history and run metadata; logs are ignored.

### Live OpenWeather integration (optional)

Copy `.env.example` to `.env` and set:

```dotenv
AIRSENSE_MODE=live
OPENWEATHER_API_KEY=your_own_key
FLASK_SECRET_KEY=your_own_random_secret
```

Use the collected-data benchmark command above to train the two live inference artifacts into `models/`. Start the Flask app again.

To collect an authorized local sample with the API rather than use the demo:

```bash
python scripts/collect_data.py
# optional continuous polling (stop with Ctrl+C)
python scripts/collect_data.py --continuous
```

Collection writes private files under `data/raw/`. Check your API account quotas and terms before continuous collection or sharing the data. Never put an actual key or local session secret in the repository.

### Historical notebooks

Install notebook extras with `python -m pip install -r requirements-notebooks.txt`. Notebook 01 prepares a local processed CSV; notebooks 02 and 03 reproduce the exploratory randomized centralized experiments. Notebooks 04 and 05 explain the legacy Flower outputs. Their reruns can overwrite historical artifact names in a local copy; prefer the current scripts for new experiments. The archived Flower scripts are reference only.

## 12. Validation and reproducibility

Publication checks performed:
- Source inventory and data audit: 6,020 raw records and 6,020 engineered rows, numerical feature parity checked across all 6,020 joined rows against original processed data.
- New chronological centralized benchmark executed on the supplied source records.
- Two actual 30-round Flower runs completed with 10 independent clients each and all 10 results accepted in each round.
- 10 automated test methods passed: feature counts, exclusion rules, deterministic engineering, chronological split, weighted client training, mocked live payload conversion, demo inference, authenticated routes, CSRF and account isolation, CSV export, historical aggregate consistency, detailed CSV and date/city filtering, source fallback and separation from demo data.
- All 280 bundled daily-city aggregate groups match the original CSV; the authenticated historical page was also tested with the actual CSV. JavaScript syntax was checked. Browser visual verification of the new page was not possible in the build environment.
- No live provider calls were made during publication validation; no external API credentials were used.

Run the tests:
```bash
python -m unittest discover -s tests -v
```

GitHub Actions is configured to run tests, the synthetic benchmark, and one-round Flower smoke experiments. The workflow itself has not run on GitHub yet.

## 13. Limitations and future work

- Same-time task; construct forecasting targets (e.g. t+1h and t+24h) and strictly lagged features if forecasting is required.
- The observed period is short and contains only ten cities. A temporal holdout is stronger than a shuffled split, but not a demonstration of seasonal or geographic generalization. Evaluate longer windows and leave-one-city-out experiments.
- AQI is derived from pollutant measurements; reconstruction accuracy is not independent evidence of future AQI forecasting ability.
- Rare AQI classes are grouped; this model does not predict separate severe classes.
- Federated preprocessing is pooled; actual cross-silo deployments would require privacy-respecting feature statistics and appropriate secure transport/aggregation.
- Centralized and federated models differ in complexity; compare matched linear and nonlinear models and aggregate multi-seed results before drawing causal conclusions.
- Local web prototype: no production rate limiting, HTTPS deployment or external auth provider; do not expose it publicly without a deployment security review.
- The original dataset and trained pickle artifacts are intentionally not distributed. Use authorized local data or the labeled synthetic demo.

## 14. Author and attribution

**Doha Belghadi**  
Master BDSI — Big Data & Intelligent Systems  
GitHub: [dohabelghadi](https://github.com/dohabelghadi)

Original academic work and publication revision are documented in this repository; the data source is credited to OpenWeather, and Flower/scikit-learn/Flask are third-party libraries. This package does not grant rights to redistribute provider data. No code license has been selected; choose one only if you have rights to license the project.

For the detailed review and revised methodology, see the [technical report](docs/TECHNICAL_REPORT.md).
