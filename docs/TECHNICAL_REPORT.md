# AirSense MA — Technical Review and Publication Report

**Doha Belghadi** · Master BDSI

## Executive assessment

AirSense MA is suitable for a data science / machine learning / data engineering portfolio when described as a same-time estimation and local federated-learning prototype. It combines real-source acquisition, tabular modeling, geographically partitioned clients, a dashboard and reproducible experiment artifacts. The strongest value is evidence of the full project lifecycle, not the large historical random-split performance numbers.

## Original archive review

- Original raw CSV: 6,020 × 26; processed CSV: 6,020 × 45. No missing cells, duplicate city/time keys or negative pollutant concentrations in the source CSV. Two raw CSV copies have identical content. There are 606 UTC collection slots, 10 cities and 4 distinct observed AQI classes. Only 4 records belong to class 4, none to class 5.
- The original feature metadata excluded target derivatives for PM2.5 and identifiers for both tasks. However, the smaller legacy utility and web feature schema diverged from notebook-selected columns; the web app accepted different model formats without verifying feature compatibility.
- Random test sets were used to choose the best model in notebooks 02/03. Such scores are exploratory and should not be used as final unbiased metrics. Random splits also mix nearby observations in time.
- Original AQI Flower client passed `weighted_loss` to a task expecting `class_weight_vector` and then silently caught TypeError, causing unweighted training. The original server emitted default 0 for missing precision/recall. Local class-count initialization could differ by city. Legacy server/client launch scripts used inconsistent ports and arguments.
- The original report already credited Doha Belghadi; the publication report retains that attribution. This revised text replaces the original academic DOCX in the public package because the latter calls the feature setup leakage-free and does not reflect the corrected evaluation.
- Existing secret configurations, private SQLite records, raw API responses, duplicate app, and large joblib binaries are not copied. Raw provider values are retained privately in the source archive rather than redistributed without confirmed permission.

## Methodological changes

Current shared feature code reproduces all 29/33 ordered features against the original engineered file (6,020 matching city/time records within numerical tolerance). UTC timestamps determine train/validation/test cutoffs (60/20/20 by distinct slots); median imputation and scaling fit on training only. The central grid selects between the dummy, regularized linear and histogram-boosted candidates on validation, then refits with train + validation. AQI maps 1 to 1, 2 to 2, and original classes 3–5 to group 3. This avoids treating severely underrepresented classes as validated independent targets. In particular, the AQI test is a reconstruction task using contemporaneous pollutants, not independent forecasting.

The PM2.5 chronological R² is 0.813 with pollutant-assisted boosting and −0.057 for weather-only Ridge. Macro F1 for grouped AQI is 0.992 assisted and 0.422 weather-only. See exact CSV files in `reports/chronological/`.

Ten actual Flower client processes participate in 30 fixed rounds for each task. Each trains on its partition of train + validation using shared global preprocessing fitted only on those rows. The new grouped classification uses stable 3-class output dimensions and weights every local cross-entropy gradient by shared training class weights. Server evaluation computes genuine precision, recall, log loss, F1 and balanced accuracy. PM2.5 uses linear least-squares updates on a standardized target. FedAvg aggregates by example count. At round 30, PM2.5 R² = 0.684, RMSE = 2.380; grouped AQI macro F1 = 0.658, balanced accuracy = 0.826, accuracy = 0.770. Two runs accepted ten client results without aggregation failures in every round. The test curves are descriptive, not used for selecting a round. These are shared-data local simulations, not privacy guarantees.

## Software changes

The Flask application now uses the exact feature contract, validates model artifacts, uses a fictional-data model pair for default demo mode, and requires explicitly chosen live mode plus authorized data and local artifacts for live inference. A session CSRF token protects POST routes. Observations, statistics and export are scoped to the signed-in account; login credentials are hashed. API error messages do not include request URLs/keys. CSV output is generated in memory and potentially formula-like strings are escaped. Charts no longer depend on a CDN. New default databases are mode-specific and ignored by Git. The Historical Data explorer reads the derived daily-city count and measurement-sum rollup from the original 6,020 records. It computes weighted means, daily trends, city comparisons and class distributions under date/city filters. It can optionally read the authorized source CSV without copying records into the SQLite store. Individual rows stay local; the supplied aggregate allows public readers to explore the real collection without an API key.

## Verification

All ten unit/integration test methods passed locally under Python 3.12 with Flask 3.1.2, scikit-learn 1.8.0, NumPy 2.3.5, pandas 2.2.3 and Flower 1.13.1. The historical tests check the bundled counts, filters, read-only loading and fallback using a temporary CSV. A separate check confirmed all 280 daily-city aggregate groups against the actual original CSV and rendered the authenticated original-data route with a date/city filter. Browser visual testing could not run because the local Chromium executable was unavailable; JavaScript passed syntax checks. The route test creates two temporary accounts and confirms data isolation across API and CSV; the tests also cover invalid live payloads using a mock object and successful demo inference. Real API credentials, live network collection and externally hosted security were not tested; neither was the GitHub-hosted workflow. Training code and aggregate evidence are reproducible with the original source CSV or generated samples. Historical outputs are kept separate and original notebook cells have no outputs.

## Publication notes

The main README explains the historical vs chronological protocols, data provenance, limitations, application setup and repository layout. The architecture diagram separates ingestion, modeling and serving. The new quantitative charts report the held-out period and actual Flower round histories. Do not claim this model forecasts air quality, that the 99.75% grouped AQI accuracy generalizes broadly, that Flower provides privacy guarantees, or that the historical results are an unbiased comparison. No license was added; select one only after confirming ownership and rights to publish the code. If the original API credential was real, rotate it before continuing.
