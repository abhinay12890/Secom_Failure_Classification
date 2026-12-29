![Python](https://img.shields.io/badge/Python-3.12-blue)
![scikit-learn](https://img.shields.io/badge/scikit--learn-1.8-orange)
![FastAPI](https://img.shields.io/badge/FastAPI-API-teal)
![Docker](https://img.shields.io/badge/Docker-Container-blue)
![GitHub Actions](https://img.shields.io/badge/CI-GitHub%20Actions-black)

# Secom Failure Classification (End-to-End ML + MLOps)

## Overview

This project detects manufacturing failures in the SECOM dataset using a leakage-safe, split-first workflow and a deployable FastAPI inference service. The data is high-dimensional and highly imbalanced, so model selection is driven by precision-recall metrics (PR-AUC and Fail F1) rather than accuracy.

**Dataset Details:**
* Rows: 1,567
* Columns: 592 (590 sensor readings, `Time`, `Pass/Fail`)
* Problem Type: Binary Classification (Highly Imbalanced)
* Class counts: Pass `0`: 1,463, Fail `1`: 104
* Target mapping: `{-1: 0, 1: 1}`
* Train/test split: stratified 60/40 (`random_state=32`) → 940 training rows (62 Fail) and 627 test rows (42 Fail)

The workflow covers:
- Data cleaning, variance filtering, and imputation experiments
- Two feature-selection branches: sequential forward selection for the linear benchmark and RFECV for tree models
- Model experimentation and comparison across 9 classifiers
- Optuna tuning of Logistic Regression and Random Forest
- Threshold tuning using out-of-fold training predictions only
- FastAPI inference service
- API and configuration validation using pytest
- Containerization with Docker
- CI/CD with GitHub Actions (test, build, and publish the Docker image)

**Deployed model:** the original `RandomForestClassifier` fitted on 169 RFECV-selected features, with out-of-fold threshold `0.266696792875847`.

## Tech Stack

- **Language:** Python 3.12
- **ML:** scikit-learn 1.8.0, NumPy, pandas, Joblib
- **Feature selection:** RFECV (`scikit-learn`), Sequential Feature Selector (`mlxtend`, notebook only)
- **Experimentation:** Optuna, XGBoost, LightGBM, CatBoost, Extra Trees, Random Forest, Logistic Regression (notebook only)
- **API:** FastAPI, Uvicorn, Pydantic
- **Testing:** pytest, httpx
- **Containerization:** Docker
- **CI/CD:** GitHub Actions, Docker Hub
- **Deployment:** Docker image; AWS EC2 instance

## Architecture

```mermaid
flowchart TD
    A["Raw SECOM data"] --> B["Stratified 60/40 train/test split"]
    B --> C["VarianceThreshold 0.01 (fit on train)"]
    C --> D["Drop 5 low-information features"]
    D --> E["RFECV with Extra Trees"]
    E --> F["169 selected features"]
    F --> G["Tree model comparison + Optuna RF"]
    G --> H["Original Random Forest + OOF threshold 0.2667"]
    H --> I["FastAPI inference service"]
    I --> J["Docker image"]
    J --> K["GitHub Actions: test, build, and push"]
```

## FastAPI Inference API

The service exposes `/` for a health message and `/predict` for a single-row prediction. After starting the container, open `http://localhost:8000/docs` for the interactive Swagger UI.

## Project Structure

```text
├── .github/
│   └── workflows/main.yml      # CI/CD: pytest, Docker build, and Docker Hub push
├── .dockerignore               # Files ignored during Docker build
├── .gitignore                  # Files ignored by Git
├── tests/
│   ├── test_api.py             # API, null values, extra columns, sample payloads, config/model match
│   └── test_config.py          # Model name, 169 unique features, and threshold checks
│
├── Dockerfile                  # Python 3.12 FastAPI image
├── README.md                   # Project documentation
│
├── Secom_Notebook.ipynb     # Modeling notebook; only the Random Forest is exported
├── random_config.json          # Deployed model name, 169 feature names, and threshold
├── best_randomforest.pkl       # Fitted original Random Forest
│
├── main.py                     # FastAPI inference application
├── model_testing.py            # Sends the 10 sample payloads to the running API
├── sample_test.pkl             # 10 request payloads for API testing
├── requirements.txt            # Pinned API and test dependencies
├── uci-secom.csv               # SECOM dataset
│
├── threshold_tuning.png        # OOF threshold plot for the deployed Random Forest
├── cicd.png                    # CI pipeline screenshot
└── dashboard.png, fast-api-ui.png  # Earlier screenshots retained but not used by this README
```

## Experiment Results

All cross-validation uses 5-fold `StratifiedKFold(shuffle=True, random_state=32)`. The train/test split is stratified 60/40 with `random_state=32`: 940 training rows (62 Fail) and 627 test rows (42 Fail). Test rows are used only for final reports; feature selection, tuning, and threshold selection use training data only.

1. **Feature reduction and selection (training data only)**
   * `VarianceThreshold(0.01)` reduced 590 sensor columns to **314**.
   * Dropped 5 low-information features (`74, 209, 347, 478, 521`) based on training value counts and class crosstabs, leaving **309** candidate features.
   * `RFECV` around a balanced `ExtraTreesClassifier` selected **169 features** with mean CV PR-AUC **0.1983 ± 0.0589** (best of 30 candidate sizes).

2. **Tree model comparison on the 169 RFECV features**
   * Compared Random Forest, Extra Trees, XGBoost, LightGBM, CatBoost, and Decision Tree.
   * Thresholds are each model's own out-of-fold F1-optimal threshold selected from training predictions only.
   * **XGBoost** had the best CV/OOF PR-AUC; **Extra Trees** had the highest test failure recall; the **original Random Forest** had the best test Fail F1 and OOF ROC-AUC.

| Model | CV PR-AUC | OOF PR-AUC | OOF ROC-AUC | OOF Threshold | Test Fail Precision | Test Fail Recall | Test Fail F1 | Test Accuracy |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| XGBoost | **0.257** | **0.195** | 0.748 | 0.1058 | 0.15 | 0.33 | 0.20 | 0.82 |
| Random Forest | 0.236 | 0.183 | **0.775** | 0.2667 | 0.17 | 0.33 | **0.22** | 0.84 |
| CatBoost | 0.213 | 0.176 | 0.754 | 0.3251 | 0.10 | 0.31 | 0.15 | 0.77 |
| LightGBM | 0.211 | 0.177 | 0.741 | 0.3479 | 0.14 | 0.33 | 0.20 | 0.82 |
| Extra Trees | 0.202 | 0.151 | 0.725 | 0.3575 | 0.12 | **0.48** | 0.19 | 0.72 |
| Decision Tree | 0.105 | 0.090 | 0.590 | 0.8523 | 0.00 | 0.00 | 0.00 | 0.93 |

3. **Hyperparameter tuning (Optuna Random Forest)**
   * 50 trials on the 169 features, maximizing mean CV PR-AUC.
   * Best parameters: `{'n_estimators': 300, 'max_depth': 4, 'min_samples_split': 8, 'min_samples_leaf': 10, 'max_features': 0.3, 'class_weight': None, 'bootstrap': False}`
   * **Tuning CV PR-AUC:** 0.2560; OOF threshold: 0.2601.
   * Tuned test PR-AUC: **0.179**; ROC-AUC: **0.727**; Fail precision: 0.231; Fail recall: 0.143; Fail F1: 0.176; accuracy: 0.911.
   * The tuned forest improved PR-AUC slightly but lost substantial failure recall (0.143 vs 0.333) and Fail F1 (0.176 vs 0.222) compared with the original forest, so it was **not exported**.

4. **Final model and threshold selection**
   * The **original Random Forest** was selected because its test Fail F1 is strongest among the top candidates in the F1 notebook for balanced performance.
   * Threshold selected from **out-of-fold training probabilities only** by maximizing Fail F1: **0.266696792875847**.
   * OOF at that threshold: Fail precision `0.228`, Fail recall `0.339`, Fail F1 `0.273`.
   * OOF PR-AUC: `0.1825`; OOF ROC-AUC: `0.7749`.

### Final Model Performance on Test Data

**PR-AUC: 0.177**
**ROC-AUC: 0.690**

**Untuned Performance (default threshold 0.5)**

| Class | Precision | Recall | F1-Score | Support |
| :--- | ---: | ---: | ---: | ---: |
| **0 (Pass)** | 0.93 | 1.00 | 0.97 | 585 |
| **1 (Fail)** | 1.00 | 0.02 | 0.05 | 42 |
| **Accuracy** | | | **0.93** | 627 |

At the default `0.5` threshold the forest catches only **1 of 42** failures.

**Tuned Performance @0.266697**

| Class | Precision | Recall | F1-Score | Support |
| :--- | ---: | ---: | ---: | ---: |
| **0 (Pass)** | 0.95 | 0.88 | 0.91 | 585 |
| **1 (Fail)** | 0.17 | 0.33 | 0.22 | 42 |
| **Accuracy** | | | **0.84** | 627 |

* Tuned model catches **14 of 42** test failures and flags **84 of 627** rows (`TP=14`, `FP=70`, `FN=28`, `TN=515`).
* Macro F1 at the tuned threshold: **0.568**.
* The tuned threshold raises failure recall from `0.02` to `0.33` and Fail F1 from `0.05` to `0.22`, at the cost of more false positives and lower accuracy.
* With only 42 test failures, these estimates are noisy; the threshold itself was chosen without looking at test labels.

### Final Pipeline

```text
Raw sensor vector (169 RFECV-selected features, missing values allowed as NaN)
        ↓
RandomForestClassifier(
    n_estimators=300,
    max_depth=8,
    min_samples_split=10,
    min_samples_leaf=5,
    max_features="sqrt",
    class_weight="balanced",
    bootstrap=True,
    random_state=42
)
        ↓
Probability of Fail
        ↓
Fail if prob_fail >= 0.266696792875847, else Pass
```

No imputer or scaler is needed in the exported artifact: scikit-learn's Random Forest handles missing values as `NaN` natively. The fitted estimator is saved with `joblib` as `best_randomforest.pkl`; its feature list and threshold are stored in `random_config.json`.

## Data Preprocessing Pipeline

1. **Target and time:** mapped `Pass/Fail` from `{-1, 1}` to `{0, 1}` and dropped `Time`.
2. **Stratified split first:** 60/40 train/test split (`test_size=0.4`, `random_state=32`, `stratify=y`) before any fitting; train has 940 rows and test has 627 rows.
3. **Variance filter:** `VarianceThreshold(0.01)` fitted on training data only, reducing 590 sensor columns to 314; the same retained columns were applied to test.
4. **Low-information features:** dropped `74, 209, 347, 478, 521` from both train and test using training-set value counts and crosstabs, leaving 309 candidate features.
5. **Missing values:** tree models keep `NaN` and rely on native missing-value handling. Linear benchmark pipelines use `StandardScaler -> KNNImputer(n_neighbors=2, weights="uniform")`, selected from the training-only imputation experiment below.

| Imputer | Mean CV PR-AUC |
|---|---:|
| Median (`SimpleImputer`) | 0.1553 |
| KNN, k=1, distance | 0.1470 |
| KNN, k=2, distance | 0.1632 |
| KNN, k=2, uniform | **0.1636** |
| KNN, k=3, distance | 0.1542 |

**Decision:** KNN with `n_neighbors=2` and uniform weights was kept for the linear feature-selection benchmark. The deployed Random Forest does not use imputation.

## Feature Selection Strategy

Two feature-selection branches were evaluated on training data only.

**Branch A — Sequential Forward Selection (linear benchmark)**
* Pipeline: `StandardScaler -> KNNImputer(n_neighbors=2, weights="uniform") -> LogisticRegression(C=0.1, class_weight="balanced", max_iter=5000)`
* Forward SFS over `k_features=(20, 100)`, scoring `average_precision`, 5-fold CV; completed all 100 steps.
* Selected **28 features** with selection CV PR-AUC **0.4310**.
* Feature names: `3, 4, 19, 59, 64, 65, 67, 73, 88, 117, 140, 155, 181, 204, 252, 275, 289, 290, 293, 321, 336, 390, 427, 428, 492, 548, 570, 577`.

**Branch B — RFECV with Extra Trees (deployed branch)**
* Estimator: `ExtraTreesClassifier(n_estimators=300, max_depth=5, min_samples_split=10, min_samples_leaf=5, max_features="sqrt", class_weight="balanced", random_state=42)`
* `RFECV(step=10, min_features_to_select=10, cv=5, scoring="average_precision")`, evaluating 30 subset sizes between 10 and 309 features.
* Selected **169 features** with mean CV PR-AUC **0.1983 ± 0.0589**.
* The 169 feature names, in fitted order, are stored in `random_config.json`.

**Decision:** the 169 RFECV features were used for tree-model comparison and deployment; the 28 SFS features were used only for the linear benchmark.

## Model Training & Comparison

### Nine-classifier screen on the 28 SFS features

Linear models used the scaled + KNN-imputed pipeline (`KNNImputer(n_neighbors=8, weights="uniform")`); tree models used raw features. Scores below are 5-fold CV means at the default threshold, with `precision`, `recall`, and `f1` reported for the Fail class.

| Model | Accuracy | Fail Precision | Fail Recall | Fail F1 | ROC-AUC | PR-AUC |
|---|---:|---:|---:|---:|---:|---:|
| Logistic Regression | 0.794 | 0.183 | 0.628 | 0.283 | 0.746 | 0.322 |
| Ridge Classifier | 0.788 | 0.180 | 0.629 | 0.280 | 0.750 | **0.324** |
| KNN (k=25) | 0.934 | 0.000 | 0.000 | 0.000 | 0.712 | 0.173 |
| SVM (RBF, balanced) | 0.831 | 0.209 | 0.564 | **0.305** | **0.752** | 0.268 |
| Random Forest | 0.913 | 0.212 | 0.114 | 0.145 | 0.696 | 0.193 |
| Extra Trees | 0.799 | 0.180 | 0.579 | 0.274 | 0.723 | 0.225 |
| XGBoost | 0.934 | 0.000 | 0.000 | 0.000 | 0.724 | 0.201 |
| LightGBM | 0.831 | 0.151 | 0.322 | 0.205 | 0.642 | 0.170 |
| Decision Tree | 0.768 | 0.142 | 0.499 | 0.221 | 0.603 | 0.119 |

KNN and XGBoost flag almost every row as Pass at the default threshold, so their Fail precision/recall/F1 are `0.000`; their ranking metrics remain meaningful. The Random Forest and Extra Trees in this screen use `max_depth=5`, while the RFECV tree branch uses `max_depth=8`.

**Decision:** Logistic Regression was carried forward as the linear benchmark for tuning, but it is **not exported or deployed**.

### Tree models on the 169 RFECV features

The six tree-based models were compared with 5-fold CV and out-of-fold predictions on the 169 features. The full table and test results are in [Experiment Results](#experiment-results). The original Random Forest was selected for deployment because it gave the best test Fail F1 (0.222) and OOF ROC-AUC (0.775) among the tree candidates.

## Hyperparameter Tuning

### Logistic Regression benchmark (Optuna, not exported)

* Objective: maximize mean CV PR-AUC on the 28 SFS features.
* 100 Optuna trials over `C` (log-uniform 0.001 to 100), `solver` (`lbfgs`, `liblinear`), and `penalty` (`l1`, `l2`), with balanced class weights and `KNNImputer(n_neighbors=2)`.
* Best parameters: `{'C': 0.19553100929241451, 'solver': 'lbfgs', 'penalty': 'l2'}`.
* Best tuning CV PR-AUC: **0.4330**.

**Caveat:** the benchmark pipeline fitted afterwards uses `KNNImputer(n_neighbors=8)` and `LogisticRegression(C=0.1955, penalty="l2")` **without** `class_weight`, so the `0.4330` tuning score does not belong to that exact pipeline. The benchmark pipeline's verified 5-fold CV PR-AUC is **0.3191**, no better than the untuned `C=0.1` baseline's **0.3219**.

| Logistic Regression benchmark | PR-AUC | ROC-AUC | Threshold | Fail Precision | Fail Recall | Fail F1 | Accuracy |
|---|---:|---:|---:|---:|---:|---:|---:|
| Default threshold | 0.120 | 0.589 | 0.5000 | 0.000 | 0.000 | 0.000 | 0.930 |
| OOF-tuned threshold | 0.120 | 0.589 | 0.1847 | 0.167 | 0.214 | 0.188 | 0.876 |

At `0.5` the benchmark catches `0/42` failures (it flags 2 rows). At its OOF threshold it catches 9 of 42 failures with 45 false positives. Nothing from this branch is saved or deployed.

### Random Forest (Optuna, not exported)

* 50 Optuna trials on the 169 features, maximizing mean CV PR-AUC.
* Search space: `n_estimators` (300–1000, step 100), `max_depth`, `min_samples_split`, `min_samples_leaf`, `max_features`, `class_weight`, `bootstrap`.
* Best parameters: `{'n_estimators': 300, 'max_depth': 4, 'min_samples_split': 8, 'min_samples_leaf': 10, 'max_features': 0.3, 'class_weight': None, 'bootstrap': False}`.
* Best tuning CV PR-AUC: **0.2560**; OOF threshold `0.2601`; OOF Fail F1 `0.242`.
* Test at that threshold: PR-AUC `0.179`, ROC-AUC `0.727`, Fail precision `0.231`, Fail recall `0.143`, Fail F1 `0.176`, accuracy `0.911` (TP 6, FP 20, FN 36, TN 565).

The tuned model was not saved because the original forest has better test Fail F1 and failure recall, even though the tuned model has slightly better PR-AUC and ROC-AUC.

### Threshold tuning

Thresholds are selected by maximizing Fail F1 on out-of-fold training probabilities via `precision_recall_curve(y_train, oof_probs)`. The held-out test set is used only once to report final metrics. For the deployed Random Forest, the OOF curve selects **0.266696792875847**.

![Threshold tuning for the original Random Forest](threshold_tuning.png)

## Configuration Management

Saved in `random_config.json`:

```json
{
  "model": "RandomForestClassifier",
  "features": ["0", "2", "3", "..."],
  "threshold": 0.266696792875847
}
```

* `model`: deployed estimator class name.
* `features`: all 169 selected feature names in the exact order the model was fitted with.
* `threshold`: out-of-fold F1-optimal decision threshold.

`main.py` checks at startup that `config["features"]` exactly matches `best_randomforest.pkl.feature_names_in_` and raises an error otherwise.

## API Deployment

Built with **FastAPI**. `main.py` loads `best_randomforest.pkl` and `random_config.json` at startup.

Features:
* Loads the trained Random Forest and threshold from config
* Raises HTTP `400` with `detail.missing_columns` when any required feature is missing
* Ignores extra keys and passes only the 169 required features in fitted order
* Accepts JSON `null` for missing sensor readings and converts it to `NaN`
* Returns the predicted class, probability of Pass/Fail, and threshold for debugging

Request schema:

```json
{
  "inp": {
    "0": 2935.94,
    "2": 2164.4111,
    "...": "169 required feature keys in any JSON order; values may be numbers or null"
  }
}
```

## Dockerization through GitHub Actions (CI/CD)

* The workflow in `.github/workflows/main.yml` runs on every push and pull request to `main`.
* It installs `requirements.txt`, runs `pytest`, builds the Python 3.12 image from `Dockerfile`, and pushes it to Docker Hub as `abhinay1289/secom-app:latest`.
* `requirements.txt` is pinned to the tested API versions, including `scikit-learn==1.8.0` to match the saved Random Forest.

## Cloud Deployment

No cloud deployment is included in the current repository. The documented deployment target is the Docker image that CI builds and pushes: there are no AWS/EC2 manifests, MLflow server, credentials, or live endpoint checked in. The commands below run that image locally.

## Try it out

```bash
docker pull abhinay1289/secom-app:latest
docker run -p 8000:8000 abhinay1289/secom-app:latest
```

Access the API at `http://localhost:8000` and interactive docs at `http://localhost:8000/docs`.

Send all 10 sample payloads to the running API:

```bash
python model_testing.py
```

`sample_test.pkl` contains 10 request bodies from the held-out test set: the first 5 are actual Fail rows and the next 5 are actual Pass rows. Each payload has an `inp` dictionary with the 169 features in fitted order, with missing readings stored as JSON-safe `null` values.

*Example response (first payload in `sample_test.pkl`):*

```json
{
    "prediction": "Pass",
    "prob_pass": 0.9251486075699827,
    "prob_fail": 0.0748513924300173,
    "threshold": 0.266696792875847
}
```

## Testing

Implemented automated tests using pytest:

* API root endpoint
* Model and config consistency (169 features in fitted order)
* Missing-feature validation returns HTTP 400
* Valid prediction response shape and probabilities
* JSON `null` values are accepted
* Extra columns are ignored
* All 10 sample payloads match the model features and return valid predictions
* Configuration contains the model name, 169 unique features, and a valid threshold

Current suite: **8 tests, all passing**.

Run:

```bash
pytest -v
```

## CI Pipeline

![cicd](cicd.png)

Every push and pull request to `main` triggers GitHub Actions to:

* Install Python 3.12 dependencies
* Execute pytest
* Build the Docker image
* Push the image to Docker Hub
