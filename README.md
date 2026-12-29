![Python](https://img.shields.io/badge/Python-3.12-blue)
![scikit-learn](https://img.shields.io/badge/scikit--learn-1.8-orange)
![CatBoost](https://img.shields.io/badge/CatBoost-1.2.10-yellow)
![FastAPI](https://img.shields.io/badge/FastAPI-API-teal)
![Docker](https://img.shields.io/badge/Docker-Container-blue)
![GitHub Actions](https://img.shields.io/badge/CI-GitHub%20Actions-black)

# Secom Failure Classification (End-to-End ML + MLOps)

## Overview

This project detects manufacturing failures in the SECOM dataset using a leakage-safe, split-first workflow and a deployable FastAPI inference service. The data is high-dimensional and highly imbalanced, so model selection is driven by out-of-fold precision-recall metrics (PR-AUC and Fail F1) rather than accuracy.

**Dataset Details:**
* Rows: 1,567
* Columns: 592 (590 sensor readings, `Time`, `Pass/Fail`)
* Problem Type: Binary Classification (Highly Imbalanced)
* Class counts: Pass `0`: 1,463, Fail `1`: 104
* Target mapping: `{-1: 0, 1: 1}`
* Train/test split: stratified 60/40 (`random_state=32`) -> 940 training rows (62 Fail) and 627 test rows (42 Fail)

The workflow covers:
- Data cleaning, variance filtering, and imputation experiments
- Two feature-selection branches: sequential forward selection for the linear benchmark and RFECV for tree models
- Model experimentation and comparison across 9 classifiers
- Training-only model selection using out-of-fold Fail F1
- Optuna tuning of CatBoost using mean cross-validation average precision
- Threshold calibration using out-of-fold CatBoost predictions only
- Final held-out test reporting for the tuned CatBoost model
- FastAPI inference service
- API and configuration validation using pytest
- Containerization with Docker
- CI/CD with GitHub Actions (test, build, and publish the Docker image)

**Deployed model:** tuned `CatBoostClassifier` fitted on 169 RFECV-selected features, with an out-of-fold threshold of `0.033773209877015854`.

## Tech Stack

- **Language:** Python 3.12
- **ML:** scikit-learn 1.8.0, CatBoost 1.2.10, NumPy, pandas, Joblib
- **Feature selection:** RFECV (`scikit-learn`), Sequential Feature Selector (`mlxtend`, notebook only)
- **Experimentation:** Optuna, XGBoost, LightGBM, CatBoost, Extra Trees, Random Forest, Logistic Regression
- **API:** FastAPI, Uvicorn, Pydantic
- **Testing:** pytest, httpx
- **Containerization:** Docker
- **CI/CD:** GitHub Actions, Docker Hub

## Architecture

```mermaid
flowchart TD
    A["Raw SECOM data"] --> B["Stratified 60/40 train/test split"]
    B --> C["VarianceThreshold 0.01 (fit on train)"]
    C --> D["Drop 5 low-information features"]
    D --> E["RFECV with Extra Trees"]
    E --> F["169 selected features"]
    F --> G["Tree model comparison using training OOF failures"]
    G --> H["Optuna CatBoost tuning + OOF threshold 0.0338"]
    H --> I["Final held-out test report"]
    H --> J["FastAPI inference service"]
    J --> K["Docker image"]
    K --> L["GitHub Actions: test, build, and push"]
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
│   └── test_config.py          # 169 unique features and threshold checks
│
├── Dockerfile                  # Python 3.12 FastAPI image
├── README.md                   # Project documentation
│
├── Secom_Notebook.ipynb        # Modeling notebook; exports the tuned CatBoost model
├── cat_config.json             # Deployed model's 169 feature names and tuned threshold
├── best_cat_model.pkl          # Fitted tuned CatBoost classifier
│
├── main.py                     # FastAPI inference application
├── model_testing.py            # Sends the 10 sample payloads to the running API
├── sample_test.pkl             # 10 request payloads for API testing
├── requirements.txt            # Pinned API and test dependencies
├── uci-secom.csv               # SECOM dataset
│
├── cicd.png                    # CI pipeline screenshot
└── dashboard.png, fast-api-ui.png  # Earlier screenshots retained but not used by this README
```

## Experiment Results

All cross-validation uses 5-fold `StratifiedKFold(shuffle=True, random_state=32)`. The train/test split is stratified 60/40 with `random_state=32`: 940 training rows (62 Fail) and 627 test rows (42 Fail). Feature selection, model comparison, tuning, and threshold calibration use training data only. The held-out test set is reported after the tuned CatBoost model is fixed.

1. **Feature reduction and selection (training data only)**
   * `VarianceThreshold(0.01)` reduced 590 sensor columns to **314**.
   * Dropped 5 low-information features (`74, 209, 347, 478, 521`) based on training value counts and class crosstabs, leaving **309** candidate features.
   * `RFECV` around a balanced `ExtraTreesClassifier` selected **169 features** with mean CV PR-AUC **0.1983 +/- 0.0589** (best of 30 candidate sizes).

2. **Tree model comparison on the 169 RFECV features**
   * Compared Random Forest, Extra Trees, XGBoost, LightGBM, CatBoost, and Decision Tree.
   * Each model's threshold was selected from its own out-of-fold training predictions by maximizing Fail F1.
   * **CatBoost** was selected for tuning and deployment because it had the highest out-of-fold Fail F1 (**0.292**) with **0.516** failure recall. Extra Trees had higher recall (0.597) but a lower Fail F1 (0.270).
   * XGBoost had the best CV and OOF PR-AUC. Random Forest had the best OOF ROC-AUC.

| Model | CV PR-AUC | OOF PR-AUC | OOF ROC-AUC | OOF Threshold | OOF Fail Precision | OOF Fail Recall | OOF Fail F1 |
|---|---:|---:|---:|---:|---:|---:|---:|
| CatBoost | 0.213 | 0.176 | 0.754 | 0.3251 | 0.204 | **0.516** | **0.292** |
| LightGBM | 0.211 | 0.177 | 0.741 | 0.3479 | 0.213 | 0.435 | 0.286 |
| XGBoost | **0.257** | **0.195** | 0.748 | 0.1058 | 0.206 | 0.435 | 0.280 |
| Random Forest | 0.236 | 0.183 | **0.775** | 0.2667 | 0.228 | 0.339 | 0.273 |
| Extra Trees | 0.202 | 0.151 | 0.725 | 0.3575 | 0.175 | 0.597 | 0.270 |
| Decision Tree | 0.105 | 0.090 | 0.590 | 0.8523 | 0.145 | 0.355 | 0.206 |

3. **Hyperparameter tuning (Optuna CatBoost)**
   * 50 trials on the 169 features, maximizing mean 5-fold CV average precision (PR-AUC) on the training set.
   * Best tuning CV PR-AUC: **0.2877**.
   * Best parameters: `{'iterations': 875, 'learning_rate': 0.10569601285600451, 'depth': 4, 'l2_leaf_reg': 25.88205596456036, 'random_strength': 1.6445480086387736, 'bagging_temperature': 0.5485005978261934, 'border_count': 128, 'auto_class_weights': 'SqrtBalanced'}`.

4. **Final model and threshold selection**
   * After tuning, CatBoost out-of-fold probabilities were generated with the same 5-fold split.
   * The threshold maximizing out-of-fold Fail F1 is **0.033773209877015854**.
   * The tuned estimator was then fitted on all 940 training rows and evaluated once on the held-out test set.
   * The base-model test print in notebook cell 80 is exploratory. Model selection used OOF F1, and tuning and threshold calibration used training data only.

### Final Model Performance on Test Data

**PR-AUC: 0.170**
**ROC-AUC: 0.656**

**Untuned Performance (default threshold 0.5)**

| Class | Precision | Recall | F1-Score | Support |
| :--- | ---: | ---: | ---: | ---: |
| **0 (Pass)** | 0.934 | 0.993 | 0.963 | 585 |
| **1 (Fail)** | 0.200 | 0.024 | 0.043 | 42 |
| **Accuracy** | | | **0.928** | 627 |

At the default `0.5` threshold, CatBoost catches only **1 of 42** test failures and flags 5 of 627 rows.

**Tuned Performance @0.033773**

| Class | Precision | Recall | F1-Score | Support |
| :--- | ---: | ---: | ---: | ---: |
| **0 (Pass)** | 0.950 | 0.872 | 0.909 | 585 |
| **1 (Fail)** | 0.167 | 0.357 | 0.227 | 42 |
| **Accuracy** | | | **0.837** | 627 |

* The tuned CatBoost catches **15 of 42** test failures and flags **90 of 627** rows (`TP=15`, `FP=75`, `FN=27`, `TN=510`).
* Macro F1 at the tuned threshold: **0.568**.
* The calibrated threshold raises failure recall from `0.024` to `0.357` and Fail F1 from `0.043` to `0.227`, at the cost of more false positives and lower accuracy.
* With only 42 test failures, these estimates are noisy. The threshold itself was selected without using test labels.

### Final Pipeline

```text
Raw sensor vector (169 RFECV-selected features, missing values allowed as NaN)
        |
        v
CatBoostClassifier(
    iterations=875,
    learning_rate=0.105696,
    depth=4,
    l2_leaf_reg=25.882056,
    random_strength=1.644548,
    bagging_temperature=0.548501,
    border_count=128,
    auto_class_weights="SqrtBalanced",
    loss_function="Logloss"
)
        |
        v
Probability of Fail
        |
        v
Fail if prob_fail >= 0.033773209877015854, else Pass
```

No imputer or scaler is needed in the exported artifact. CatBoost handles missing feature values as `NaN` natively (`nan_mode="Min"`). The fitted estimator is saved with `joblib` as `best_cat_model.pkl`; its feature list and threshold are stored in `cat_config.json`.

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

**Decision:** KNN with `n_neighbors=2` and uniform weights was kept for the linear feature-selection benchmark. The deployed CatBoost model does not use imputation.

## Feature Selection Strategy

Two feature-selection branches were evaluated on training data only.

**Branch A - Sequential Forward Selection (linear benchmark)**
* Pipeline: `StandardScaler -> KNNImputer(n_neighbors=2, weights="uniform") -> LogisticRegression(C=0.1, class_weight="balanced", max_iter=5000)`
* Forward SFS over `k_features=(20, 100)`, scoring `average_precision`, 5-fold CV; completed all 100 steps.
* Selected **28 features** with selection CV PR-AUC **0.4310**.
* Feature names: `3, 4, 19, 59, 64, 65, 67, 73, 88, 117, 140, 155, 181, 204, 252, 275, 289, 290, 293, 321, 336, 390, 427, 428, 492, 548, 570, 577`.

**Branch B - RFECV with Extra Trees (deployed branch)**
* Estimator: `ExtraTreesClassifier(n_estimators=300, max_depth=5, min_samples_split=10, min_samples_leaf=5, max_features="sqrt", class_weight="balanced", random_state=42)`
* `RFECV(step=10, min_features_to_select=10, cv=5, scoring="average_precision")`, evaluating 30 subset sizes between 10 and 309 features.
* Selected **169 features** with mean CV PR-AUC **0.1983 +/- 0.0589**.
* The 169 feature names, in fitted order, are stored in `cat_config.json`.

**Decision:** the 169 RFECV features were used for tree-model comparison, CatBoost tuning, and deployment; the 28 SFS features were used only for the linear benchmark.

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

The six tree-based models were compared with 5-fold CV and out-of-fold predictions on the 169 features. CatBoost was selected for deployment because it had the highest out-of-fold Fail F1 (0.2922). The full comparison is in [Experiment Results](#experiment-results).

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

### CatBoost (Optuna, exported)

* 50 Optuna trials on the 169 features, maximizing mean 5-fold CV average precision on the training set.
* Search space: `iterations` (300-1200), `learning_rate` (0.01-0.15, log scale), `depth` (3-7), `l2_leaf_reg` (1-30, log scale), `random_strength` (0-2), `bagging_temperature` (0-5), `border_count` (`64`, `128`, `254`), and `auto_class_weights` (`Balanced`, `SqrtBalanced`).
* Best tuning CV PR-AUC: **0.2877**.
* Best parameters: `{'iterations': 875, 'learning_rate': 0.10569601285600451, 'depth': 4, 'l2_leaf_reg': 25.88205596456036, 'random_strength': 1.6445480086387736, 'bagging_temperature': 0.5485005978261934, 'border_count': 128, 'auto_class_weights': 'SqrtBalanced'}`.
* Tuned model OOF threshold: **0.033773209877015854**.
* The tuned CatBoost classifier is saved as `best_cat_model.pkl`.

### Threshold tuning

Thresholds are selected by maximizing Fail F1 on out-of-fold training probabilities via `precision_recall_curve(y_train, oof_probs)`. For the deployed tuned CatBoost model, the OOF curve selects **0.033773209877015854**. The held-out test labels are used only for the final report.

## Configuration Management

Saved in `cat_config.json`:

```json
{
  "features": ["0", "2", "3", "..."],
  "tuned_threshold": 0.033773209877015854
}
```

* `features`: all 169 selected feature names in the exact order the model was fitted with.
* `tuned_threshold`: out-of-fold F1-optimal decision threshold for the tuned CatBoost model.

`main.py` checks at startup that `config["features"]` exactly matches `best_cat_model.pkl.feature_names_` and raises an error otherwise.

## API Deployment

![fast-api](fast-api-ui.png)

Built with **FastAPI**. `main.py` loads `best_cat_model.pkl` and `cat_config.json` at startup.

Features:
* Loads the tuned CatBoost classifier and its threshold from config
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
* `requirements.txt` is pinned to the tested API versions, including `catboost==1.2.10` and `scikit-learn==1.8.0`, to match the saved CatBoost model.

## Deployment Notes

`main.py` loads the model and configuration from the current working directory. Run it from the project root, or from `/app` in the Docker image, so both files are found.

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
    "prob_pass": 0.9996193849927263,
    "prob_fail": 0.0003806150072737442,
    "threshold": 0.033773209877015854
}
```

## Testing

Implemented automated tests using pytest:

* API root endpoint
* Model and config consistency (CatBoost model with 169 features in fitted order)
* Missing-feature validation returns HTTP 400
* Valid prediction response shape and probabilities
* JSON `null` values are accepted
* Extra columns are ignored
* All 10 sample payloads match the model features and return valid predictions
* Configuration contains 169 unique features and a valid threshold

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
