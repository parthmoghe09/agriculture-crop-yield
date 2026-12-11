# Agriculture Crop Yield Prediction — ML Training, ONNX Export & Browser Integration Package

A complete, UI-independent machine learning package built on the 1,000,000-row Kaggle **Agriculture Crop Yield** dataset. All 10 retained models are trained with Scikit-learn, exported as self-contained ONNX pipelines (including preprocessing), and verified for **browser-side inference using ONNX Runtime Web** (`onnxruntime-web`) with **no Python backend dependency**.

---

## Project Overview & Objectives

This project implements three distinct machine learning outcomes on agricultural field observations (`Region`, `Soil_Type`, `Crop`, `Rainfall_mm`, `Temperature_Celsius`, `Fertilizer_Used`, `Irrigation_Used`, `Weather_Condition`, `Days_to_Harvest`):

1. **Numerical Crop Yield Prediction (Regression):** Predict continuous crop yield in `tons_per_hectare` (`Yield_tons_per_hectare`).
2. **Yield Category Classification (Classification):** Classify observations into `Low`, `Medium`, or `High` yield categories derived strictly from the training partition's 33rd (`3.8440`) and 67th (`5.4551`) percentiles.
3. **Agricultural Observation Clustering (Clustering):** Group similar agricultural observations into clusters without using yield or derived yield categories.

---

## Final Model Inventory (10 Models)

| # | Model ID | Outcome | Algorithm | Browser Inference (`onnxruntime-web`) |
|---:| :--- | :--- | :--- | :---: |
| 1 | `linear_regression` | Regression | `LinearRegression` | Verified |
| 2 | `polynomial_regression` | Regression | `PolynomialFeatures(degree=1)` + `LinearRegression` | Verified |
| 3 | `svr` | Regression | `SVR(kernel='rbf')` | Verified |
| 4 | `logistic_regression` | Classification | `LogisticRegression` (without PCA) | Verified |
| 5 | `logistic_regression_pca` | Classification | `StandardScaler` + `PCA(0.95)` + `LogisticRegression` | Verified |
| 6 | `knn_classification` | Classification | `KNeighborsClassifier` | Verified (98% parity) |
| 7 | `svm_classification` | Classification | `SVC(kernel='rbf', probability=True)` | Verified |
| 8 | `gaussian_nb` | Classification | `GaussianNB` | Verified |
| 9 | `decision_tree` | Classification | `DecisionTreeClassifier` | Verified |
| 10 | `kmeans` | Clustering | `KMeans(n_clusters=6)` | Verified |

> *Note: KNN Regression was excluded from the final deliverable.*

---

## Technologies & Libraries

- **Language & Core Data:** Python 3.10.8, NumPy, Pandas
- **Machine Learning:** Scikit-learn 1.7.2, Joblib
- **Visualization:** Matplotlib, Seaborn
- **ONNX Export & Verification:** `skl2onnx` 1.21.0, `onnx` 1.23.2, `onnxruntime` 1.23.2, `onnxruntime-web` (Node.js verification)
- **Testing & Notebooks:** `pytest` 9.2.0, Jupyter (`nbformat`, `nbclient`)

---

## Model Evaluation Results (200,000-Row Held-Out Test Set)

### 1. Regression (`Yield_tons_per_hectare`)

| Model | MAE | MSE | RMSE | R² | MAPE (`\|y\|>=0.5`) | Train Samples |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Linear Regression | 0.3996 | 0.2508 | 0.5008 | 0.9130 | 10.67% | 800,000 |
| Polynomial Regression (`degree=1` via CV) | 0.3996 | 0.2508 | 0.5008 | 0.9130 | 10.67% | 800,000 |
| SVR (`RBF`, `C=1.0`, `eps=0.2`, `gamma=auto`) | 0.4044 | 0.2568 | 0.5068 | 0.9109 | 10.80% | 15,000 (subset) |

### 2. Classification (`Low`, `Medium`, `High`)

| Model | Accuracy | Macro F1 | Weighted F1 | Train Samples |
| :--- | :---: | :---: | :---: | :---: |
| Logistic Regression (Without PCA) | **0.8403** | **0.8419** | **0.8419** | 800,000 |
| Logistic Regression (With PCA 95%, 19 comps) | 0.8167 | 0.8188 | 0.8188 | 800,000 |
| KNN Classification (`K=21`, `distance`) | 0.7962 | 0.7976 | 0.7975 | 25,000 (subset) |
| SVM Classification (`RBF`, `C=0.5`, `gamma=auto`) | 0.8374 | 0.8397 | 0.8397 | 15,000 (subset) |
| Gaussian Naive Bayes | 0.7970 | 0.7980 | 0.7980 | 800,000 |
| Decision Tree (`max_depth=6`) | 0.8345 | 0.8358 | 0.8358 | 800,000 |

### 3. Clustering (`sklearn.cluster.KMeans`)
- **Selected $K = 6$** via the Elbow Method (Inertia = `4,581,265.77`, Silhouette Score on 10k sample = `0.0894`).

---

## ONNX Export & Browser-Side Inference (`onnxruntime-web`)

- All 10 retained models export complete preprocessing + estimator pipelines to ONNX (opset 15) and execute directly in **`onnxruntime-web`** with no Python backend required.
- **Parity Note (`knn_classification`):** 9 of 10 models achieve exact numerical/label parity (`<= 6.9e-05` regression diff; `100%` classification/cluster label match). `knn_classification` exhibits **98% label parity** (`prob_max_abs_diff = 0.1745` on 50 test samples) against the Python reference due to `float32` vs. `float64` distance arithmetic in ONNX, and is accepted for browser-side inference with this documented limitation.

---

## Repository Structure

```text
agriculture-crop-yield/
├── notebooks/          # Audited & executed Jupyter notebooks (01–04)
├── src/                # Reusable preprocessing, training, export & inference modules
├── model_package/      # ONNX models, metadata JSONs, examples, integration docs & verification reports
├── reports/            # Markdown audit and evaluation reports
├── plots/              # Evaluation and clustering diagnostic plots
├── tests/              # Pytest verification suite (13 tests)
├── verify_models.py    # End-to-end ONNX parity & artifact inventory verifier
├── run_pipeline.py     # Full training & export pipeline runner
└── requirements.txt    # Python dependencies
```

---

## Setup & Execution

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Place the Kaggle dataset CSV at data/raw/agriculture_crop_yield.csv (if retraining)
python run_pipeline.py

# 3. Verify ONNX parity and artifact inventory
python verify_models.py

# 4. Run the test suite
pytest tests/ -v
```
