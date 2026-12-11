# Inference Contract

## 1. Input Contract
All 10 models accept the 9 input fields defined in `metadata/feature_schema.json`:
- Numerical (`float32`): `Rainfall_mm`, `Temperature_Celsius`, `Days_to_Harvest`
- Boolean (`float32` 0.0/1.0 in ONNX): `Fertilizer_Used`, `Irrigation_Used`
- Categorical (`string`): `Region`, `Soil_Type`, `Crop`, `Weather_Condition`

Preprocessing (imputation, scaling, polynomial expansion, one-hot encoding, PCA) is embedded inside each ONNX graph. **Do not re-apply scaling or encoding in the frontend.**

## 2. Model Routing Table (Browser-Only `onnxruntime-web`)
| Model ID | Outcome | Inference Method | Browser Ready | ONNX Artifact |
| :--- | :--- | :--- | :---: | :--- |
| `linear_regression` | regression | `onnxruntime-web` | True | `models/regression/linear_regression.onnx` |
| `polynomial_regression` | regression | `onnxruntime-web` | True | `models/regression/polynomial_regression.onnx` |
| `svr` | regression | `onnxruntime-web` | True | `models/regression/svr.onnx` |
| `logistic_regression` | classification | `onnxruntime-web` | True | `models/classification/logistic_regression.onnx` |
| `logistic_regression_pca` | classification | `onnxruntime-web` | True | `models/classification/logistic_regression_pca.onnx` |
| `knn_classification` | classification | `onnxruntime-web` | True | `models/classification/knn_classification.onnx` |
| `svm_classification` | classification | `onnxruntime-web` | True | `models/classification/svm_classification.onnx` |
| `gaussian_nb` | classification | `onnxruntime-web` | True | `models/classification/gaussian_nb.onnx` |
| `decision_tree` | classification | `onnxruntime-web` | True | `models/classification/decision_tree.onnx` |
| `kmeans` | clustering | `onnxruntime-web` | True | `models/clustering/kmeans.onnx` |

> **Note:** `knn_regression` is excluded from this package. All 10 retained models run directly in the browser via `onnxruntime-web` with no Python backend dependency. `knn_classification` exhibits 98% label parity (`prob_max_abs_diff = 0.1745`) against the Python reference due to `float32` distance arithmetic in ONNX.
