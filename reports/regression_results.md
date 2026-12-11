# Regression Results Report

Evaluated on the untouched 200,000-row held-out test set (`random_state=42`).
*Note: KNN Regression was excluded from the final deliverable.*

| Model | MAE | MSE | RMSE | R² | MAPE (`|y|>=0.5`) | Train Time |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Linear Regression | 0.3996 | 0.2508 | 0.5008 | 0.9130 | 10.67% | 3.74s |
| Polynomial Regression | 0.3996 | 0.2508 | 0.5008 | 0.9130 | 10.67% | 2.66s |
| SVR (RBF) | 0.4044 | 0.2568 | 0.5068 | 0.9109 | 10.80% | 12.66s |

- **Polynomial Regression:** 3-fold CV selected `degree=1` (CV RMSE = 0.5005), matching Linear Regression.
- **SVR (RBF):** Trained on 15,000-sample subset (`C=1.0`, `epsilon=0.2`, `gamma='auto'`), evaluated on all 200,000 test rows.
