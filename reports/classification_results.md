# Classification Results Report

- **Target Thresholds (Training Partition Percentiles):** `p33 = 3.8440`, `p67 = 5.4551` (`Low`, `Medium`, `High`).
- **Test Set Size:** 200,000 observations.

| Model | Accuracy | Macro F1 | Weighted F1 | Train Time |
| :--- | :---: | :---: | :---: | :---: |
| Logistic Regression (Without PCA) | 0.8403 | 0.8419 | 0.8410 | 8.31s |
| Logistic Regression (With PCA 95%) | 0.8167 | 0.8188 | 0.8178 | 7.45s |
| K-Nearest Neighbors Classification | 0.7962 | 0.7976 | 0.7966 | 0.12s |
| Support Vector Machine Classification (RBF) | 0.8374 | 0.8397 | 0.8389 | 32.58s |
| Gaussian Naive Bayes | 0.7970 | 0.7980 | 0.7969 | 4.69s |
| Decision Tree Classification | 0.8345 | 0.8358 | 0.8349 | 10.74s |
