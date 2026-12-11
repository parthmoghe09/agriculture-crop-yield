# Dataset Audit Report

- **Source File:** `data/raw/agriculture_crop_yield.csv`
- **Dimensions:** 1,000,000 rows × 10 columns
- **Target Column:** `Yield_tons_per_hectare` (`float64`, range `[-1.1476, 9.9634]`)
- **Missing Values:** 0 across all 10 columns
- **Duplicate Rows:** 0
- **Negative Yields:** 231 observations (`< 0`), retained as valid extreme/synthetic observations; MAPE is computed on `|y_true| >= 0.5` to avoid near-zero division instability.
