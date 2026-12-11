import os
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from src.config import (
    RAW_DATA_PATH,
    PROCESSED_DATA_DIR,
    METADATA_DIR,
    RANDOM_STATE,
    TEST_SIZE,
    TARGET_COLUMN,
    NUMERICAL_FEATURES,
    BOOLEAN_FEATURES,
    CATEGORICAL_FEATURES,
    ALL_INPUT_FEATURES,
    CLASS_LABELS,
)
from src.utils import ensure_dir, save_json


def load_raw_dataset(path: str = RAW_DATA_PATH) -> pd.DataFrame:
    df = pd.read_csv(path)
    return df


def prepare_input_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    """Ensure consistent dtypes for model input features."""
    out = df[ALL_INPUT_FEATURES].copy()
    for col in NUMERICAL_FEATURES:
        out[col] = out[col].astype(np.float32)
    for col in BOOLEAN_FEATURES:
        out[col] = out[col].astype(np.float32)
    for col in CATEGORICAL_FEATURES:
        out[col] = out[col].astype(str)
    return out


def audit_dataset(df: pd.DataFrame) -> dict:
    missing = {col: int(cnt) for col, cnt in df.isnull().sum().items()}
    dup_count = int(df.duplicated().sum())
    negative_yield_count = int((df[TARGET_COLUMN] < 0).sum())
    zero_yield_count = int((df[TARGET_COLUMN] == 0).sum())
    near_zero_yield_count = int((df[TARGET_COLUMN].abs() < 0.5).sum())

    numerical_stats = {}
    for col in NUMERICAL_FEATURES + [TARGET_COLUMN]:
        s = df[col]
        q1, q3 = float(s.quantile(0.25)), float(s.quantile(0.75))
        iqr = q3 - q1
        outliers = int(((s < q1 - 1.5 * iqr) | (s > q3 + 1.5 * iqr)).sum())
        numerical_stats[col] = {
            "dtype": str(s.dtype),
            "min": float(s.min()),
            "max": float(s.max()),
            "mean": float(s.mean()),
            "std": float(s.std()),
            "median": float(s.median()),
            "q25": q1,
            "q75": q3,
            "iqr_outlier_count": outliers,
        }

    categorical_stats = {}
    for col in CATEGORICAL_FEATURES + BOOLEAN_FEATURES:
        vc = df[col].value_counts()
        categorical_stats[col] = {
            "dtype": str(df[col].dtype),
            "n_unique": int(df[col].nunique()),
            "values": [str(v) if isinstance(v, str) else bool(v) for v in sorted(df[col].unique().tolist())],
            "counts": {str(k): int(v) for k, v in vc.items()},
        }

    profile = {
        "dataset_name": "agriculture_crop_yield.csv",
        "rows": int(df.shape[0]),
        "columns": int(df.shape[1]),
        "column_names": df.columns.tolist(),
        "target_column": TARGET_COLUMN,
        "numerical_features": NUMERICAL_FEATURES,
        "boolean_features": BOOLEAN_FEATURES,
        "categorical_features": CATEGORICAL_FEATURES,
        "missing_values": missing,
        "duplicate_rows": dup_count,
        "negative_yield_count": negative_yield_count,
        "zero_yield_count": zero_yield_count,
        "near_zero_yield_count_abs_lt_0_5": near_zero_yield_count,
        "numerical_stats": numerical_stats,
        "categorical_stats": categorical_stats,
    }
    return profile


def assign_yield_categories(y: pd.Series, p33: float, p67: float) -> pd.Series:
    labels = np.where(y <= p33, "Low", np.where(y <= p67, "Medium", "High"))
    return pd.Series(labels, index=y.index, name="Yield_Category")


def get_train_test_splits(df: pd.DataFrame = None, save_metadata: bool = True):
    """
    Create a single reproducible 80:20 train-test split shared across regression
    and classification. Classification thresholds (33rd & 67th percentiles) are
    computed strictly on the training partition only.
    """
    if df is None:
        df = load_raw_dataset()

    X = prepare_input_dataframe(df)
    y_reg = df[TARGET_COLUMN].astype(np.float32).copy()

    X_train, X_test, y_train_reg, y_test_reg = train_test_split(
        X, y_reg, test_size=TEST_SIZE, random_state=RANDOM_STATE
    )

    # Compute 33rd and 67th percentiles strictly on training yield
    p33 = float(np.percentile(y_train_reg, 33))
    p67 = float(np.percentile(y_train_reg, 67))

    y_train_cls = assign_yield_categories(y_train_reg, p33, p67)
    y_test_cls = assign_yield_categories(y_test_reg, p33, p67)

    if save_metadata:
        ensure_dir(METADATA_DIR)
        ensure_dir(PROCESSED_DATA_DIR)
        thresholds_meta = {
            "method": "training_partition_percentiles",
            "percentiles": {"low_upper_percentile": 33, "medium_upper_percentile": 67},
            "thresholds": {"p33": p33, "p67": p67},
            "unit": "tons_per_hectare",
            "class_order": CLASS_LABELS,
            "rules": {
                "Low": f"yield <= {p33:.6f}",
                "Medium": f"{p33:.6f} < yield <= {p67:.6f}",
                "High": f"yield > {p67:.6f}",
            },
            "train_class_counts": {k: int((y_train_cls == k).sum()) for k in CLASS_LABELS},
            "test_class_counts": {k: int((y_test_cls == k).sum()) for k in CLASS_LABELS},
        }
        save_json(thresholds_meta, os.path.join(METADATA_DIR, "classification_thresholds.json"))

    return X_train, X_test, y_train_reg, y_test_reg, y_train_cls, y_test_cls, (p33, p67)
