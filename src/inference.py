import os
import joblib
import numpy as np
import pandas as pd

from src.config import (
    ALL_INPUT_FEATURES,
    BOOLEAN_FEATURES,
    CATEGORICAL_FEATURES,
    NUMERICAL_FEATURES,
    PYTHON_REF_DIR,
)
from src.export_models import MODEL_SPECS

VALID_CATEGORIES = {
    "Region": ["East", "North", "South", "West"],
    "Soil_Type": ["Chalky", "Clay", "Loam", "Peaty", "Sandy", "Silt"],
    "Crop": ["Barley", "Cotton", "Maize", "Rice", "Soybean", "Wheat"],
    "Weather_Condition": ["Cloudy", "Rainy", "Sunny"],
}

TRAINING_RANGES = {
    "Rainfall_mm": (100.0, 1000.0),
    "Temperature_Celsius": (15.0, 40.0),
    "Days_to_Harvest": (60.0, 149.0),
}

_MODEL_LOOKUP = {m[0]: (m[1], m[2]) for m in MODEL_SPECS}


class InputValidationError(ValueError):
    pass


def validate_and_prepare_records(records) -> tuple[pd.DataFrame, list]:
    """
    Validate input dict or list of dicts against the feature contract.
    Returns (prepared_dataframe, list_of_warnings).
    """
    if isinstance(records, dict):
        records = [records]
    if not isinstance(records, list) or len(records) == 0:
        raise InputValidationError("Input must be a non-empty dict or list of dicts.")

    warnings_list = []
    cleaned_rows = []

    for row_idx, rec in enumerate(records):
        if not isinstance(rec, dict):
            raise InputValidationError(f"Record {row_idx} must be a JSON object/dict.")

        # Check missing required fields
        missing = [f for f in ALL_INPUT_FEATURES if f not in rec or rec[f] is None]
        if missing:
            raise InputValidationError(f"Record {row_idx} missing required fields: {missing}")

        row = {}
        # Numerical validation
        for col in NUMERICAL_FEATURES:
            val = rec[col]
            if isinstance(val, bool) or not isinstance(val, (int, float)):
                raise InputValidationError(f"Record {row_idx} field '{col}' must be numeric, got {type(val).__name__}.")
            fval = float(val)
            if not np.isfinite(fval):
                raise InputValidationError(f"Record {row_idx} field '{col}' must be finite, got {val}.")
            lo, hi = TRAINING_RANGES[col]
            if fval < lo or fval > hi:
                warnings_list.append(
                    f"Record {row_idx} field '{col}'={fval} is outside observed training range [{lo}, {hi}]."
                )
            row[col] = np.float32(fval)

        # Boolean validation
        for col in BOOLEAN_FEATURES:
            val = rec[col]
            if isinstance(val, bool):
                row[col] = np.float32(1.0 if val else 0.0)
            elif isinstance(val, (int, float)) and val in (0, 1):
                row[col] = np.float32(float(val))
            else:
                raise InputValidationError(
                    f"Record {row_idx} field '{col}' must be boolean or 0/1, got {val!r}."
                )

        # Categorical validation
        for col in CATEGORICAL_FEATURES:
            val = rec[col]
            if not isinstance(val, str) or not val.strip():
                raise InputValidationError(f"Record {row_idx} field '{col}' must be a non-empty string.")
            if val not in VALID_CATEGORIES[col]:
                warnings_list.append(
                    f"Record {row_idx} field '{col}'='{val}' is unseen in training categories {VALID_CATEGORIES[col]}; "
                    "OneHotEncoder(handle_unknown='ignore') will encode it as all-zeros."
                )
            row[col] = val

        cleaned_rows.append(row)

    df = pd.DataFrame(cleaned_rows, columns=ALL_INPUT_FEATURES)
    for col in NUMERICAL_FEATURES + BOOLEAN_FEATURES:
        df[col] = df[col].astype(np.float32)
    return df, warnings_list


def predict_python_reference(model_id: str, records) -> dict:
    if model_id not in _MODEL_LOOKUP:
        raise InputValidationError(f"Unknown model_id '{model_id}'. Valid IDs: {list(_MODEL_LOOKUP.keys())}")

    outcome, joblib_name = _MODEL_LOOKUP[model_id]
    model_path = os.path.join(PYTHON_REF_DIR, outcome, joblib_name)
    pipe = joblib.load(model_path)

    df_in, warnings_list = validate_and_prepare_records(records)

    if outcome == "regression":
        preds = pipe.predict(df_in)
        return {
            "model_id": model_id,
            "outcome": outcome,
            "predictions": [round(float(p), 6) for p in preds],
            "unit": "tons_per_hectare",
            "warnings": warnings_list,
        }
    elif outcome == "classification":
        preds = pipe.predict(df_in)
        probs = None
        classes = None
        if hasattr(pipe, "predict_proba"):
            probs = pipe.predict_proba(df_in)
            classes = [str(c) for c in pipe.classes_]
        out = {
            "model_id": model_id,
            "outcome": outcome,
            "predictions": [str(p) for p in preds],
            "classes": classes,
            "probabilities": [
                {cls: round(float(prob), 6) for cls, prob in zip(classes, row_p)}
                for row_p in probs
            ] if probs is not None else None,
            "warnings": warnings_list,
        }
        return out
    else:
        preds = pipe.predict(df_in)
        return {
            "model_id": model_id,
            "outcome": outcome,
            "cluster_ids": [int(c) for c in preds],
            "warnings": warnings_list,
        }
