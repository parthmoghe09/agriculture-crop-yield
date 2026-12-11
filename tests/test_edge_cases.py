import os
import sys
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.inference import InputValidationError, predict_python_reference

BASE = {
    "Rainfall_mm": 550.0, "Temperature_Celsius": 27.5, "Days_to_Harvest": 105,
    "Fertilizer_Used": True, "Irrigation_Used": True,
    "Region": "North", "Soil_Type": "Loam", "Crop": "Wheat", "Weather_Condition": "Sunny"
}


def test_missing_field_rejected():
    bad = dict(BASE)
    del bad["Crop"]
    with pytest.raises(InputValidationError):
        predict_python_reference("linear_regression", bad)


def test_invalid_numeric_type_rejected():
    bad = dict(BASE, Rainfall_mm="not_a_number")
    with pytest.raises(InputValidationError):
        predict_python_reference("linear_regression", bad)


def test_nan_rejected():
    bad = dict(BASE, Rainfall_mm=float("nan"))
    with pytest.raises(InputValidationError):
        predict_python_reference("linear_regression", bad)


def test_unseen_category_warns_safely():
    rec = dict(BASE, Region="Mars")
    res = predict_python_reference("linear_regression", rec)
    assert len(res["warnings"]) >= 1
    assert isinstance(res["predictions"][0], float)


def test_out_of_range_warns_safely():
    rec = dict(BASE, Rainfall_mm=1500.0)
    res = predict_python_reference("linear_regression", rec)
    assert len(res["warnings"]) >= 1


def test_repeated_identical_inputs():
    res = predict_python_reference("linear_regression", [BASE, BASE])
    assert res["predictions"][0] == res["predictions"][1]
