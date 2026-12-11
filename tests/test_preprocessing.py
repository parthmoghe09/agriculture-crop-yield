import os
import sys
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.config import ALL_INPUT_FEATURES
from src.preprocessing import build_polynomial_preprocessor, build_standard_preprocessor


def _sample_df():
    return pd.DataFrame([
        {
            "Rainfall_mm": 550.0, "Temperature_Celsius": 27.5, "Days_to_Harvest": 105.0,
            "Fertilizer_Used": 1.0, "Irrigation_Used": 0.0,
            "Region": "North", "Soil_Type": "Loam", "Crop": "Wheat", "Weather_Condition": "Sunny"
        },
        {
            "Rainfall_mm": 300.0, "Temperature_Celsius": 20.0, "Days_to_Harvest": 90.0,
            "Fertilizer_Used": 0.0, "Irrigation_Used": 1.0,
            "Region": "South", "Soil_Type": "Clay", "Crop": "Rice", "Weather_Condition": "Rainy"
        },
    ])[ALL_INPUT_FEATURES]


def test_standard_preprocessor_shape_and_unseen_category():
    df = _sample_df()
    prep = build_standard_preprocessor(scale_numeric=True)
    X_t = prep.fit_transform(df)
    assert X_t.shape[0] == 2
    df_unseen = df.copy()
    df_unseen.loc[0, "Region"] = "UnknownRegion"
    X_u = prep.transform(df_unseen)
    assert X_u.shape == X_t.shape


def test_polynomial_preprocessor_expansion():
    df = _sample_df()
    prep1 = build_polynomial_preprocessor(degree=1)
    prep2 = build_polynomial_preprocessor(degree=2)
    X1 = prep1.fit_transform(df)
    X2 = prep2.fit_transform(df)
    assert X2.shape[1] > X1.shape[1]
