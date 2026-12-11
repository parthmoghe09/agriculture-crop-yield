import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.export_models import MODEL_SPECS
from src.inference import predict_python_reference

SAMPLE = {
    "Rainfall_mm": 400.0, "Temperature_Celsius": 22.0, "Days_to_Harvest": 110,
    "Fertilizer_Used": False, "Irrigation_Used": True,
    "Region": "East", "Soil_Type": "Sandy", "Crop": "Maize", "Weather_Condition": "Cloudy"
}


def test_all_10_python_reference_models_infer():
    assert len(MODEL_SPECS) == 10
    for mid, _, _, _ in MODEL_SPECS:
        res = predict_python_reference(mid, SAMPLE)
        assert res["model_id"] == mid
