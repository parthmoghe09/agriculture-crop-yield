import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.config import METADATA_DIR
from src.inference import predict_python_reference
from src.utils import load_json

SAMPLE = {
    "Rainfall_mm": 550.0, "Temperature_Celsius": 27.5, "Days_to_Harvest": 105,
    "Fertilizer_Used": True, "Irrigation_Used": True,
    "Region": "North", "Soil_Type": "Loam", "Crop": "Wheat", "Weather_Condition": "Sunny"
}


def test_regression_metrics_and_predictions():
    metrics = load_json(os.path.join(METADATA_DIR, "model_metrics.json"))["regression"]
    assert "knn_regression" not in metrics
    assert set(metrics.keys()) == {"linear_regression", "polynomial_regression", "svr"}
    for mid in ["linear_regression", "polynomial_regression", "svr"]:
        assert metrics[mid]["r2"] > 0.7
        res = predict_python_reference(mid, SAMPLE)
        assert len(res["predictions"]) == 1
        assert isinstance(res["predictions"][0], float)
