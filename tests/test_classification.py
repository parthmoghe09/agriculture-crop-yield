import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.config import CLASS_LABELS, METADATA_DIR
from src.inference import predict_python_reference
from src.utils import load_json

SAMPLE = {
    "Rainfall_mm": 550.0, "Temperature_Celsius": 27.5, "Days_to_Harvest": 105,
    "Fertilizer_Used": True, "Irrigation_Used": True,
    "Region": "North", "Soil_Type": "Loam", "Crop": "Wheat", "Weather_Condition": "Sunny"
}


def test_classification_metrics_and_predictions():
    metrics = load_json(os.path.join(METADATA_DIR, "model_metrics.json"))["classification"]
    for mid in [
        "logistic_regression", "logistic_regression_pca", "knn_classification",
        "svm_classification", "gaussian_nb", "decision_tree"
    ]:
        assert mid in metrics
        assert metrics[mid]["accuracy"] > 0.7
        res = predict_python_reference(mid, SAMPLE)
        assert res["predictions"][0] in CLASS_LABELS
        assert set(res["probabilities"][0].keys()) == set(CLASS_LABELS)
