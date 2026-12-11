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


def test_clustering_profile_and_prediction():
    clu = load_json(os.path.join(METADATA_DIR, "cluster_profiles.json"))
    k = clu["selected_k"]
    assert 2 <= k <= 10
    res = predict_python_reference("kmeans", SAMPLE)
    assert 0 <= res["cluster_ids"][0] < k
