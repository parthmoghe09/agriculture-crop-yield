import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.config import METADATA_DIR, VERIFICATION_DIR
from src.utils import load_json


def test_all_10_models_browser_compatible_and_no_fallback():
    reg = load_json(os.path.join(METADATA_DIR, "model_registry.json"))
    parity = load_json(os.path.join(VERIFICATION_DIR, "prediction_parity_report.json"))
    ids = [m["model_id"] for m in reg["models"]]
    assert len(ids) == 10
    assert "knn_regression" not in ids
    for m in reg["models"]:
        mid = m["model_id"]
        assert m["browser_compatible"] is True
        assert m["backend_fallback_required"] is False
        assert m["inference_method"] == "onnxruntime-web"
        assert parity["models"][mid]["parity_passed"] is True
        assert parity["models"][mid]["browser_parity_passed"] is True
