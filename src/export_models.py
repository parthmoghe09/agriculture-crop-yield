import os
import joblib
import numpy as np
import onnx
import onnxruntime as ort
from skl2onnx import convert_sklearn
from skl2onnx.common.data_types import FloatTensorType, StringTensorType

from src.config import (
    BOOLEAN_FEATURES,
    CATEGORICAL_FEATURES,
    NUMERICAL_FEATURES,
    ONNX_MODELS_DIR,
    PYTHON_REF_DIR,
    VERIFICATION_DIR,
)
from src.utils import ensure_dir, save_json

MODEL_SPECS = [
    ("linear_regression", "regression", "linear_regression.joblib", "linear_regression.onnx"),
    ("polynomial_regression", "regression", "polynomial_regression.joblib", "polynomial_regression.onnx"),
    ("svr", "regression", "svr.joblib", "svr.onnx"),
    ("logistic_regression", "classification", "logistic_regression.joblib", "logistic_regression.onnx"),
    ("logistic_regression_pca", "classification", "logistic_regression_pca.joblib", "logistic_regression_pca.onnx"),
    ("knn_classification", "classification", "knn_classification.joblib", "knn_classification.onnx"),
    ("svm_classification", "classification", "svm_classification.joblib", "svm_classification.onnx"),
    ("gaussian_nb", "classification", "gaussian_nb.joblib", "gaussian_nb.onnx"),
    ("decision_tree", "classification", "decision_tree.joblib", "decision_tree.onnx"),
    ("kmeans", "clustering", "kmeans.joblib", "kmeans.onnx"),
]


def get_initial_types():
    types = []
    for col in NUMERICAL_FEATURES + BOOLEAN_FEATURES:
        types.append((col, FloatTensorType([None, 1])))
    for col in CATEGORICAL_FEATURES:
        types.append((col, StringTensorType([None, 1])))
    return types


def dataframe_to_onnx_feed(df) -> dict:
    feed = {}
    for col in NUMERICAL_FEATURES + BOOLEAN_FEATURES:
        feed[col] = df[col].to_numpy(dtype=np.float32).reshape(-1, 1)
    for col in CATEGORICAL_FEATURES:
        feed[col] = df[col].astype(str).to_numpy().reshape(-1, 1)
    return feed


def _unwrap_cat_imputer_for_onnx(pipe):
    """
    skl2onnx does not support SimpleImputer(missing_values=nan) on StringTensorType.
    If the fitted ColumnTransformer has a cat Pipeline with SimpleImputer + OneHotEncoder,
    unwrap it to OneHotEncoder directly (mathematically identical for non-null strings).
    """
    import copy
    from sklearn.pipeline import Pipeline as SkPipeline
    pipe_copy = copy.deepcopy(pipe)
    ct = pipe_copy.named_steps.get("preprocessor")
    if ct is not None and "cat" in ct.named_transformers_:
        cat_t = ct.named_transformers_["cat"]
        if isinstance(cat_t, SkPipeline) and "onehot" in cat_t.named_steps:
            onehot = cat_t.named_steps["onehot"]
            new_transformers_ = []
            for name, trans, cols in ct.transformers_:
                if name == "cat":
                    new_transformers_.append(("cat", onehot, cols))
                else:
                    new_transformers_.append((name, trans, cols))
            ct.transformers_ = new_transformers_
    return pipe_copy


def export_all_models() -> dict:
    initial_types = get_initial_types()
    report = {"opset": 15, "models": {}}

    for model_id, outcome, joblib_name, onnx_name in MODEL_SPECS:
        ref_path = os.path.join(PYTHON_REF_DIR, outcome, joblib_name)
        onnx_dir = ensure_dir(os.path.join(ONNX_MODELS_DIR, outcome))
        onnx_path = os.path.join(onnx_dir, onnx_name)

        entry = {
            "model_id": model_id,
            "outcome": outcome,
            "python_reference": os.path.relpath(ref_path, start=os.path.dirname(VERIFICATION_DIR)),
            "onnx_path": os.path.relpath(onnx_path, start=os.path.dirname(VERIFICATION_DIR)),
            "converted": False,
            "ort_load_verified": False,
            "error": None,
            "inputs": [],
            "outputs": [],
            "file_size_bytes": None,
        }

        try:
            pipe = joblib.load(ref_path)
            pipe_for_onnx = _unwrap_cat_imputer_for_onnx(pipe)
            options = None
            if outcome == "classification":
                clf = pipe_for_onnx.named_steps["classifier"]
                options = {type(clf): {"zipmap": False}}

            onnx_model = convert_sklearn(
                pipe_for_onnx,
                initial_types=initial_types,
                target_opset=15,
                options=options,
            )
            onnx.checker.check_model(onnx_model)
            with open(onnx_path, "wb") as f:
                f.write(onnx_model.SerializeToString())

            sess = ort.InferenceSession(onnx_path, providers=["CPUExecutionProvider"])
            entry["converted"] = True
            entry["ort_load_verified"] = True
            entry["file_size_bytes"] = int(os.path.getsize(onnx_path))
            entry["inputs"] = [{"name": i.name, "type": i.type, "shape": i.shape} for i in sess.get_inputs()]
            entry["outputs"] = [{"name": o.name, "type": o.type, "shape": o.shape} for o in sess.get_outputs()]
            print(f"[ONNX OK]   {model_id:25s} -> {onnx_name} ({entry['file_size_bytes']:,} bytes)")
        except Exception as exc:
            # Ensure no partial/placeholder ONNX file remains on failure
            if os.path.exists(onnx_path):
                os.remove(onnx_path)
            entry["error"] = f"{type(exc).__name__}: {exc}"
            print(f"[ONNX FAIL] {model_id:25s} -> {entry['error']}")

        report["models"][model_id] = entry

    ensure_dir(VERIFICATION_DIR)
    save_json(report, os.path.join(VERIFICATION_DIR, "onnx_conversion_report.json"))
    return report
