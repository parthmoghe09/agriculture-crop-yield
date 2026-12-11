# Frontend Integration Guide

1. Load `metadata/model_registry.json` to discover all 10 models (3 regression, 6 classification, 1 clustering), their `onnx_filename`, and `limitations`.
2. Validate user inputs against `metadata/feature_schema.json` before inference.
3. Load the corresponding `.onnx` file from `model_package/models/<outcome>/<file>.onnx` using `onnxruntime-web` and pass the 9 named tensors (`[N, 1]` shape).
4. All 10 retained models execute client-side in `onnxruntime-web` — no Python backend server or fallback API is required.
5. Display measured test-set metrics from `metadata/model_metrics.json` alongside predictions as model-level context (not per-prediction confidence). For `knn_classification`, note the documented 98% label parity against the Python reference.
