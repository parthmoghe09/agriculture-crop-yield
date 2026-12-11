import os

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RAW_DATA_PATH = os.path.join(BASE_DIR, "data", "raw", "agriculture_crop_yield.csv")
PROCESSED_DATA_DIR = os.path.join(BASE_DIR, "data", "processed")

MODEL_PACKAGE_DIR = os.path.join(BASE_DIR, "model_package")
ONNX_MODELS_DIR = os.path.join(MODEL_PACKAGE_DIR, "models")
PYTHON_REF_DIR = os.path.join(MODEL_PACKAGE_DIR, "python_reference")
METADATA_DIR = os.path.join(MODEL_PACKAGE_DIR, "metadata")
EXAMPLES_DIR = os.path.join(MODEL_PACKAGE_DIR, "examples")
INTEGRATION_DIR = os.path.join(MODEL_PACKAGE_DIR, "integration")
VERIFICATION_DIR = os.path.join(MODEL_PACKAGE_DIR, "verification")

REPORTS_DIR = os.path.join(BASE_DIR, "reports")
PLOTS_DIR = os.path.join(BASE_DIR, "plots")

RANDOM_STATE = 42
TEST_SIZE = 0.20

TARGET_COLUMN = "Yield_tons_per_hectare"
CLASS_LABELS = ["Low", "Medium", "High"]

NUMERICAL_FEATURES = [
    "Rainfall_mm",
    "Temperature_Celsius",
    "Days_to_Harvest",
]

BOOLEAN_FEATURES = [
    "Fertilizer_Used",
    "Irrigation_Used",
]

CATEGORICAL_FEATURES = [
    "Region",
    "Soil_Type",
    "Crop",
    "Weather_Condition",
]

ALL_INPUT_FEATURES = NUMERICAL_FEATURES + BOOLEAN_FEATURES + CATEGORICAL_FEATURES

# Explicit, reproducible subsample sizes for O(N^2)/O(N^3) algorithms on the 1M-row dataset
# All models are still evaluated on the full 200,000-row untouched test set.
KNN_TRAIN_SUBSAMPLE = 25000
SVM_TRAIN_SUBSAMPLE = 15000
SILHOUETTE_SAMPLE_SIZE = 10000
