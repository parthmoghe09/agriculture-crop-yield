import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from src.config import METADATA_DIR, REPORTS_DIR
from src.data_loader import audit_dataset, get_train_test_splits, load_raw_dataset
from src.regression import train_and_evaluate_regression
from src.classification import train_and_evaluate_classification
from src.clustering import train_and_evaluate_clustering
from src.export_models import export_all_models
from src.utils import ensure_dir, save_json


def main():
    ensure_dir(METADATA_DIR)
    ensure_dir(REPORTS_DIR)

    print("=== Step 1: Loading & Auditing Dataset ===")
    df = load_raw_dataset()
    profile = audit_dataset(df)
    save_json(profile, os.path.join(METADATA_DIR, "dataset_metadata.json"))
    save_json(profile, os.path.join(REPORTS_DIR, "dataset_profile.json"))
    print(f"Dataset audited: {profile['rows']:,} rows x {profile['columns']} columns")

    print("\n=== Step 2: Splitting Data (80:20, Leakage-Free Thresholds) ===")
    X_train, X_test, y_train_reg, y_test_reg, y_train_cls, y_test_cls, thresholds = get_train_test_splits(
        df, save_metadata=True
    )
    print(f"Train: {len(X_train):,} | Test: {len(X_test):,} | Thresholds (p33, p67): {thresholds}")

    print("\n=== Step 3: Training & Evaluating 4 Regression Models ===")
    reg_results = train_and_evaluate_regression(X_train, X_test, y_train_reg, y_test_reg)

    print("\n=== Step 4: Training & Evaluating 6 Classification Models ===")
    cls_results = train_and_evaluate_classification(X_train, X_test, y_train_cls, y_test_cls)

    print("\n=== Step 5: Training & Evaluating K-Means Clustering ===")
    clu_results = train_and_evaluate_clustering(df)

    all_metrics = {
        "regression": reg_results,
        "classification": cls_results,
        "clustering": clu_results,
    }
    save_json(all_metrics, os.path.join(METADATA_DIR, "model_metrics.json"))

    print("\n=== Step 6: Exporting All 11 Models to ONNX ===")
    export_report = export_all_models()
    print("\nPipeline complete.")


if __name__ == "__main__":
    main()
