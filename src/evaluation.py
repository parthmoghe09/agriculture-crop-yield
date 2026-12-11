import numpy as np
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    precision_score,
    r2_score,
    recall_score,
    silhouette_score,
)

from src.config import CLASS_LABELS, RANDOM_STATE, SILHOUETTE_SAMPLE_SIZE


def evaluate_regression(y_true, y_pred) -> dict:
    y_true = np.asarray(y_true, dtype=np.float64)
    y_pred = np.asarray(y_pred, dtype=np.float64)

    mae = float(mean_absolute_error(y_true, y_pred))
    mse = float(mean_squared_error(y_true, y_pred))
    rmse = float(np.sqrt(mse))
    r2 = float(r2_score(y_true, y_pred))

    # Handle zero / near-zero / negative yield values safely for MAPE
    mask = np.abs(y_true) >= 0.5
    if mask.sum() > 0:
        mape_filtered = float(np.mean(np.abs((y_true[mask] - y_pred[mask]) / y_true[mask])) * 100.0)
    else:
        mape_filtered = None

    return {
        "mae": round(mae, 6),
        "mse": round(mse, 6),
        "rmse": round(rmse, 6),
        "r2": round(r2, 6),
        "mape_filtered_pct": round(mape_filtered, 4) if mape_filtered is not None else None,
        "mape_note": (
            "Raw MAPE is unsuitable for observations with zero/near-zero or negative yields "
            f"(231 negative yields exist in dataset). Reported MAPE is computed on |y_true| >= 0.5 "
            f"({int(mask.sum())}/{len(y_true)} samples)."
        ),
    }


def evaluate_classification(y_true, y_pred) -> dict:
    acc = float(accuracy_score(y_true, y_pred))
    macro_f1 = float(f1_score(y_true, y_pred, labels=CLASS_LABELS, average="macro", zero_division=0))
    weighted_f1 = float(f1_score(y_true, y_pred, labels=CLASS_LABELS, average="weighted", zero_division=0))

    prec_per_class = precision_score(y_true, y_pred, labels=CLASS_LABELS, average=None, zero_division=0)
    rec_per_class = recall_score(y_true, y_pred, labels=CLASS_LABELS, average=None, zero_division=0)
    f1_per_class = f1_score(y_true, y_pred, labels=CLASS_LABELS, average=None, zero_division=0)

    cm = confusion_matrix(y_true, y_pred, labels=CLASS_LABELS)
    report_str = classification_report(y_true, y_pred, labels=CLASS_LABELS, digits=4, zero_division=0)

    per_class = {}
    for idx, label in enumerate(CLASS_LABELS):
        per_class[label] = {
            "precision": round(float(prec_per_class[idx]), 6),
            "recall": round(float(rec_per_class[idx]), 6),
            "f1_score": round(float(f1_per_class[idx]), 6),
            "support": int((np.asarray(y_true) == label).sum()),
        }

    return {
        "accuracy": round(acc, 6),
        "macro_f1": round(macro_f1, 6),
        "weighted_f1": round(weighted_f1, 6),
        "class_order": CLASS_LABELS,
        "per_class": per_class,
        "confusion_matrix": cm.tolist(),
        "classification_report": report_str,
    }


def evaluate_clustering(X_transformed, labels, inertia: float) -> dict:
    n_samples = len(labels)
    sample_size = min(SILHOUETTE_SAMPLE_SIZE, n_samples)
    sil = float(
        silhouette_score(
            X_transformed,
            labels,
            sample_size=sample_size,
            random_state=RANDOM_STATE,
        )
    )
    unique, counts = np.unique(labels, return_counts=True)
    cluster_sizes = {int(k): int(v) for k, v in zip(unique, counts)}
    return {
        "n_clusters": int(len(unique)),
        "inertia": round(float(inertia), 4),
        "silhouette_score": round(sil, 6),
        "silhouette_sample_size": int(sample_size),
        "cluster_sizes": cluster_sizes,
    }
