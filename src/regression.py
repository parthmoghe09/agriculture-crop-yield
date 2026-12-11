import os
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import KFold, cross_validate, train_test_split
from sklearn.neighbors import KNeighborsRegressor
from sklearn.pipeline import Pipeline
from sklearn.svm import SVR

from src.config import (
    KNN_TRAIN_SUBSAMPLE,
    PLOTS_DIR,
    PYTHON_REF_DIR,
    RANDOM_STATE,
    SVM_TRAIN_SUBSAMPLE,
)
from src.evaluation import evaluate_regression
from src.preprocessing import build_polynomial_preprocessor, build_standard_preprocessor
from src.utils import Timer, ensure_dir


def train_and_evaluate_regression(X_train, X_test, y_train, y_test) -> dict:
    ref_dir = ensure_dir(os.path.join(PYTHON_REF_DIR, "regression"))
    plot_dir = ensure_dir(os.path.join(PLOTS_DIR, "regression"))

    results = {}
    predictions = {}
    kf = KFold(n_splits=3, shuffle=True, random_state=RANDOM_STATE)

    # 1. Linear Regression (Full 800k training data)
    print("[Regression 1/4] Training Linear Regression...")
    lin_pipe = Pipeline([
        ("preprocessor", build_standard_preprocessor(scale_numeric=True)),
        ("regressor", LinearRegression()),
    ])
    with Timer() as t_train:
        lin_pipe.fit(X_train, y_train)
    with Timer() as t_pred:
        y_pred_lin = lin_pipe.predict(X_test)

    joblib.dump(lin_pipe, os.path.join(ref_dir, "linear_regression.joblib"))
    metrics_lin = evaluate_regression(y_test, y_pred_lin)
    metrics_lin["training_time_sec"] = round(t_train.elapsed, 4)
    metrics_lin["inference_time_sec"] = round(t_pred.elapsed, 4)
    metrics_lin["train_samples_used"] = int(len(X_train))
    results["linear_regression"] = metrics_lin
    predictions["linear_regression"] = y_pred_lin
    print(f"  -> RMSE={metrics_lin['rmse']:.4f}, R2={metrics_lin['r2']:.4f}")

    # 2. Polynomial Regression (Compare degrees 1, 2, 3, 4 on training CV)
    print("[Regression 2/4] Tuning Polynomial Regression (degrees 1-4)...")
    poly_cv_records = []
    # Use a 100k stratified/random CV subset for fast degree CV if needed, or full 800k (LinearRegression is fast!)
    X_cv_poly, _, y_cv_poly, _ = train_test_split(
        X_train, y_train, train_size=min(100000, len(X_train)), random_state=RANDOM_STATE
    )
    for deg in [1, 2, 3, 4]:
        pipe_d = Pipeline([
            ("preprocessor", build_polynomial_preprocessor(degree=deg)),
            ("regressor", LinearRegression()),
        ])
        cv_res = cross_validate(
            pipe_d, X_cv_poly, y_cv_poly, cv=kf,
            scoring=("neg_root_mean_squared_error", "neg_mean_absolute_error", "r2"),
            n_jobs=-1,
        )
        poly_cv_records.append({
            "degree": deg,
            "cv_rmse": float(-cv_res["test_neg_root_mean_squared_error"].mean()),
            "cv_mae": float(-cv_res["test_neg_mean_absolute_error"].mean()),
            "cv_r2": float(cv_res["test_r2"].mean()),
        })
    best_poly = min(poly_cv_records, key=lambda x: x["cv_rmse"])
    best_deg = best_poly["degree"]
    print(f"  -> Selected Polynomial degree={best_deg} (CV RMSE={best_poly['cv_rmse']:.4f})")

    poly_pipe = Pipeline([
        ("preprocessor", build_polynomial_preprocessor(degree=best_deg)),
        ("regressor", LinearRegression()),
    ])
    with Timer() as t_train:
        poly_pipe.fit(X_train, y_train)
    with Timer() as t_pred:
        y_pred_poly = poly_pipe.predict(X_test)

    joblib.dump(poly_pipe, os.path.join(ref_dir, "polynomial_regression.joblib"))
    metrics_poly = evaluate_regression(y_test, y_pred_poly)
    metrics_poly["selected_degree"] = best_deg
    metrics_poly["cv_results"] = poly_cv_records
    metrics_poly["training_time_sec"] = round(t_train.elapsed, 4)
    metrics_poly["inference_time_sec"] = round(t_pred.elapsed, 4)
    metrics_poly["train_samples_used"] = int(len(X_train))
    results["polynomial_regression"] = metrics_poly
    predictions["polynomial_regression"] = y_pred_poly
    print(f"  -> Test RMSE={metrics_poly['rmse']:.4f}, R2={metrics_poly['r2']:.4f}")

    # 3. Support Vector Regression (RBF kernel, reproducible 15k training subsample)
    print(f"[Regression 3/3] Tuning SVR (RBF kernel, subsample={SVM_TRAIN_SUBSAMPLE:,})...")
    X_svr_sub, _, y_svr_sub, _ = train_test_split(
        X_train, y_train, train_size=min(SVM_TRAIN_SUBSAMPLE, len(X_train)), random_state=RANDOM_STATE
    )
    svr_cv_records = []
    for C in [1.0, 10.0]:
        for eps in [0.1, 0.2]:
            for gamma in ["scale", "auto"]:
                pipe_s = Pipeline([
                    ("preprocessor", build_standard_preprocessor(scale_numeric=True)),
                    ("regressor", SVR(kernel="rbf", C=C, epsilon=eps, gamma=gamma)),
                ])
                cv_res = cross_validate(
                    pipe_s, X_svr_sub, y_svr_sub, cv=kf,
                    scoring=("neg_root_mean_squared_error", "r2"), n_jobs=-1
                )
                svr_cv_records.append({
                    "C": C, "epsilon": eps, "gamma": gamma,
                    "cv_rmse": float(-cv_res["test_neg_root_mean_squared_error"].mean()),
                    "cv_r2": float(cv_res["test_r2"].mean()),
                })
    best_svr = min(svr_cv_records, key=lambda x: x["cv_rmse"])
    print(f"  -> Selected SVR C={best_svr['C']}, eps={best_svr['epsilon']}, gamma={best_svr['gamma']}")

    svr_pipe = Pipeline([
        ("preprocessor", build_standard_preprocessor(scale_numeric=True)),
        ("regressor", SVR(
            kernel="rbf", C=best_svr["C"], epsilon=best_svr["epsilon"], gamma=best_svr["gamma"]
        )),
    ])
    with Timer() as t_train:
        svr_pipe.fit(X_svr_sub, y_svr_sub)
    with Timer() as t_pred:
        y_pred_svr = svr_pipe.predict(X_test)

    joblib.dump(svr_pipe, os.path.join(ref_dir, "svr.joblib"))
    metrics_svr = evaluate_regression(y_test, y_pred_svr)
    metrics_svr["selected_params"] = {
        "kernel": "rbf", "C": best_svr["C"], "epsilon": best_svr["epsilon"], "gamma": best_svr["gamma"]
    }
    metrics_svr["cv_results"] = svr_cv_records
    metrics_svr["training_time_sec"] = round(t_train.elapsed, 4)
    metrics_svr["inference_time_sec"] = round(t_pred.elapsed, 4)
    metrics_svr["train_samples_used"] = int(len(X_svr_sub))
    metrics_svr["subsample_note"] = (
        f"Trained on reproducible {len(X_svr_sub):,}-sample subset (random_state={RANDOM_STATE}) "
        "due to O(N^2)-O(N^3) RBF kernel complexity; evaluated on full 200,000-row test set."
    )
    results["svr"] = metrics_svr
    predictions["svr"] = y_pred_svr
    print(f"  -> Test RMSE={metrics_svr['rmse']:.4f}, R2={metrics_svr['r2']:.4f}")

    # Generate required regression visualizations
    _generate_regression_plots(y_test, predictions, results, plot_dir)

    return results


def _generate_regression_plots(y_test, predictions, results, plot_dir):
    # Sample 5,000 points for scatter plot readability
    rng = np.random.default_rng(RANDOM_STATE)
    idx = rng.choice(len(y_test), size=min(5000, len(y_test)), replace=False)
    y_true_s = np.asarray(y_test)[idx]

    model_names = {
        "linear_regression": "Linear Regression",
        "polynomial_regression": "Polynomial Regression",
        "svr": "SVR (RBF)",
    }

    # 1. Actual vs Predicted scatter plots (combined 2x2)
    fig, axes = plt.subplots(2, 2, figsize=(12, 10))
    axes = axes.flatten()
    for i, (key, title) in enumerate(model_names.items()):
        y_p_s = np.asarray(predictions[key])[idx]
        axes[i].scatter(y_true_s, y_p_s, alpha=0.25, s=10, color="steelblue")
        lims = [min(y_true_s.min(), y_p_s.min()), max(y_true_s.max(), y_p_s.max())]
        axes[i].plot(lims, lims, "r--", linewidth=1.5, label="Ideal (y = x)")
        axes[i].set_title(f"{title}: Actual vs. Predicted", fontweight="bold")
        axes[i].set_xlabel("Actual Yield (tons/hectare)")
        axes[i].set_ylabel("Predicted Yield (tons/hectare)")
        axes[i].legend()
    plt.tight_layout()
    plt.savefig(os.path.join(plot_dir, "actual_vs_predicted_regression.png"), dpi=120)
    plt.close()

    # 2. Residual plots (combined 2x2)
    fig, axes = plt.subplots(2, 2, figsize=(12, 10))
    axes = axes.flatten()
    for i, (key, title) in enumerate(model_names.items()):
        y_p_s = np.asarray(predictions[key])[idx]
        res_s = y_true_s - y_p_s
        axes[i].scatter(y_p_s, res_s, alpha=0.25, s=10, color="darkorange")
        axes[i].axhline(0, color="crimson", linestyle="--", linewidth=1.5)
        axes[i].set_title(f"{title}: Residuals vs. Predicted", fontweight="bold")
        axes[i].set_xlabel("Predicted Yield (tons/hectare)")
        axes[i].set_ylabel("Residual (Actual - Predicted)")
    plt.tight_layout()
    plt.savefig(os.path.join(plot_dir, "residuals_regression.png"), dpi=120)
    plt.close()

    # 3. Model Performance Comparison Chart
    keys = list(model_names.keys())
    labels = [model_names[k] for k in keys]
    rmses = [results[k]["rmse"] for k in keys]
    maes = [results[k]["mae"] for k in keys]
    r2s = [results[k]["r2"] for k in keys]

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    x = np.arange(len(keys))
    w = 0.35
    axes[0].bar(x - w / 2, maes, w, label="MAE", color="teal")
    axes[0].bar(x + w / 2, rmses, w, label="RMSE", color="coral")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(labels, rotation=15, ha="right")
    axes[0].set_ylabel("Error (tons/hectare)")
    axes[0].set_title("Regression Error Comparison (MAE & RMSE)", fontweight="bold")
    axes[0].legend()

    axes[1].bar(labels, r2s, color="royalblue", width=0.5)
    axes[1].set_ylabel("R² Score")
    axes[1].set_title("Regression R² Comparison", fontweight="bold")
    axes[1].tick_params(axis="x", rotation=15)
    for i, v in enumerate(r2s):
        axes[1].text(i, v + 0.01, f"{v:.4f}", ha="center", fontweight="bold")
    axes[1].set_ylim(0, max(r2s) * 1.15)
    plt.tight_layout()
    plt.savefig(os.path.join(plot_dir, "regression_comparison.png"), dpi=120)
    plt.close()
