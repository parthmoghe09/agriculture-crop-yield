import os
import joblib
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_validate, train_test_split
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

from src.config import (
    CLASS_LABELS,
    KNN_TRAIN_SUBSAMPLE,
    PLOTS_DIR,
    PYTHON_REF_DIR,
    RANDOM_STATE,
    SVM_TRAIN_SUBSAMPLE,
)
from src.evaluation import evaluate_classification
from src.preprocessing import build_standard_preprocessor
from src.utils import Timer, ensure_dir


def train_and_evaluate_classification(X_train, X_test, y_train, y_test) -> dict:
    ref_dir = ensure_dir(os.path.join(PYTHON_REF_DIR, "classification"))
    plot_dir = ensure_dir(os.path.join(PLOTS_DIR, "classification"))

    results = {}
    predictions = {}
    skf = StratifiedKFold(n_splits=3, shuffle=True, random_state=RANDOM_STATE)

    # 1. Logistic Regression (Without PCA) - Full 800k training set
    print("[Classification 1/6] Training Logistic Regression (without PCA)...")
    lr_pipe = Pipeline([
        ("preprocessor", build_standard_preprocessor(scale_numeric=True)),
        ("classifier", LogisticRegression(max_iter=1000, random_state=RANDOM_STATE)),
    ])
    with Timer() as t_train:
        lr_pipe.fit(X_train, y_train)
    with Timer() as t_pred:
        y_pred_lr = lr_pipe.predict(X_test)

    joblib.dump(lr_pipe, os.path.join(ref_dir, "logistic_regression.joblib"))
    m_lr = evaluate_classification(y_test, y_pred_lr)
    m_lr["training_time_sec"] = round(t_train.elapsed, 4)
    m_lr["inference_time_sec"] = round(t_pred.elapsed, 4)
    m_lr["train_samples_used"] = int(len(X_train))
    results["logistic_regression"] = m_lr
    predictions["logistic_regression"] = y_pred_lr
    print(f"  -> Acc={m_lr['accuracy']:.4f}, Macro-F1={m_lr['macro_f1']:.4f}")

    # 2. Logistic Regression (With PCA retaining 95% variance) - Full 800k training set
    print("[Classification 2/6] Training Logistic Regression (with PCA, 95% variance)...")
    lr_pca_pipe = Pipeline([
        ("preprocessor", build_standard_preprocessor(scale_numeric=True)),
        ("pca_scaler", StandardScaler()),
        ("pca", PCA(n_components=0.95, random_state=RANDOM_STATE)),
        ("classifier", LogisticRegression(max_iter=1000, random_state=RANDOM_STATE)),
    ])
    with Timer() as t_train:
        lr_pca_pipe.fit(X_train, y_train)
    with Timer() as t_pred:
        y_pred_lr_pca = lr_pca_pipe.predict(X_test)

    joblib.dump(lr_pca_pipe, os.path.join(ref_dir, "logistic_regression_pca.joblib"))
    m_lr_pca = evaluate_classification(y_test, y_pred_lr_pca)
    m_lr_pca["pca_n_components"] = int(lr_pca_pipe.named_steps["pca"].n_components_)
    m_lr_pca["pca_explained_variance_ratio"] = round(
        float(lr_pca_pipe.named_steps["pca"].explained_variance_ratio_.sum()), 6
    )
    m_lr_pca["training_time_sec"] = round(t_train.elapsed, 4)
    m_lr_pca["inference_time_sec"] = round(t_pred.elapsed, 4)
    m_lr_pca["train_samples_used"] = int(len(X_train))
    results["logistic_regression_pca"] = m_lr_pca
    predictions["logistic_regression_pca"] = y_pred_lr_pca
    print(f"  -> PCA components={m_lr_pca['pca_n_components']}, Acc={m_lr_pca['accuracy']:.4f}, Macro-F1={m_lr_pca['macro_f1']:.4f}")

    # 3. KNN Classification (Stratified 25k subsample for O(N^2) feasibility)
    print(f"[Classification 3/6] Tuning KNN Classification (subsample={KNN_TRAIN_SUBSAMPLE:,})...")
    X_knn_sub, _, y_knn_sub, _ = train_test_split(
        X_train, y_train, train_size=min(KNN_TRAIN_SUBSAMPLE, len(X_train)),
        random_state=RANDOM_STATE, stratify=y_train
    )
    knn_cv = []
    for k in [5, 11, 15, 21]:
        for w in ["uniform", "distance"]:
            pipe_k = Pipeline([
                ("preprocessor", build_standard_preprocessor(scale_numeric=True)),
                ("classifier", KNeighborsClassifier(n_neighbors=k, weights=w, n_jobs=-1)),
            ])
            cv_res = cross_validate(pipe_k, X_knn_sub, y_knn_sub, cv=skf, scoring="f1_macro", n_jobs=-1)
            knn_cv.append({"n_neighbors": k, "weights": w, "cv_macro_f1": float(cv_res["test_score"].mean())})
    best_knn = max(knn_cv, key=lambda x: x["cv_macro_f1"])
    print(f"  -> Selected KNN K={best_knn['n_neighbors']}, weights={best_knn['weights']}")

    knn_pipe = Pipeline([
        ("preprocessor", build_standard_preprocessor(scale_numeric=True)),
        ("classifier", KNeighborsClassifier(
            n_neighbors=best_knn["n_neighbors"], weights=best_knn["weights"], n_jobs=-1
        )),
    ])
    with Timer() as t_train:
        knn_pipe.fit(X_knn_sub, y_knn_sub)
    with Timer() as t_pred:
        y_pred_knn = knn_pipe.predict(X_test)

    joblib.dump(knn_pipe, os.path.join(ref_dir, "knn_classification.joblib"))
    m_knn = evaluate_classification(y_test, y_pred_knn)
    m_knn["selected_params"] = {"n_neighbors": best_knn["n_neighbors"], "weights": best_knn["weights"]}
    m_knn["cv_results"] = knn_cv
    m_knn["training_time_sec"] = round(t_train.elapsed, 4)
    m_knn["inference_time_sec"] = round(t_pred.elapsed, 4)
    m_knn["train_samples_used"] = int(len(X_knn_sub))
    m_knn["subsample_note"] = (
        f"Trained on reproducible stratified {len(X_knn_sub):,}-sample subset (random_state={RANDOM_STATE}) "
        "for computational feasibility; evaluated on full 200,000-row test set."
    )
    results["knn_classification"] = m_knn
    predictions["knn_classification"] = y_pred_knn
    print(f"  -> Test Acc={m_knn['accuracy']:.4f}, Macro-F1={m_knn['macro_f1']:.4f}")

    # 4. SVM Classification (RBF kernel, stratified 15k subsample)
    print(f"[Classification 4/6] Tuning SVM Classification (RBF, subsample={SVM_TRAIN_SUBSAMPLE:,})...")
    X_svm_sub, _, y_svm_sub, _ = train_test_split(
        X_train, y_train, train_size=min(SVM_TRAIN_SUBSAMPLE, len(X_train)),
        random_state=RANDOM_STATE, stratify=y_train
    )
    svm_cv = []
    for C in [0.5, 1.0, 5.0]:
        for gamma in ["scale", "auto"]:
            pipe_s = Pipeline([
                ("preprocessor", build_standard_preprocessor(scale_numeric=True)),
                ("classifier", SVC(kernel="rbf", C=C, gamma=gamma, random_state=RANDOM_STATE)),
            ])
            cv_res = cross_validate(pipe_s, X_svm_sub, y_svm_sub, cv=skf, scoring="f1_macro", n_jobs=-1)
            svm_cv.append({"C": C, "gamma": gamma, "cv_macro_f1": float(cv_res["test_score"].mean())})
    best_svm = max(svm_cv, key=lambda x: x["cv_macro_f1"])
    print(f"  -> Selected SVC C={best_svm['C']}, gamma={best_svm['gamma']}")

    svm_pipe = Pipeline([
        ("preprocessor", build_standard_preprocessor(scale_numeric=True)),
        ("classifier", SVC(
            kernel="rbf", C=best_svm["C"], gamma=best_svm["gamma"],
            probability=True, random_state=RANDOM_STATE
        )),
    ])
    with Timer() as t_train:
        svm_pipe.fit(X_svm_sub, y_svm_sub)
    with Timer() as t_pred:
        y_pred_svm = svm_pipe.predict(X_test)

    joblib.dump(svm_pipe, os.path.join(ref_dir, "svm_classification.joblib"))
    m_svm = evaluate_classification(y_test, y_pred_svm)
    m_svm["selected_params"] = {"kernel": "rbf", "C": best_svm["C"], "gamma": best_svm["gamma"], "probability": True}
    m_svm["cv_results"] = svm_cv
    m_svm["training_time_sec"] = round(t_train.elapsed, 4)
    m_svm["inference_time_sec"] = round(t_pred.elapsed, 4)
    m_svm["train_samples_used"] = int(len(X_svm_sub))
    m_svm["subsample_note"] = (
        f"Trained on reproducible stratified {len(X_svm_sub):,}-sample subset (random_state={RANDOM_STATE}) "
        "due to O(N^2)-O(N^3) kernel complexity; evaluated on full 200,000-row test set."
    )
    results["svm_classification"] = m_svm
    predictions["svm_classification"] = y_pred_svm
    print(f"  -> Test Acc={m_svm['accuracy']:.4f}, Macro-F1={m_svm['macro_f1']:.4f}")

    # 5. Gaussian Naive Bayes - Full 800k training set
    print("[Classification 5/6] Training Gaussian Naive Bayes...")
    gnb_pipe = Pipeline([
        ("preprocessor", build_standard_preprocessor(scale_numeric=True)),
        ("classifier", GaussianNB()),
    ])
    with Timer() as t_train:
        gnb_pipe.fit(X_train, y_train)
    with Timer() as t_pred:
        y_pred_gnb = gnb_pipe.predict(X_test)

    joblib.dump(gnb_pipe, os.path.join(ref_dir, "gaussian_nb.joblib"))
    m_gnb = evaluate_classification(y_test, y_pred_gnb)
    m_gnb["training_time_sec"] = round(t_train.elapsed, 4)
    m_gnb["inference_time_sec"] = round(t_pred.elapsed, 4)
    m_gnb["train_samples_used"] = int(len(X_train))
    results["gaussian_nb"] = m_gnb
    predictions["gaussian_nb"] = y_pred_gnb
    print(f"  -> Acc={m_gnb['accuracy']:.4f}, Macro-F1={m_gnb['macro_f1']:.4f}")

    # 6. Decision Tree Classification - CV on 100k stratified subset, final fit on full 800k
    print("[Classification 6/6] Tuning Decision Tree Classification...")
    X_dt_cv, _, y_dt_cv, _ = train_test_split(
        X_train, y_train, train_size=min(100000, len(X_train)),
        random_state=RANDOM_STATE, stratify=y_train
    )
    dt_cv = []
    for depth in [6, 10, 15, None]:
        for min_split in [2, 20]:
            for min_leaf in [1, 10]:
                pipe_dt = Pipeline([
                    ("preprocessor", build_standard_preprocessor(scale_numeric=False)),
                    ("classifier", DecisionTreeClassifier(
                        max_depth=depth, min_samples_split=min_split,
                        min_samples_leaf=min_leaf, random_state=RANDOM_STATE
                    )),
                ])
                cv_res = cross_validate(pipe_dt, X_dt_cv, y_dt_cv, cv=skf, scoring="f1_macro", n_jobs=-1)
                dt_cv.append({
                    "max_depth": depth, "min_samples_split": min_split, "min_samples_leaf": min_leaf,
                    "cv_macro_f1": float(cv_res["test_score"].mean())
                })
    best_dt = max(dt_cv, key=lambda x: x["cv_macro_f1"])
    print(f"  -> Selected DT max_depth={best_dt['max_depth']}, split={best_dt['min_samples_split']}, leaf={best_dt['min_samples_leaf']}")

    dt_pipe = Pipeline([
        ("preprocessor", build_standard_preprocessor(scale_numeric=False)),
        ("classifier", DecisionTreeClassifier(
            max_depth=best_dt["max_depth"],
            min_samples_split=best_dt["min_samples_split"],
            min_samples_leaf=best_dt["min_samples_leaf"],
            random_state=RANDOM_STATE,
        )),
    ])
    with Timer() as t_train:
        dt_pipe.fit(X_train, y_train)
    with Timer() as t_pred:
        y_pred_dt = dt_pipe.predict(X_test)

    joblib.dump(dt_pipe, os.path.join(ref_dir, "decision_tree.joblib"))
    m_dt = evaluate_classification(y_test, y_pred_dt)
    m_dt["selected_params"] = {
        "max_depth": best_dt["max_depth"],
        "min_samples_split": best_dt["min_samples_split"],
        "min_samples_leaf": best_dt["min_samples_leaf"],
    }
    m_dt["cv_results"] = dt_cv
    m_dt["training_time_sec"] = round(t_train.elapsed, 4)
    m_dt["inference_time_sec"] = round(t_pred.elapsed, 4)
    m_dt["train_samples_used"] = int(len(X_train))
    results["decision_tree"] = m_dt
    predictions["decision_tree"] = y_pred_dt
    print(f"  -> Test Acc={m_dt['accuracy']:.4f}, Macro-F1={m_dt['macro_f1']:.4f}")

    _generate_classification_plots(results, plot_dir)
    return results


def _generate_classification_plots(results, plot_dir):
    names = {
        "logistic_regression": "Logistic Reg (No PCA)",
        "logistic_regression_pca": "Logistic Reg (PCA 95%)",
        "knn_classification": "KNN Classifier",
        "svm_classification": "SVM (RBF)",
        "gaussian_nb": "Gaussian NB",
        "decision_tree": "Decision Tree",
    }

    # 1. Confusion matrices (2x3 grid)
    fig, axes = plt.subplots(2, 3, figsize=(16, 10))
    axes = axes.flatten()
    for i, (key, title) in enumerate(names.items()):
        cm = np.array(results[key]["confusion_matrix"])
        sns.heatmap(
            cm, annot=True, fmt="d", cmap="Blues",
            xticklabels=CLASS_LABELS, yticklabels=CLASS_LABELS, ax=axes[i]
        )
        axes[i].set_title(f"{title}\n(Acc={results[key]['accuracy']:.3f})", fontweight="bold")
        axes[i].set_xlabel("Predicted")
        axes[i].set_ylabel("Actual")
    plt.tight_layout()
    plt.savefig(os.path.join(plot_dir, "confusion_matrices.png"), dpi=120)
    plt.close()

    # 2. Performance comparison bar chart
    keys = list(names.keys())
    labels = [names[k] for k in keys]
    accs = [results[k]["accuracy"] for k in keys]
    macro_f1s = [results[k]["macro_f1"] for k in keys]
    weighted_f1s = [results[k]["weighted_f1"] for k in keys]

    x = np.arange(len(keys))
    w = 0.25
    plt.figure(figsize=(12, 5.5))
    plt.bar(x - w, accs, w, label="Accuracy", color="steelblue")
    plt.bar(x, macro_f1s, w, label="Macro F1", color="teal")
    plt.bar(x + w, weighted_f1s, w, label="Weighted F1", color="coral")
    plt.xticks(x, labels, rotation=20, ha="right")
    plt.ylabel("Score")
    plt.ylim(0, 1.05)
    plt.title("Classification Performance Comparison Across All 6 Models", fontweight="bold")
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(plot_dir, "classification_comparison.png"), dpi=120)
    plt.close()
