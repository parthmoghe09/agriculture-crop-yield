import os
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score
from sklearn.pipeline import Pipeline

from src.config import (
    METADATA_DIR,
    NUMERICAL_FEATURES,
    PLOTS_DIR,
    PYTHON_REF_DIR,
    RANDOM_STATE,
    SILHOUETTE_SAMPLE_SIZE,
    TARGET_COLUMN,
)
from src.data_loader import prepare_input_dataframe
from src.evaluation import evaluate_clustering
from src.preprocessing import build_standard_preprocessor
from src.utils import Timer, ensure_dir, save_json


def _find_elbow_k(k_values, inertias) -> int:
    """Identify the elbow point via maximum perpendicular distance to the chord."""
    ks = np.array(k_values, dtype=np.float64)
    ys = np.array(inertias, dtype=np.float64)
    p1 = np.array([ks[0], ys[0]])
    p2 = np.array([ks[-1], ys[-1]])
    line_vec = p2 - p1
    line_len = np.linalg.norm(line_vec)
    if line_len == 0:
        return int(k_values[0])
    dists = np.abs(np.cross(line_vec, np.column_stack([ks, ys]) - p1)) / line_len
    return int(k_values[int(np.argmax(dists))])


def train_and_evaluate_clustering(df_full: pd.DataFrame) -> dict:
    ref_dir = ensure_dir(os.path.join(PYTHON_REF_DIR, "clustering"))
    plot_dir = ensure_dir(os.path.join(PLOTS_DIR, "clustering"))
    ensure_dir(METADATA_DIR)

    # Exclude yield target and derived categories strictly
    X = prepare_input_dataframe(df_full)
    y_yield_posthoc = df_full[TARGET_COLUMN]

    preprocessor = build_standard_preprocessor(scale_numeric=True)
    X_scaled = preprocessor.fit_transform(X)

    k_range = list(range(2, 11))
    inertias = []
    silhouettes = []

    print("[Clustering] Evaluating KMeans for K in [2..10]...")
    for k in k_range:
        km = KMeans(n_clusters=k, n_init=10, random_state=RANDOM_STATE)
        labels_k = km.fit_predict(X_scaled)
        sil_k = float(
            silhouette_score(
                X_scaled, labels_k,
                sample_size=min(SILHOUETTE_SAMPLE_SIZE, len(X_scaled)),
                random_state=RANDOM_STATE,
            )
        )
        inertias.append(float(km.inertia_))
        silhouettes.append(sil_k)
        print(f"  K={k:2d} | Inertia={km.inertia_:12.2f} | Silhouette={sil_k:.4f}")

    best_k = _find_elbow_k(k_range, inertias)
    print(f"  -> Selected K={best_k} via Elbow Method (diminishing inertia returns)")

    kmeans_pipe = Pipeline([
        ("preprocessor", build_standard_preprocessor(scale_numeric=True)),
        ("clusterer", KMeans(n_clusters=best_k, n_init=10, random_state=RANDOM_STATE)),
    ])
    with Timer() as t_train:
        kmeans_pipe.fit(X)
    with Timer() as t_pred:
        labels = kmeans_pipe.predict(X)

    joblib.dump(kmeans_pipe, os.path.join(ref_dir, "kmeans.joblib"))

    X_trans = kmeans_pipe.named_steps["preprocessor"].transform(X)
    inertia_final = float(kmeans_pipe.named_steps["clusterer"].inertia_)
    metrics = evaluate_clustering(X_trans, labels, inertia_final)
    metrics["training_time_sec"] = round(t_train.elapsed, 4)
    metrics["inference_time_sec"] = round(t_pred.elapsed, 4)
    metrics["k_selection_sweep"] = [
        {"k": k, "inertia": round(iner, 2), "silhouette": round(sil, 4)}
        for k, iner, sil in zip(k_range, inertias, silhouettes)
    ]

    # Build cluster profiles (post-hoc yield summary for interpretation only)
    df_prof = df_full.copy()
    df_prof["Cluster"] = labels
    profiles = {}
    for cid in sorted(df_prof["Cluster"].unique()):
        sub = df_prof[df_prof["Cluster"] == cid]
        profiles[str(int(cid))] = {
            "cluster_id": int(cid),
            "population": int(len(sub)),
            "population_pct": round(float(len(sub) / len(df_prof) * 100), 2),
            "mean_features": {
                col: round(float(sub[col].mean()), 3) for col in NUMERICAL_FEATURES
            },
            "fertilizer_used_pct": round(float(sub["Fertilizer_Used"].mean() * 100), 2),
            "irrigation_used_pct": round(float(sub["Irrigation_Used"].mean() * 100), 2),
            "top_crop": str(sub["Crop"].mode().iloc[0]),
            "top_region": str(sub["Region"].mode().iloc[0]),
            "top_soil_type": str(sub["Soil_Type"].mode().iloc[0]),
            "posthoc_mean_yield": round(float(sub[TARGET_COLUMN].mean()), 4),
            "posthoc_std_yield": round(float(sub[TARGET_COLUMN].std()), 4),
        }

    cluster_profiles_doc = {
        "model_id": "kmeans",
        "selected_k": int(best_k),
        "selection_method": "Elbow Method (primary) supported by Silhouette Score",
        "inertia": metrics["inertia"],
        "silhouette_score": metrics["silhouette_score"],
        "clusters": profiles,
    }
    save_json(cluster_profiles_doc, os.path.join(METADATA_DIR, "cluster_profiles.json"))
    metrics["cluster_profiles_summary"] = profiles

    _generate_clustering_plots(k_range, inertias, silhouettes, best_k, X_trans, labels, df_prof, plot_dir)
    return metrics


def _generate_clustering_plots(k_range, inertias, silhouettes, best_k, X_trans, labels, df_prof, plot_dir):
    # 1. Elbow Plot
    plt.figure(figsize=(8, 5))
    plt.plot(k_range, inertias, marker="o", color="royalblue", linewidth=2)
    plt.axvline(best_k, color="crimson", linestyle="--", label=f"Selected K={best_k}")
    plt.title("Elbow Method: K vs. Inertia", fontweight="bold")
    plt.xlabel("Number of Clusters (K)")
    plt.ylabel("Inertia (Within-Cluster Sum of Squares)")
    plt.xticks(k_range)
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(plot_dir, "elbow_plot.png"), dpi=120)
    plt.close()

    # 2. Silhouette Score Plot
    plt.figure(figsize=(8, 5))
    plt.plot(k_range, silhouettes, marker="s", color="teal", linewidth=2)
    plt.axvline(best_k, color="crimson", linestyle="--", label=f"Selected K={best_k}")
    plt.title("Silhouette Score vs. Number of Clusters (K)", fontweight="bold")
    plt.xlabel("Number of Clusters (K)")
    plt.ylabel("Silhouette Score (10k Sample)")
    plt.xticks(k_range)
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(plot_dir, "silhouette_plot.png"), dpi=120)
    plt.close()

    # 3. 2D PCA Cluster Visualization (sampled 10,000 points for clarity)
    rng = np.random.default_rng(RANDOM_STATE)
    idx = rng.choice(len(X_trans), size=min(10000, len(X_trans)), replace=False)
    pca = PCA(n_components=2, random_state=RANDOM_STATE)
    X_pca = pca.fit_transform(X_trans[idx])
    var_exp = pca.explained_variance_ratio_ * 100

    plt.figure(figsize=(8, 6))
    sc = plt.scatter(X_pca[:, 0], X_pca[:, 1], c=labels[idx], cmap="Set2", alpha=0.5, s=10)
    plt.title(f"2D PCA Cluster Visualization (K={best_k}, Visualization Only)", fontweight="bold")
    plt.xlabel(f"PC1 ({var_exp[0]:.1f}% Variance)")
    plt.ylabel(f"PC2 ({var_exp[1]:.1f}% Variance)")
    plt.colorbar(sc, label="Cluster")
    plt.tight_layout()
    plt.savefig(os.path.join(plot_dir, "cluster_visualization.png"), dpi=120)
    plt.close()

    # 4. Cluster Population Distribution
    counts = df_prof["Cluster"].value_counts().sort_index()
    plt.figure(figsize=(8, 5))
    sns.barplot(x=counts.index, y=counts.values, palette="Set2")
    plt.title(f"Cluster Population Distribution (K={best_k})", fontweight="bold")
    plt.xlabel("Cluster ID")
    plt.ylabel("Number of Observations")
    for i, v in enumerate(counts.values):
        plt.text(i, v + len(df_prof) * 0.01, f"{v:,}", ha="center", fontweight="bold")
    plt.tight_layout()
    plt.savefig(os.path.join(plot_dir, "cluster_distribution.png"), dpi=120)
    plt.close()

    # 5. Basic Cluster Feature Profile Visualization
    prof_means = df_prof.groupby("Cluster")[NUMERICAL_FEATURES + ["Fertilizer_Used", "Irrigation_Used"]].mean()
    prof_norm = (prof_means - prof_means.min()) / (prof_means.max() - prof_means.min() + 1e-9)
    plt.figure(figsize=(10, 5))
    sns.heatmap(prof_norm, annot=prof_means.round(2), fmt="", cmap="YlGnBu", cbar_kws={"label": "Normalized Scale"})
    plt.title("Cluster Feature Profiles (Mean Values Annotated)", fontweight="bold")
    plt.xlabel("Feature")
    plt.ylabel("Cluster ID")
    plt.tight_layout()
    plt.savefig(os.path.join(plot_dir, "cluster_profiles.png"), dpi=120)
    plt.close()
