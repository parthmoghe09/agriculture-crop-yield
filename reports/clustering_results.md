# Clustering Results Report

- **Algorithm:** `sklearn.cluster.KMeans` (yield and yield categories excluded)
- **Selected K:** 6 (via Elbow Method, supported by Silhouette Score)
- **Inertia:** 4,581,265.77
- **Silhouette Score (10k sample):** 0.0894

| Cluster | Population | Mean Rainfall (mm) | Mean Temp (°C) | Fertilizer (%) | Irrigation (%) | Post-hoc Mean Yield |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Cluster 0 | 165,751 (16.58%) | 406.192 | 34.304 | 50.28% | 50.0% | 4.0722 |
| Cluster 1 | 165,774 (16.58%) | 693.714 | 20.722 | 49.81% | 50.19% | 5.2319 |
| Cluster 2 | 167,699 (16.77%) | 796.468 | 24.434 | 49.74% | 49.73% | 5.8153 |
| Cluster 3 | 166,897 (16.69%) | 785.093 | 34.319 | 50.13% | 49.87% | 5.9603 |
| Cluster 4 | 167,757 (16.78%) | 302.692 | 30.536 | 50.06% | 50.04% | 3.4753 |
| Cluster 5 | 166,122 (16.61%) | 314.71 | 20.684 | 49.94% | 49.86% | 3.3361 |
