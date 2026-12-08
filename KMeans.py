import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans, AgglomerativeClustering
from sklearn.metrics import silhouette_score
from scipy.cluster.hierarchy import linkage, dendrogram

# 1. Load Dataset
df = pd.read_csv("Mall_Customers.csv")
print(df.head())
print(df.isnull().sum())

# 2. Select Features and Scale
X = df[['Annual Income (k$)', 'Spending Score (1-100)']]
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# 3. Elbow Method
inertias = []

for k in range(1, 11):
    model = KMeans(n_clusters=k, random_state=42, n_init=10)
    model.fit(X_scaled)
    inertias.append(model.inertia_)

plt.plot(range(1, 11), inertias, marker='o')
plt.xlabel("Number of Clusters")
plt.ylabel("Inertia")
plt.title("Elbow Method")
plt.show()

# 4. K-Means Clustering
k = 5
kmeans = KMeans(n_clusters=k, random_state=42, n_init=10)
kmeans_labels = kmeans.fit_predict(X_scaled)

plt.scatter(X_scaled[:, 0], X_scaled[:, 1], c=kmeans_labels, cmap='viridis')
plt.scatter(kmeans.cluster_centers_[:, 0], kmeans.cluster_centers_[:, 1],
            color='red', marker='X', s=200, label='Centroids')
plt.xlabel("Annual Income")
plt.ylabel("Spending Score")
plt.title("K-Means Clustering")
plt.legend()
plt.show()

# 5. Hierarchical Clustering
hierarchical = AgglomerativeClustering(n_clusters=k, linkage='ward')
hierarchical_labels = hierarchical.fit_predict(X_scaled)

plt.scatter(X_scaled[:, 0], X_scaled[:, 1],
            c=hierarchical_labels, cmap='viridis')
plt.xlabel("Annual Income")
plt.ylabel("Spending Score")
plt.title("Hierarchical Clustering")
plt.show()

# 6. Dendrogram
linked = linkage(X_scaled, method='ward')
dendrogram(linked)
plt.title("Hierarchical Clustering Dendrogram")
plt.xlabel("Customers")
plt.ylabel("Distance")
plt.show()

# 7. Silhouette Scores
kmeans_sil = silhouette_score(X_scaled, kmeans_labels)
hierarchical_sil = silhouette_score(X_scaled, hierarchical_labels)

# Calculate Inertia
def calculate_inertia(X, labels):
    total = 0
    for i in np.unique(labels):
        points = X[labels == i]
        total += np.sum((points - points.mean(axis=0)) ** 2)
    return total

# 8. Compare Results
results = pd.DataFrame({
    "Algorithm": ["K-Means", "Agglomerative"],
    "Inertia": [
        kmeans.inertia_,
        calculate_inertia(X_scaled, hierarchical_labels)
    ],
    "Silhouette Score": [kmeans_sil, hierarchical_sil]
})

print(results)
