
import matplotlib.pyplot as plt
from sklearn.datasets import load_wine
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score

# 1. Load the Wine dataset
wine = load_wine()
X = wine.data

print("Dataset loaded successfully!")
print("Number of samples:", X.shape[0])
print("Number of features:", X.shape[1])

# 2. Standardize the data
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# 3. Apply K-Means clustering
kmeans = KMeans(n_clusters=3, random_state=42, n_init=10)
clusters = kmeans.fit_predict(X_scaled)

# 4. Calculate Silhouette Score
score = silhouette_score(X_scaled, clusters)
print("\nSilhouette Score:", score)

# 5. Apply PCA for dimensionality reduction
pca = PCA(n_components=2)
X_pca = pca.fit_transform(X_scaled)

print("Explained Variance Ratio:", pca.explained_variance_ratio_)
print("Total Explained Variance:",
      sum(pca.explained_variance_ratio_))

# 6. Visualize the clusters
plt.figure(figsize=(8, 6))
plt.scatter(
    X_pca[:, 0],
    X_pca[:, 1],
    c=clusters,
    cmap="viridis",
    s=50
)

plt.xlabel("Principal Component 1")
plt.ylabel("Principal Component 2")
plt.title("K-Means Clustering on Wine Dataset using PCA")
plt.colorbar(label="Cluster")
plt.show()

# 7. Display interpretation
print("\nInterpretation:")
print("K-Means grouped the Wine dataset into 3 clusters.")
print("PCA reduced the 13 features to 2 dimensions.")
print("The Silhouette Score measures how well the clusters are separated.")
