import matplotlib.pyplot as plt
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler

# 1. Load and clean data
df = pd.read_csv("features_raw.csv")
df = df.drop(columns=["Unnamed: 32"], errors="ignore")
X = df.select_dtypes(include=["number"]).dropna()

print("Cleaned shape:", X.shape)
print("Missing values after cleaning:", int(X.isna().sum().sum()))

# 2. Scale features
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# 3. Elbow Method
inertia = []
k_values = range(2, 9)

for k in k_values:
  model = KMeans(n_clusters=k, random_state=42, n_init=10)
  model.fit(X_scaled)
  inertia.append(model.inertia_)

plt.figure(figsize=(7, 4))
plt.plot(k_values, inertia, marker="o")
plt.title("Elbow Method for EEG Features")
plt.xlabel("Number of Clusters (k)")
plt.ylabel("Inertia")
plt.xticks(k_values)
plt.grid(True)
plt.tight_layout()
plt.savefig("elbow.png", dpi=150)
plt.show()

# 4. Fit K-Means with chosen k
k = 3
kmeans = KMeans(n_clusters=k, random_state=42, n_init=10)
labels = kmeans.fit_predict(X_scaled)

sil_score = silhouette_score(X_scaled, labels)
print(f"\nChosen k = {k}")
print(f"Silhouette Score: {sil_score:.4f}")
print("\nSamples per cluster:")
print(pd.Series(labels).value_counts().sort_index())

# 5. PCA 2D visualization
pca = PCA(n_components=2, random_state=42)
X_pca = pca.fit_transform(X_scaled)

plt.figure(figsize=(8, 5))
plt.scatter(
    X_pca[:, 0], X_pca[:, 1], c=labels, cmap="tab10", alpha=0.6, s=12
)
plt.title(f"EEG Clustering (K-Means, k={k}) - PCA 2D")
plt.xlabel("Principal Component 1")
plt.ylabel("Principal Component 2")
plt.colorbar(label="Cluster")
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig("clusters_pca.png", dpi=150)
plt.show()