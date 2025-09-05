# task02_kmeans.py
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import silhouette_score
import joblib   # optional: save model

# Load dataset
df = pd.read_csv('data/Mall_Customers.csv')
print("Rows,Cols:", df.shape)
print(df.head())

#  Preprocess / Choose features
# Common choice: Annual Income and Spending Score
X = df[['Annual Income (k$)', 'Spending Score (1-100)']].values

# Optional: scale features (often helpful)
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# Elbow method (WCSS) to choose k
wcss = []
for k in range(1, 11):
    km = KMeans(n_clusters=k, init='k-means++', random_state=42, n_init=10)
    km.fit(X_scaled)
    wcss.append(km.inertia_)

plt.figure(figsize=(7,4))
plt.plot(range(1, 11), wcss, marker='o')
plt.xlabel('k')
plt.ylabel('WCSS')
plt.title('Elbow Method')
plt.savefig('elbow_method.png', bbox_inches='tight')
plt.show()

# (Optional) compute silhouette for k=2..10
sil = []
for k in range(2, 11):
    km = KMeans(n_clusters=k, random_state=42, n_init=10)
    labels = km.fit_predict(X_scaled)
    sil.append(silhouette_score(X_scaled, labels))

plt.figure(figsize=(7,4))
plt.plot(range(2,11), sil, marker='o')
plt.xlabel('k')
plt.ylabel('Silhouette Score')
plt.title('Silhouette Scores')
plt.savefig('silhouette.png', bbox_inches='tight')
plt.show()

# Fit final KMeans (choose k from elbow/silhouette; often 5)
k_final = 5
kmeans = KMeans(n_clusters=k_final, random_state=42, n_init=10)
labels = kmeans.fit_predict(X_scaled)
df['Cluster'] = labels

# Save CSV with cluster labels
df.to_csv('clusters.csv', index=False)

# Plot clusters in original feature scale
centers = scaler.inverse_transform(kmeans.cluster_centers_)
plt.figure(figsize=(7,5))
for i in range(k_final):
    plt.scatter(X[labels==i,0], X[labels==i,1], label=f'Cluster {i}', s=40)
plt.scatter(centers[:,0], centers[:,1], s=250, marker='*', label='Centroids')
plt.xlabel('Annual Income (k$)')
plt.ylabel('Spending Score (1-100)')
plt.title('KMeans Clusters')
plt.legend()
plt.savefig('clusters.png', bbox_inches='tight')
plt.show()

# Save model + scaler for reuse (optional)
joblib.dump(kmeans, 'kmeans_model.joblib')
joblib.dump(scaler, 'scaler.joblib')
print("Done. Outputs: elbow_method.png, silhouette.png, clusters.png, clusters.csv")
