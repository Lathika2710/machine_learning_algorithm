import numpy as np
import matplotlib.pyplot as plt

from sklearn.cluster import KMeans

# Dataset
X = np.array([
    [1, 30], [2, 35], [3, 40],
    [4, 45], [5, 50],
    [6, 65], [7, 70], [8, 75],
    [9, 85], [10, 95]
])

# Create K-Means
model = KMeans(n_clusters=3, random_state=42, n_init=10)

# Train and cluster
model.fit(X)

# Get cluster labels
labels = model.labels_

print("Cluster Labels:")
print(labels)

print("\nCluster Centres:")
print(model.cluster_centers_)

# Predict new student cluster
new_student = [[7, 75]]

cluster = model.predict(new_student)

print("New Student belongs to Cluster:", cluster[0])

# Graph
plt.scatter(
    X[:, 0],
    X[:, 1],
    c=labels,
    cmap='viridis',
    s=100
)

plt.scatter(
    model.cluster_centers_[:, 0],
    model.cluster_centers_[:, 1],
    color='red',
    marker='X',
    s=200,
    label='Centroids'
)

plt.xlabel("Study Hours")
plt.ylabel("Marks")
plt.title("K-Means Clustering")
plt.legend()
plt.show()