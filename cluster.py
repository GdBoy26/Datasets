import pandas as pd, matplotlib.pyplot as plt
from sklearn.cluster import KMeans, AgglomerativeClustering, DBSCAN
from sklearn.preprocessing import StandardScaler

df = pd.read_csv(input("Enter CSV file path: "))
X = df.select_dtypes(include='number').iloc[:, :2].values
X = StandardScaler().fit_transform(X)

models = [
    ("KMeans", KMeans(n_clusters=4, random_state=42)),
    ("Agglomerative", AgglomerativeClustering(n_clusters=4)),
    ("DBSCAN", DBSCAN(eps=0.3, min_samples=5))
]

fig, ax = plt.subplots(3, 1, figsize=(6, 12))

for i, (name, model) in enumerate(models):
    labels = model.fit_predict(X)
    ax[i].scatter(X[:, 0], X[:, 1], c=labels, cmap='viridis')
    ax[i].set_title(name)

plt.tight_layout()
plt.show()