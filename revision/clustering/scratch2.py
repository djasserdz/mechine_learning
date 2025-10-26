#!/usr/bin/env python
# coding: utf-8

# In[31]:


from sklearn.datasets import load_iris
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
import numpy as np
import matplotlib.pyplot as plt


# In[2]:


iris = load_iris(as_frame=True)
X = iris.data.values
y = iris.target  

print("Shape before PCA:", X.shape)

pca = PCA(n_components=2)
X_pca = pca.fit_transform(X)

print("Shape after PCA:", X_pca.shape)
print(f"Explained variance ratio: {pca.explained_variance_ratio_.sum():.2%}")

plt.figure(figsize=(7,6))
plt.scatter(X_pca[:, 0], X_pca[:, 1], s=30, c='gray')
plt.title("Iris Dataset (2D PCA Projection)")
plt.xlabel("Principal Component 1")
plt.ylabel("Principal Component 2")
plt.grid(True)
plt.show()


# In[3]:


def initialize_centroid(X,k):
    np.random.seed(1)
    choises=np.random.choice(len(X),k,replace=False)
    centroids=X[choises]
    return centroids


# In[4]:


def closest_centroids(X,centroids):
    m=X.shape[0]
    idx=np.zeros(X.shape[0],dtype=int)
    for i in range(m):
        distance=[]
        for j in range(centroids.shape[0]):
            norm_ij=np.linalg.norm(X[i]-centroids[j],ord=2)
            distance.append(norm_ij)
        idx[i]=np.argmin(distance)
    return idx


# In[5]:


def compute_centroid(x,idx,k):
    m,n=x.shape
    centroids=np.zeros((k,n))
    for i in range(k):
        points=x[idx==i]
        centroids[i]=np.mean(points,axis=0)
    return centroids


# In[ ]:


k=3
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

print("Before scaling → mean:", np.mean(X, axis=0))
print("After scaling → mean:", np.mean(X_scaled, axis=0))
print("After scaling → std:", np.std(X_scaled, axis=0))
centoirds=initialize_centroid(X_scaled,k)
idx=closest_centroids(X,centoirds)
print(f"first elements of idx : {idx}")


# In[26]:


def run_kmeans(X, initial_centroids, iters=10):
    m, n = X.shape
    k = initial_centroids.shape[0]
    centroids = initial_centroids.copy() 
    previous = centroids

    for i in range(iters):
        print(f"K-Means iteration: {i+1}")
        idx = closest_centroids(X, centroids)
        centroids = compute_centroid(X, idx, k)  
    return centroids, idx


# In[27]:


centoirds,idx=run_kmeans(X,centoirds)


# In[28]:


from sklearn.metrics import (
    confusion_matrix, accuracy_score, adjusted_rand_score,
    homogeneity_score, silhouette_score, davies_bouldin_score
)
from scipy.stats import mode
import numpy as np

def evaluate_kmeans(X, y_true, labels):
    """
    Evaluate K-Means clustering with quantitative and qualitative interpretation.

    Parameters
    ----------
    X : np.ndarray
        Dataset features
    y_true : np.ndarray
        True labels
    labels : np.ndarray
        Cluster labels predicted by K-Means
    """
    # Map predicted clusters to true labels (for accuracy)
    mapped_labels = np.zeros_like(labels)
    for i in range(len(np.unique(labels))):
        mask = (labels == i)
        if np.sum(mask) == 0:
            continue
        mapped_labels[mask] = mode(y_true[mask], keepdims=True).mode[0]

    # Compute metrics
    acc = accuracy_score(y_true, mapped_labels)
    ari = adjusted_rand_score(y_true, labels)
    homo = homogeneity_score(y_true, labels)
    sil = silhouette_score(X, labels)
    dbi = davies_bouldin_score(X, labels)

    # Interpretation helper
    def interpret(metric, thresholds, higher_better=True):
        if higher_better:
            if metric >= thresholds[0]: return "🟢 Excellent"
            elif metric >= thresholds[1]: return "🟡 Good"
            elif metric >= thresholds[2]: return "🟠 Fair"
            else: return "🔴 Poor"
        else:
            if metric <= thresholds[0]: return "🟢 Excellent"
            elif metric <= thresholds[1]: return "🟡 Good"
            elif metric <= thresholds[2]: return "🟠 Fair"
            else: return "🔴 Poor"

    # Print with interpretation
    print("🔍 K-Means Evaluation Metrics (with Ranges)\n")
    print(f"• Accuracy: {acc*100:.2f}%  → {interpret(acc, [0.9, 0.8, 0.6])}")
    print(f"• Adjusted Rand Index (ARI): {ari:.3f}  → {interpret(ari, [0.8, 0.6, 0.4])}")
    print(f"• Homogeneity Score: {homo:.3f}  → {interpret(homo, [0.8, 0.6, 0.4])}")
    print(f"• Silhouette Score: {sil:.3f}  → {interpret(sil, [0.7, 0.5, 0.3])}")
    print(f"• Davies–Bouldin Index (DBI): {dbi:.3f}  → {interpret(dbi, [0.3, 0.6, 1.0], higher_better=False)}")

    print("\n📊 Confusion Matrix:")
    print(confusion_matrix(y_true, mapped_labels))


# In[29]:


evaluate_kmeans(X,iris.target,idx)


# In[9]:


def plot_clusters(X, labels, centroids=None, title="K-Means Clustering Result", use_pca=True):
    """
    Plots clustered data points in 2D.
    Automatically applies PCA if data has more than 2 features.

    Parameters
    ----------
    X : np.ndarray
        Dataset of shape (n_samples, n_features)
    labels : np.ndarray
        Cluster index (0 to k-1) for each data point
    centroids : np.ndarray, optional
        Centroid positions of shape (k, n_features)
    title : str
        Plot title
    use_pca : bool
        If True, applies PCA to reduce data to 2D when needed
    """
    # Apply PCA if necessary
    if use_pca and X.shape[1] > 2:
        pca = PCA(n_components=2)
        X_transformed = pca.fit_transform(X)
        if centroids is not None:
            centroids_transformed = pca.transform(centroids)
        else:
            centroids_transformed = None
        title += " (PCA Projection)"
    else:
        X_transformed = X
        centroids_transformed = centroids

    plt.figure(figsize=(7, 6))
    k = len(np.unique(labels))

    # Plot each cluster with a different color
    for i in range(k):
        cluster_points = X_transformed[labels == i]
        plt.scatter(cluster_points[:, 0], cluster_points[:, 1], s=40, label=f"Cluster {i+1}")

    # Plot centroids
    if centroids_transformed is not None:
        plt.scatter(centroids_transformed[:, 0], centroids_transformed[:, 1],
                    c='black', marker='X', s=200, edgecolor='white', label='Centroids')

    plt.title(title)
    plt.xlabel("Component 1" if X.shape[1] > 2 else "Feature 1")
    plt.ylabel("Component 2" if X.shape[1] > 2 else "Feature 2")
    plt.legend()
    plt.grid(True)
    plt.show()


# In[30]:


plot_clusters(X,idx,centoirds)


# In[11]:


sse = []
K_values = range(1, 11)

for k in K_values:
    initial_centroids = initialize_centroid(X, k)  # ✅ create initial centroids
    centroids, labels = run_kmeans(X, initial_centroids) 
    distances = np.linalg.norm(X - centroids[labels], axis=1)
    sse.append(np.sum(distances ** 2))

plt.plot(K_values, sse, 'bo-')
plt.xlabel("Number of clusters (k)")
plt.ylabel("Sum of Squared Errors (SSE)")
plt.title("Elbow Method for Optimal k")
plt.show()


# In[ ]:





# In[ ]:


from sklearn.datasets import load_iris
from sklearn.metrics import confusion_matrix, accuracy_score, adjusted_rand_score, homogeneity_score
import seaborn as sns
import matplotlib.pyplot as plt
import numpy as np

# Load dataset again (if needed)
iris = load_iris()
X = iris.data
y_true = iris.target

# Run K-Means (your version)
initial_centroids = initialize_centroid(X, k)  # ✅ Create starting centroids
centroids, labels = run_kmeans(X, initial_centroids) 

# 🧩 Match cluster labels to real labels (since KMeans labels are arbitrary)
# We find the most common true label within each cluster
from scipy.stats import mode

label_mapping = {}
for cluster in range(k):
    mask = (labels == cluster)
    if np.sum(mask) == 0:
        continue
    true_label = mode(y_true[mask], keepdims=True)[0][0]
    label_mapping[cluster] = true_label

# Remap cluster labels to match true labels as best as possible
mapped_labels = np.vectorize(label_mapping.get)(labels)

# ✅ Compute metrics
cm = confusion_matrix(y_true, mapped_labels)
acc = accuracy_score(y_true, mapped_labels)
ari = adjusted_rand_score(y_true, labels)
homo = homogeneity_score(y_true, labels)

# 🧾 Print results
print("Confusion Matrix:\n", cm)
print(f"Accuracy: {acc*100:.2f}%")
print(f"Adjusted Rand Index: {ari:.3f}")
print(f"Homogeneity Score: {homo:.3f}")



# In[ ]:





# In[ ]:




