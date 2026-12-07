
import streamlit as st
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.datasets import load_wine
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.cluster import KMeans
from sklearn.metrics import (
    silhouette_score,
    davies_bouldin_score,
    calinski_harabasz_score
)
from sklearn.neighbors import NearestNeighbors
from sklearn.decomposition import PCA

# ------------------------------------------------
# PAGE CONFIGURATION
# ------------------------------------------------

st.set_page_config(
    page_title="Clustering Quality Evaluation",
    page_icon="📊",
    layout="wide"
)

st.markdown("""
<style>
.stApp {
    background-color: #fff5f8;
}

h1, h2, h3 {
    color: #a64d79;
}

.stMetric {
    background-color: #ffe4ed;
    padding: 15px;
    border-radius: 12px;
}

</style>
""", unsafe_allow_html=True)

st.title("📊 Evaluation of Clustering Quality")
st.subheader("MAI511-2 | Advanced Machine Learning")
st.write("Lab Exercise 9: Clustering Analysis using K-Means")

st.divider()

# ------------------------------------------------
# 1. LOAD DATASET
# ------------------------------------------------

st.header("1. Dataset Exploration")

wine = load_wine()

df = pd.DataFrame(
    wine.data,
    columns=wine.feature_names
)

st.write("Dataset: Wine Dataset")

col1, col2 = st.columns(2)

col1.metric("Total Records", df.shape[0])
col2.metric("Numerical Features", df.shape[1])

st.write("First Five Records")
st.dataframe(df.head(), use_container_width=True)

with st.expander("View Statistical Description"):
    st.dataframe(df.describe(), use_container_width=True)

with st.expander("View Missing Values"):
    st.dataframe(df.isnull().sum().to_frame("Missing Values"))

# ------------------------------------------------
# 2. DATA PREPROCESSING
# ------------------------------------------------

st.header("2. Data Preprocessing")

imputer = SimpleImputer(strategy="median")
X = imputer.fit_transform(df)

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

st.success("Missing values handled and features standardized successfully.")

# ------------------------------------------------
# 3. HOPKINS STATISTIC
# ------------------------------------------------

st.header("3. Clustering Tendency")

np.random.seed(42)

n, d = X_scaled.shape
m = int(0.1 * n)

random_points = np.random.uniform(
    X_scaled.min(axis=0),
    X_scaled.max(axis=0),
    (m, d)
)

sample_points = X_scaled[
    np.random.choice(n, m, replace=False)
]

nn = NearestNeighbors(n_neighbors=1).fit(X_scaled)

u = nn.kneighbors(random_points)[0].flatten()

nn2 = NearestNeighbors(n_neighbors=2).fit(X_scaled)

w = nn2.kneighbors(sample_points)[0][:, 1]

hopkins = np.sum(u) / (np.sum(u) + np.sum(w))

st.metric("Hopkins Statistic", round(hopkins, 4))

if hopkins > 0.75:
    st.success("Strong clustering tendency")
elif hopkins > 0.5:
    st.info("Moderate clustering tendency")
else:
    st.warning("Weak clustering tendency")

st.caption("Values closer to 1 generally indicate stronger clustering tendency.")

# ------------------------------------------------
# 4. ELBOW METHOD AND SILHOUETTE SCORE
# ------------------------------------------------

st.header("4. Optimal Number of Clusters")

K = range(2, 11)

wcss = []
silhouette_scores = []

for k in K:

    model = KMeans(
        n_clusters=k,
        random_state=42,
        n_init=10
    )

    labels = model.fit_predict(X_scaled)

    wcss.append(model.inertia_)

    silhouette_scores.append(
        silhouette_score(X_scaled, labels)
    )

optimal_k = list(K)[np.argmax(silhouette_scores)]

col1, col2 = st.columns(2)

with col1:
    fig, ax = plt.subplots()

    ax.plot(list(K), wcss, marker="o")
    ax.set_title("Elbow Method")
    ax.set_xlabel("Number of Clusters")
    ax.set_ylabel("WCSS")
    ax.grid()

    st.pyplot(fig)
    plt.close(fig)

with col2:
    fig, ax = plt.subplots()

    ax.plot(list(K), silhouette_scores, marker="o")
    ax.set_title("Silhouette Score")
    ax.set_xlabel("Number of Clusters")
    ax.set_ylabel("Silhouette Score")
    ax.grid()

    st.pyplot(fig)
    plt.close(fig)

st.success(f"Optimal K based on Silhouette Score: {optimal_k}")

# ------------------------------------------------
# 5. K-MEANS CLUSTERING
# ------------------------------------------------

st.header("5. K-Means Clustering")

selected_k = st.slider(
    "Select Number of Clusters",
    min_value=2,
    max_value=10,
    value=int(optimal_k)
)

kmeans = KMeans(
    n_clusters=selected_k,
    random_state=42,
    n_init=10
)

labels = kmeans.fit_predict(X_scaled)

result = df.copy()
result["Cluster"] = labels

st.write("Clustered Dataset")
st.dataframe(result.head(10), use_container_width=True)

st.write("Cluster Distribution")

distribution = result["Cluster"].value_counts().sort_index()

st.bar_chart(distribution)

# ------------------------------------------------
# 6. EVALUATION METRICS
# ------------------------------------------------

st.header("6. Clustering Evaluation Metrics")

sil = silhouette_score(X_scaled, labels)

db = davies_bouldin_score(X_scaled, labels)

ch = calinski_harabasz_score(X_scaled, labels)

col1, col2, col3 = st.columns(3)

col1.metric("Silhouette Score", round(sil, 4))
col2.metric("Davies-Bouldin Index", round(db, 4))
col3.metric("Calinski-Harabasz Index", round(ch, 4))

st.write("""
- Silhouette Score: Higher values indicate better clustering.
- Davies-Bouldin Index: Lower values indicate better separation.
- Calinski-Harabasz Index: Higher values generally indicate better-defined clusters.
""")

# ------------------------------------------------
# 7. COMPARATIVE EVALUATION
# ------------------------------------------------

st.header("7. Comparison of Different K Values")

comparison = []

for k in range(2, 11):

    model = KMeans(
        n_clusters=k,
        random_state=42,
        n_init=10
    )

    pred = model.fit_predict(X_scaled)

    comparison.append({
        "K": k,
        "WCSS": model.inertia_,
        "Silhouette Score": silhouette_score(X_scaled, pred),
        "Davies-Bouldin Index": davies_bouldin_score(X_scaled, pred),
        "Calinski-Harabasz Index": calinski_harabasz_score(X_scaled, pred)
    })

comparison_df = pd.DataFrame(comparison)

st.dataframe(
    comparison_df.round(4),
    use_container_width=True
)

# ------------------------------------------------
# 8. PCA VISUALIZATION
# ------------------------------------------------

st.header("8. Cluster Visualization using PCA")

pca = PCA(n_components=2)

X_pca = pca.fit_transform(X_scaled)

pca_df = pd.DataFrame({
    "PC1": X_pca[:, 0],
    "PC2": X_pca[:, 1],
    "Cluster": labels.astype(str)
})

fig, ax = plt.subplots(figsize=(9, 5))

sns.scatterplot(
    data=pca_df,
    x="PC1",
    y="PC2",
    hue="Cluster",
    palette="Set2",
    s=70,
    ax=ax
)

ax.set_title("K-Means Clustering using PCA")
ax.set_xlabel("Principal Component 1")
ax.set_ylabel("Principal Component 2")

st.pyplot(fig)
plt.close(fig)

variance = sum(pca.explained_variance_ratio_) * 100

st.info(f"Variance explained by two PCA components: {variance:.2f}%")

# ------------------------------------------------
# 9. CLUSTER INTERPRETATION
# ------------------------------------------------

st.header("9. Cluster Interpretation")

cluster_means = result.groupby("Cluster").mean()

st.write("Average Feature Values")
st.dataframe(cluster_means.round(2), use_container_width=True)

for i in range(selected_k):

    cluster_data = result[result["Cluster"] == i]

    with st.expander(f"Cluster {i} Details"):

        st.write("Number of Records:", len(cluster_data))

        st.write("Average Feature Values:")

        st.write(
            cluster_data.drop(columns="Cluster").mean().round(2)
        )

# ------------------------------------------------
# 10. LIMITATIONS
# ------------------------------------------------

st.header("10. Limitations of Evaluation Metrics")

st.write("""
1. Hopkins Statistic depends on sampling and data distribution.
2. Elbow Method may not have a clearly visible elbow point.
3. Silhouette Score works best for compact and separated clusters.
4. Davies-Bouldin Index is affected by cluster size and shape.
5. Calinski-Harabasz Index may favour certain cluster configurations.
6. K-Means is sensitive to outliers and initial centroids.
""")

# ------------------------------------------------
# 11. CONCLUSION
# ------------------------------------------------

st.header("11. Conclusion")

st.write(f"""
The Wine dataset was successfully analyzed using K-Means clustering.

The Hopkins Statistic was used to assess clustering tendency.
The Elbow Method and Silhouette Score were used to identify
the optimal number of clusters.

K-Means clustering was performed using K = {selected_k}.

The quality of clustering was evaluated using Silhouette Score,
Davies-Bouldin Index and Calinski-Harabasz Index.

PCA was used to visualize the generated clusters.

Thus, clustering quality was successfully evaluated.
""")

st.success("Lab Exercise 9 Completed Successfully!")
