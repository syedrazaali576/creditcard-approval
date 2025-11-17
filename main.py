import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.cluster import KMeans

# Load dataset
df = pd.read_csv("Mall_Customers.csv")

# Clean column names
df.columns = [c.strip().lower().replace(" ", "_") for c in df.columns]

# Encode gender (Male=0, Female=1)
le = LabelEncoder()
df['genre'] = le.fit_transform(df['genre'])

# Select features for clustering
X = df[['genre', 'age', 'annual_income_(k$)', 'spending_score_(1-100)']]

# Standardize features
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# K-Means with 5 clusters
kmeans = KMeans(n_clusters=5, random_state=42, n_init=10)
df['cluster'] = kmeans.fit_predict(X_scaled)

print("✅ Clustering Completed!")
print(df.head(), "\n")

# -----------------------------------------
# ✅ AVERAGE AGE OF EACH CLUSTER
# -----------------------------------------

average_age = df.groupby('cluster')['age'].mean().round(2)

print("📊 Average Age of People in Each Cluster:\n")
print(average_age)

# -----------------------------------------
# 2D Plot (Income vs Spending)
# -----------------------------------------

plt.figure(figsize=(8,6))
sns.scatterplot(
    data=df,
    x='annual_income_(k$)',
    y='spending_score_(1-100)',
    hue='cluster',
    palette='tab10',
    s=80
)
plt.title("Clusters Based on Income and Spending Score")
plt.xlabel("Annual Income (k$)")
plt.ylabel("Spending Score (1–100)")
plt.show()

# -----------------------------------------
# 3D Plot (Age, Income, Spending Score)
# -----------------------------------------

from mpl_toolkits.mplot3d import Axes3D

fig = plt.figure(figsize=(10, 7))
ax = fig.add_subplot(111, projection='3d')

sc = ax.scatter(
    df['age'],
    df['annual_income_(k$)'],
    df['spending_score_(1-100)'],
    c=df['cluster'],
    cmap='tab10',
    s=50
)

ax.set_title("3D Cluster Visualization (Age, Income, Spending Score)")
ax.set_xlabel("Age")
ax.set_ylabel("Annual Income (k$)")
ax.set_zlabel("Spending Score (1–100)")

plt.colorbar(sc, label='Cluster')
plt.show()
