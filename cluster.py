import pandas as pd
df = pd.read_csv("C:/Users/sri/Documents/scratch/machine/customer.csv")
df.columns = df.columns.str.strip()
df = df.dropna()
print(len(df))
X = df[["Age", "Salary"]]
from sklearn.cluster import KMeans
model = KMeans(n_clusters=2)
model.fit(X)
print(model.labels_)
print(model.cluster_centers_)
