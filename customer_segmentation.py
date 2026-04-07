import pandas as pd
from sklearn.cluster import KMeans
import matplotlib.pyplot as plt

df = pd.read_excel("customer_segmentation_dataset.xlsx")

X = df[['Orders','Total Spend','Frequency']]

kmeans = KMeans(n_clusters=3)
df['Cluster'] = kmeans.fit_predict(X)

plt.scatter(df['Orders'], df['Total Spend'], c=df['Cluster'])
plt.xlabel("Orders")
plt.ylabel("Total Spend")
plt.title("Customer Segmentation")
plt.show()
