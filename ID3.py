import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.tree import DecisionTreeClassifier, plot_tree

# Load and Clean Dataset
df = pd.read_excel('Online Retail.xlsx')
print(df.head())
print(df.info())

df = df.dropna(subset=["CustomerID"])
df = df[~df["InvoiceNo"].astype(str).str.startswith("C")]
df = df[(df["Quantity"] > 0) & (df["UnitPrice"] > 0)]

df["TotalAmount"] = df["Quantity"] * df["UnitPrice"]
print(df.shape)
print(df.head())

# Customer Level Data
customer_data = df.groupby("CustomerID").agg(
    TotalSpend=("TotalAmount", "sum"),
    TotalQuantity=("Quantity", "sum"),
    NumberOfTransactions=("InvoiceNo", "nunique"),
    NumberOfProducts=("StockCode", "nunique"),
    AverageOrderValue=("TotalAmount", "mean"),
    Country=("Country", "first")
).reset_index()

print(customer_data.head())

# Create Customer Segments
customer_data["Segment"] = pd.qcut(
    customer_data["TotalSpend"], q=3,
    labels=["Low Value", "Medium Value", "High Value"]
)
print(customer_data["Segment"].value_counts())

# Select Features and Target
features = ["TotalQuantity", "NumberOfTransactions", "NumberOfProducts", "AverageOrderValue"]
X, y = customer_data[features], customer_data["Segment"]

# Split Dataset
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# ID3 Decision Tree
id3_model = DecisionTreeClassifier(criterion="entropy", random_state=42, max_depth=4)
id3_model.fit(X_train, y_train)
y_pred = id3_model.predict(X_test)

# Evaluation
print("Predictions:", y_pred[:20])
print("Accuracy:", accuracy_score(y_test, y_pred))
print("\nClassification Report:\n", classification_report(y_test, y_pred))
print("Confusion Matrix:\n", confusion_matrix(y_test, y_pred))

# Decision Tree Visualization
plt.figure(figsize=(22, 12))
plot_tree(id3_model, feature_names=features, class_names=id3_model.classes_,
          filled=True, rounded=True)
plt.show()

# Feature Importance
importance = pd.Series(id3_model.feature_importances_, index=features).sort_values()

plt.figure(figsize=(22, 12))
importance.plot(kind="barh")
plt.xlabel("Information-based importance")
plt.ylabel("Customer Behaviour Feature")
plt.title("Feature Importance in Customer Segmentation")
plt.show()
