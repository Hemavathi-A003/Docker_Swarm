import pandas as pd
import joblib
import os
import urllib.request
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier

# ---- Metadata (keep as comments, not as code) ----
# MSc (Data Science) IV Semester
# 13th January 2026

DATA_URL = "https://archive.ics.uci.edu/ml/machine-learning-databases/iris/iris.data"
DATA_PATH = "iris.csv"

# Download dataset if not already present
if not os.path.exists(DATA_PATH):
    urllib.request.urlretrieve(DATA_URL, DATA_PATH)

# Column names
columns = ["sepal_length", "sepal_width", "petal_length", "petal_width", "class"]

# Load dataset
df = pd.read_csv(DATA_PATH, header=None, names=columns)

# Split features and target
X = df.drop("class", axis=1)
y = df["class"]

# Train/test split (keeping only train as in your code)
X_train, _, y_train, _ = train_test_split(X, y, test_size=0.2, random_state=42)

# Train model
model = RandomForestClassifier(n_estimators=100, random_state=42)
model.fit(X_train, y_train)

# Save model
joblib.dump(model, "model.pkl")
print("Iris model trained and saved as model.pkl")
