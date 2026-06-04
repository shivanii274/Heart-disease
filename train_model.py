import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
import pickle
import os

# Create model directory if it doesn't exist
os.makedirs("model", exist_ok=True)

# Load dataset
df = pd.read_csv("C:/Users/jyoti/OneDrive/Desktop/Heartdiseaseprediction/heart.csv")

# Use selected features
features = ["age", "sex", "cp", "trestbps", "chol", "thalach"]
X = df[features]
y = df["target"]

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Train model
model = LogisticRegression(max_iter=1000)
model.fit(X_train, y_train)

# Save model
with open("C:/Users/jyoti/OneDrive/Desktop/Heartdiseaseprediction/model/heart_model.pkl", "wb") as f:
    pickle.dump(model, f)

print("✅ Model trained and saved to model/heart_model.pkl")
