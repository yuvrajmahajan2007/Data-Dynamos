import pandas as pd
from sklearn.ensemble import RandomForestClassifier
import pickle

# Load converted dataset
df = pd.read_csv("final_dataset.csv")

# Features & target
X = df.drop("Disease", axis=1)
y = df["Disease"]

# Train model
model = RandomForestClassifier(n_estimators=100)
model.fit(X, y)

# Save model
pickle.dump(model, open("model.pkl", "wb"))

print("✅ Model trained and saved!")