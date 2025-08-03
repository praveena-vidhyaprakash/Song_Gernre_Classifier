import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier
import joblib
import os

df = pd.read_csv("data/processed/song_data.csv")

features = ["tempo", "duration", "energy", "danceability"]
X = df[features]
y = df["genre"]

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

X_train, X_test, y_train, y_test = train_test_split(X_scaled, y, test_size=0.2, random_state=42)

model = KNeighborsClassifier(n_neighbors=5)
model.fit(X_train, y_train)

os.makedirs("model", exist_ok=True)
joblib.dump((model, scaler, features), "model/song_knn_model.pkl")
print("✅ KNN model trained and saved.")

