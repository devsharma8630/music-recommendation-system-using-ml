import pandas as pd
import numpy as np
from extract_features import extract_features_from_path
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
import joblib
import os
from tqdm import tqdm

# Load metadata
df = pd.read_csv("dataset/metadata.csv")

X = []
genres = []
moods = []

# Extract features from all songs
for i, row in tqdm(df.iterrows(), total=len(df), desc="Extracting features"):
    try:
        features = extract_features_from_path(row["filepath"])
        X.append(features)
        genres.append(row["genre"])
        moods.append(row["mood"])
    except Exception as e:
        print(f"⚠️ Error processing {row['filepath']}: {e}")

X = np.array(X)

# Scale features
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)
os.makedirs("models", exist_ok=True)
joblib.dump(scaler, "models/scaler.joblib")

# Split data for genre model
Xg_train, Xg_test, yg_train, yg_test = train_test_split(X_scaled, genres, test_size=0.2, random_state=42)
genre_clf = SVC(kernel="rbf", probability=True)
genre_clf.fit(Xg_train, yg_train)
genre_acc = accuracy_score(yg_test, genre_clf.predict(Xg_test))
print(f"🎵 Genre Model Accuracy: {genre_acc:.2f}")
joblib.dump(genre_clf, "models/genre_model.joblib")

# Split data for mood model
Xm_train, Xm_test, ym_train, ym_test = train_test_split(X_scaled, moods, test_size=0.2, random_state=42)
mood_clf = RandomForestClassifier(n_estimators=150)
mood_clf.fit(Xm_train, ym_train)
mood_acc = accuracy_score(ym_test, mood_clf.predict(Xm_test))
print(f"💫 Mood Model Accuracy: {mood_acc:.2f}")
joblib.dump(mood_clf, "models/mood_model.joblib")

print("✅ Models trained and saved successfully!")
