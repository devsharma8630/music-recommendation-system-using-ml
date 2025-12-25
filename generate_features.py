import pandas as pd
from extract_features import extract_features_from_path
from tqdm import tqdm

# metadata.csv se basic info padho
meta = pd.read_csv("dataset/metadata.csv")

rows = []

print("🎧 Extracting features for full dataset...")

for _, row in tqdm(meta.iterrows(), total=len(meta)):
    path = row["filepath"]
    genre = row["genre"]
    mood = row["mood"]

    try:
        feats = extract_features_from_path(path)
    except Exception as e:
        print(f"⚠️ Error extracting features from {path}: {e}")
        continue

    # ek row = basic info + saare numerical features f0..fN
    row_dict = {
        "filepath": path,
        "genre": genre,
        "mood": mood,
    }
    for i, val in enumerate(feats):
        row_dict[f"f{i}"] = val

    rows.append(row_dict)

df_feats = pd.DataFrame(rows)
df_feats.to_csv("dataset/features.csv", index=False)

print(f"✅ Saved features for {len(df_feats)} songs to dataset/features.csv")
