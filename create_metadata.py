import os
import pandas as pd

# Mood mapping for each genre
mood_map = {
    "blues": "sad",
    "classical": "calm",
    "country": "happy",
    "disco": "energetic",
    "hiphop": "energetic",
    "jazz": "calm",
    "metal": "aggressive",
    "pop": "happy",
    "reggae": "chill",
    "rock": "energetic",
}

rows = []

for genre in os.listdir("dataset"):
    genre_path = os.path.join("dataset", genre)

    if not os.path.isdir(genre_path):
        continue

    for file in os.listdir(genre_path):
        if file.endswith(".wav"):
            filepath = f"dataset/{genre}/{file}"
            mood = mood_map.get(genre, "neutral")
            rows.append([filepath, genre, mood])

df = pd.DataFrame(rows, columns=["filepath", "genre", "mood"])
df.to_csv("dataset/metadata.csv", index=False)
print("metadata.csv generated with mood mapping!")
