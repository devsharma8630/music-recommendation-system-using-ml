import pandas as pd
import os
import re

# ---- CONFIG ----
INPUT_CSV = "big_dataset.csv"        # your original Kaggle CSV
OUTPUT_CSV = "dataset/metadata.csv"  # final output
AUDIO_FOLDER = "dataset/auto"        # folder where MP3 files will go

# Create audio folder if not exists
os.makedirs(AUDIO_FOLDER, exist_ok=True)

# ---- Mood Mapping ----
MOOD_MAP = {
    "rock": "energetic",
    "metal": "energetic",
    "hip hop": "energetic",
    "pop": "happy",
    "dance": "party",
    "classic": "calm",
    "folk": "calm",
    "soul": "romantic",
    "romantic": "romantic",
}

def clean_filename(title):
    """Convert song title into safe mp3 filename"""
    title = title.lower()
    title = re.sub(r"[^a-z0-9]+", "_", title)
    return title.strip("_") + ".mp3"


def guess_mood(genre):
    """Select mood based on genre category"""
    genre = genre.lower()
    for key in MOOD_MAP:
        if key in genre:
            return MOOD_MAP[key]
    return "neutral"


print("🔄 Loading dataset...")
df = pd.read_csv(INPUT_CSV)

print("🔄 Converting to project format...")

rows = []

for i, row in df.iterrows():
    try:
        title = row["Title"]
        genre = row["Top Genre"] if "Top Genre" in df.columns else row["Genre"]

        filename = clean_filename(title)
        filepath = f"{AUDIO_FOLDER}/{filename}"

        mood = guess_mood(genre)

        rows.append([filepath, genre, mood])
    except Exception as e:
        print("⚠️ Error at row:", i, e)

output_df = pd.DataFrame(rows, columns=["filepath", "genre", "mood"])
output_df.to_csv(OUTPUT_CSV, index=False)

print("✅ DONE!")
print("Your new metadata.csv is ready!")
print("Place mp3 files matching the generated filenames inside:", AUDIO_FOLDER)
