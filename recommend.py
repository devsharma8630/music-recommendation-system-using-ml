# ===================== BACKGROUND IMAGE =====================

import streamlit as st
import base64

def set_background(image_file):
    """Add background image to Streamlit app"""
    with open(image_file, "rb") as img:
        encoded = base64.b64encode(img.read()).decode()

    page_bg = f"""
    <style>
    .stApp {{
        background-image: url("data:image/png;base64,{encoded}");
        background-size: cover;
        background-repeat: no-repeat;
        background-attachment: fixed;
        background-position: center;
    }}

    .block-container {{
        background: rgba(0,0,0,0.40) !important;
        padding: 20px;
        border-radius: 12px;
    }}

    section[data-testid="stSidebar"] {{
        background: rgba(0,0,0,0.55) !important;
        border-radius: 10px !important;
    }}
    </style>
    """
    st.markdown(page_bg, unsafe_allow_html=True)

# ---- CALL THE FUNCTION HERE ----
set_background("background-jpg.png")   # <<< Change filename if needed


import pandas as pd
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity
import joblib

from extract_features import extract_features_from_path

# ------------------ LOAD MODELS ------------------
scaler = joblib.load("models/scaler.joblib")
genre_model = joblib.load("models/genre_model.joblib")
mood_model = joblib.load("models/mood_model.joblib")

# ------------------ LOAD DATASET FEATURES ------------------
features_df = pd.read_csv("dataset/features.csv")

# ---- FIX: FORCE filepath/genre/mood AS STRING ----
features_df["filepath"] = features_df["filepath"].astype(str).str.strip()
features_df["genre"] = features_df["genre"].astype(str).str.strip()
features_df["mood"] = features_df["mood"].astype(str).str.strip()

# ---- EXTRACT FEATURE COLUMNS ----
feature_cols = [col for col in features_df.columns if col.startswith("f")]

# ---- FIX: CONVERT ALL FEATURES TO FLOAT ----
for col in feature_cols:
    features_df[col] = pd.to_numeric(features_df[col], errors="coerce").fillna(0.0)

# ---- MATCH FEATURE COUNT WITH SCALER ----
expected = scaler.n_features_in_

if len(feature_cols) > expected:
    feature_cols = feature_cols[:expected]
elif len(feature_cols) < expected:
    raise ValueError(
        f"Dataset has {len(feature_cols)} features but scaler expects {expected}"
    )

# ---- FINAL FEATURE MATRIX ----
X_dataset = features_df[feature_cols].values
X_dataset_scaled = scaler.transform(X_dataset)


# ----------------------------------------------------------
# 1) RECOMMEND USING FILE UPLOAD
# ----------------------------------------------------------
def recommend_from_file(song_path, top_n=10):
    feats = extract_features_from_path(song_path)
    feats_scaled = scaler.transform([feats])

    pred_genre = genre_model.predict(feats_scaled)[0]
    pred_mood = mood_model.predict(feats_scaled)[0]

    sims = cosine_similarity(feats_scaled, X_dataset_scaled)[0]
    features_df["similarity"] = sims

    recs = (
        features_df.sort_values("similarity", ascending=False)
        .head(top_n)[["filepath", "genre", "mood", "similarity"]]
    )

    return pred_genre, pred_mood, recs


# ----------------------------------------------------------
# 2) RECOMMEND USING GENRE + MOOD
# ----------------------------------------------------------
def recommend_by_metadata(genre, mood, top_n=10):

    recs = features_df[
        (features_df["genre"] == genre) &
        (features_df["mood"] == mood)
    ]

    # if mood not found → recommend by genre only
    if recs.empty:
        recs = features_df[features_df["genre"] == genre]

    return recs.head(top_n)[["filepath", "genre", "mood"]]


# ----------------------------------------------------------
# 3) RECOMMEND USING SONG TITLE SEARCH
# ----------------------------------------------------------
def recommend_by_title(query, top_n=10):

    # Make search robust: match on filename (with or without extension), ignore case, strip spaces
    query_clean = query.strip().lower()
    # Extract just the filename (without path) and filename without extension
    file_names = features_df["filepath"].astype(str).apply(lambda x: x.split("/")[-1].lower().strip())
    file_names_no_ext = file_names.apply(lambda x: x.rsplit('.', 1)[0])

    # Match if query is in full filepath, filename, or filename without extension
    mask = (
        features_df["filepath"].astype(str).str.lower().str.contains(query_clean, na=False)
        | file_names.str.contains(query_clean, na=False)
        | file_names_no_ext.str.contains(query_clean, na=False)
    )

    if not mask.any():
        return "No song found with that name.", None, None

    idx = features_df[mask].index[0]

    song_vec = X_dataset_scaled[idx : idx + 1]

    sims = cosine_similarity(song_vec, X_dataset_scaled)[0]
    features_df["similarity"] = sims

    recs = (
        features_df.sort_values("similarity", ascending=False)
        .head(top_n)[["filepath", "genre", "mood", "similarity"]]
    )

    genre = features_df.loc[idx, "genre"]
    mood = features_df.loc[idx, "mood"]

    return genre, mood, recs