# ================== BACKGROUND IMAGE ==================
import streamlit as st
import base64

def add_local_bg(image_file: str):
    """Set a local image as full-page background."""
    with open(image_file, "rb") as f:
        data = f.read()
    encoded = base64.b64encode(data).decode()

    st.markdown(
        f"""
        <style>
        .stApp {{
            background-image: url("data:image/png;base64,{encoded}");
            background-size: cover;
            background-repeat: no-repeat;
            background-attachment: fixed;
            background-position: center;
        }}

        .block-container {{
            background: rgba(0, 0, 0, 0.45) !important;
            padding: 2rem !important;
            border-radius: 16px !important;
        }}
        </style>
        """,
        unsafe_allow_html=True,
    )

# NOTE: yahi naam rakhna file ka (project folder mein)
add_local_bg("background-jpg.png")

# ================== MAIN APP CODE =====================
import pandas as pd
from recommend import (
    recommend_from_file,
    recommend_by_metadata,
    recommend_by_title,
)

st.title("🎵 Music Recommendation System")

# ---------- Load metadata (filepath, genre, mood) ----------
df = pd.read_csv("dataset/metadata.csv")

# safety: make sure genre & mood strings hain
df["genre"] = df["genre"].astype(str).str.strip()
df["mood"] = df["mood"].astype(str).str.strip()
df["filepath"] = df["filepath"].astype(str).str.strip()


genres = sorted(df["genre"].unique())
moods = sorted(df["mood"].unique())

# ---------- Input method selection ----------
method = st.radio(
    "Choose input method:",
    [
        "1) Recommendation based on Genre + Mood.🎶",
        "2) Recommendation based on the song name.🤷‍♂️",
        "3) Recommendation based on uploading an audio file.😎",
    ],
)

# =====================================================
#  METHOD 1: Genre + Mood based recommendation
# =====================================================
if method.startswith("1"):
    st.subheader("Recommendation based on Genre + Mood.")

    selected_genre = st.selectbox("Select Genre", genres)
    selected_mood = st.selectbox("Select Mood", moods)

    if st.button("Get Recommendations"):
        # 👉 direct metadata se filter
        mask = (df["genre"] == selected_genre) & (df["mood"] == selected_mood)
        recs = df.loc[mask, ["filepath", "genre", "mood"]].head(10)

        st.subheader("Recommended Songs")

        # agar tumhare paas show_recommendations_with_player() hai:
        try:
            show_recommendations_with_player(recs)
        except NameError:
            # agar abhi sirf table dikhani ho
            st.dataframe(recs.reset_index(drop=True))


# =====================================================
#  METHOD 2: Song name based recommendation
# =====================================================
elif method.startswith("2"):
    st.subheader("Recommendation based on the song name.")

    query = st.text_input(
        "Enter song name (file name for e.g. blues.00012, rock.00023, pop.00045):"
    )

    if st.button("Search & Recommend"):
        if not query.strip():
            st.warning("Please enter a song name.")
        else:
            genre, mood, recs = recommend_by_title(query.strip())

            # recommend_by_title agar song na mile to
            # genre me error message return karta hai, mood = None
            if isinstance(genre, str) and mood is None:
                st.error(genre)
            else:
                st.subheader(f"Predicted Genre: {genre}")
                st.subheader(f"Predicted Mood: {mood}")
                st.subheader("Similar Songs (from dataset)")
                st.dataframe(recs.reset_index(drop=True))


# =====================================================
#  METHOD 3: MP3 / WAV upload based recommendation
# =====================================================
else:
    st.subheader("Recommendation based on uploading an audio file.")

    uploaded_file = st.file_uploader("Upload .mp3 or .wav file", type=["mp3", "wav"])

    if uploaded_file:
        # uploaded song ko temp file ke रूप में save karo
        with open("uploaded_song.wav", "wb") as f:
            f.write(uploaded_file.getbuffer())

        st.success("File uploaded successfully!")

        if st.button("Analyze & Recommend"):
            with st.spinner("Extracting features & finding similar songs..."):
                genre, mood, recs = recommend_from_file("uploaded_song.wav")

            st.subheader(f"Predicted Genre: {genre}")
            st.subheader(f"Predicted Mood: {mood}")
            st.subheader("Similar Songs (from dataset)")
            st.dataframe(recs.reset_index(drop=True))