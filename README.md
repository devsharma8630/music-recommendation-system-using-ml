# 🎵 Music Recommendation System using Machine Learning

A smart music recommendation system that predicts **genre & mood** from an audio file and recommends similar songs using machine learning.

---

## 🚀 Features

• Upload any song (MP3 / WAV)  
• Predicts Genre & Mood automatically  
• Recommends similar songs  
• Streamlit web interface  
• Works on GTZAN music dataset  

---

## 🛠 Technologies Used

- Python  
- Streamlit  
- Scikit-learn  
- Librosa  
- Pandas, Numpy  

---

## 📁 Project Structure

musicsystem/
│
├── dataset/
│   ├── blues/
│   ├── rock/
│   ├── pop/
│   └── metadata.csv
│
├── models/
│   ├── genre_model.joblib
│   ├── mood_model.joblib
│   └── scaler.joblib
│
├── extract_features.py
├── generate_features.py
├── train_models.py
├── recommend.py
├── app.py
├── requirements.txt
└── README.md

## How to run:
pip install -r requirements.txt
python generate_features.py
python train_models.py
python -m streamlit run app.py

---

## 🎯 Use Case

• Music apps  
• Mood-based playlist creation  
• Smart recommendation systems  

---

## 👨‍💻 Developed By

Dev Sharma  
B.Tech CSE Student  
