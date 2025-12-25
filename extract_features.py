import numpy as np
import librosa

def extract_features_from_path(path, sr=22050, duration=30):
    try:
        y, sr = librosa.load(path, sr=sr, duration=duration)

        mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=20)
        chroma = librosa.feature.chroma_stft(y=y, sr=sr)
        spec_cent = librosa.feature.spectral_centroid(y=y, sr=sr)
        spec_bw = librosa.feature.spectral_bandwidth(y=y, sr=sr)
        rolloff = librosa.feature.spectral_rolloff(y=y, sr=sr)
        zcr = librosa.feature.zero_crossing_rate(y)
        rmse = librosa.feature.rms(y=y)
        mel = librosa.feature.melspectrogram(y=y, sr=sr, n_mels=2)  # ✅ new line
        tempo, _ = librosa.beat.beat_track(y=y, sr=sr)

        features = np.hstack([
            np.mean(mfcc, axis=1),          # 20
            np.mean(chroma, axis=1),        # 12
            np.mean(spec_cent),
            np.mean(spec_bw),
            np.mean(rolloff),
            np.mean(zcr),
            np.mean(rmse),
            np.mean(mel, axis=1),           # ✅ new (2)
            tempo
        ])

        return features

    except Exception as e:
        print(f"⚠️ Error extracting features from {path}: {e}")
        return np.zeros(40)
