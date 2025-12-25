import requests
import os

# Sample free songs (royalty-free short clips)
songs = {
    "rock": [
        "https://file-examples.com/storage/fe90e4d3d4d573b1bff2d51/2017/11/file_example_MP3_700KB.mp3"
    ],
    "pop": [
        "https://file-examples.com/storage/fe90e4d3d4d573b1bff2d51/2017/11/file_example_MP3_1MG.mp3"
    ]
}

os.makedirs("dataset/rock", exist_ok=True)
os.makedirs("dataset/pop", exist_ok=True)

for genre, urls in songs.items():
    for i, url in enumerate(urls, start=1):
        file_path = f"dataset/{genre}/{genre}{i}.mp3"
        print(f"⬇️ Downloading {file_path}")
        r = requests.get(url)
        with open(file_path, "wb") as f:
            f.write(r.content)

print("✅ Sample songs downloaded successfully!")
