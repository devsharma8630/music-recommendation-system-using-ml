import pandas as pd

# CSV file ko read kar rahe hain
data = pd.read_csv("dataset/metadata.csv")

# Total columns count kar rahe hain
print("Total columns:", len(data.columns))
