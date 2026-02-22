import pandas as pd
import requests

test_df = pd.read_csv(r"C:\Users\patel\Downloads\test.csv")

# Remove unwanted columns
test_df = test_df.loc[:, ~test_df.columns.str.contains("Unnamed")]

possible_labels = ["Activity", "activity", "label", "target"]

label_column = None
for col in possible_labels:
    if col in test_df.columns:
        label_column = col
        break

if label_column is None:
    raise Exception("No label column found in test.csv")

# =========================
# FINAL FIX HERE
# =========================
X_test = test_df.drop([label_column, "subject"], axis=1)

sample = X_test.iloc[100].tolist()

print("Feature count:", len(sample))

response = requests.post(
    "http://127.0.0.1:8000/predict",
    json={"features": sample}
)

print(response.json())