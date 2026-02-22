import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report
import joblib

# Load dataset
train_df = pd.read_csv(r"C:\Users\patel\Downloads\train.csv")
test_df = pd.read_csv(r"C:\Users\patel\Downloads\test.csv")

# Remove unwanted index columns
train_df = train_df.loc[:, ~train_df.columns.str.contains("Unnamed")]
test_df = test_df.loc[:, ~test_df.columns.str.contains("Unnamed")]

print("Dataset shape:", train_df.shape)

# Detect label column
possible_labels = ["Activity", "activity", "label", "target"]

label_column = None
for col in possible_labels:
    if col in train_df.columns:
        label_column = col
        break

if label_column is None:
    raise Exception("No label column found")

print("Label column:", label_column)

# =========================
# FINAL FIX HERE
# =========================
X_train = train_df.drop([label_column, "subject"], axis=1)
y_train = train_df[label_column]

X_test = test_df.drop([label_column, "subject"], axis=1)
y_test = test_df[label_column]

print("Feature count:", X_train.shape[1])

# Train model
model = RandomForestClassifier()
model.fit(X_train, y_train)

# Evaluate
predictions = model.predict(X_test)

print(classification_report(y_test, predictions))

# Save model
joblib.dump(model, "activity_model.pkl")

print("Model saved")