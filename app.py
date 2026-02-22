from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import streamlit as st

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "activity_model.pkl"
DEFAULT_DATA_PATH = BASE_DIR / "test.csv"
POSSIBLE_LABELS = ["Activity", "activity", "label", "target"]


@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)


@st.cache_data
def load_data(uploaded_file):
    if uploaded_file is not None:
        dataframe = pd.read_csv(uploaded_file)
    elif DEFAULT_DATA_PATH.exists():
        dataframe = pd.read_csv(DEFAULT_DATA_PATH)
    else:
        return None
    return dataframe.loc[:, ~dataframe.columns.str.contains("Unnamed")]


def detect_label_column(dataframe):
    for column in POSSIBLE_LABELS:
        if column in dataframe.columns:
            return column
    return None


st.title("Human Activity Recognition System")
st.write("Machine Learning Behavioral Intelligence Demo")

model = load_model()
uploaded_file = st.file_uploader(
    "Upload test CSV (optional if test.csv exists in project folder)",
    type=["csv"],
)
df = load_data(uploaded_file)

if df is None:
    st.info("No dataset found. Upload a CSV to continue.")
    st.stop()

label_column = detect_label_column(df)
drop_columns = [
    column
    for column in [label_column, "subject"]
    if column is not None and column in df.columns
]
X = df.drop(columns=drop_columns)

if X.shape[1] != model.n_features_in_:
    st.error(
        f"Feature mismatch: model expects {model.n_features_in_}, "
        f"but input has {X.shape[1]}."
    )
    st.stop()

if st.button("Generate Random Sensor Sample"):
    sample = X.sample(1).iloc[0].values.reshape(1, -1)
    prediction = model.predict(sample)
    probabilities = model.predict_proba(sample)
    confidence = float(np.max(probabilities))

    st.subheader("Prediction Result")
    st.write("Predicted Activity:", prediction[0])
    st.write("Confidence:", round(confidence, 3))

st.write("Dataset Shape:", df.shape)
st.write("Feature Count:", model.n_features_in_)
