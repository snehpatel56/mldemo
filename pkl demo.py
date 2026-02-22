import joblib

model = joblib.load("activity_model.pkl")

print(model)
print(model.get_params())
print(model.feature_importances_)
print(model.classes_)


import pandas as pd

importance = pd.DataFrame({
    "Feature": range(len(model.feature_importances_)),
    "Importance": model.feature_importances_
})

print(importance.sort_values(by="Importance", ascending=False))