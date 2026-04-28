import pandas as pd
import pickle
import json
from sklearn.metrics import accuracy_score, f1_score

test = pd.read_csv("data/processed/test.csv")
X = test.drop("target", axis=1)
y = test["target"]

with open("models/model.pkl", "rb") as f:
    model = pickle.load(f)

preds = model.predict(X)
metrics = {
    "accuracy": accuracy_score(y, preds),
    "f1_macro": f1_score(y, preds, average="macro"),
}

with open("metrics.json", "w") as f:
    json.dump(metrics, f, indent=2)