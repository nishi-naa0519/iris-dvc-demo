import pandas as pd
import yaml
import pickle
import os
from sklearn.ensemble import RandomForestClassifier

with open("params.yaml") as f:
    params = yaml.safe_load(f)["train"]

train = pd.read_csv("data/processed/train.csv")
X = train.drop("target", axis=1)
y = train["target"]

model = RandomForestClassifier(
    n_estimators=params["n_estimators"],
    max_depth=params["max_depth"],
    random_state=params["random_state"],
)
model.fit(X, y)

os.makedirs("models", exist_ok=True)
with open("models/model.pkl", "wb") as f:
    pickle.dump(model, f)