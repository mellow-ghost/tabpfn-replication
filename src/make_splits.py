import json
from pathlib import Path
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import LabelEncoder
from data import DATASETS, load

Path("splits").mkdir(exist_ok=True)
for name in DATASETS:
    X, y = load(name)
    y = LabelEncoder().fit_transform(y)
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    splits = [{"train": tr.tolist(), "test": te.tolist()}
              for tr, te in skf.split(X, y)]
    with open(f"splits/{name}.json", "w") as f:
        json.dump(splits, f)
    print(name, "done")