import openml
import pandas as pd
from pathlib import Path
from sklearn.model_selection import train_test_split

DATASETS = {
    "diabetes": 37,
    "vehicle": 54,
    "credit-g": 31,
    "bank-marketing": 1461,
    "spambase": 44,
    "segment": 40984,   
}
MAX_ROWS = 10000
SEED = 42
RAW = Path("data/raw")

def download_all():
    RAW.mkdir(parents=True, exist_ok=True)
    for name, did in DATASETS.items():
        ds = openml.datasets.get_dataset(did)
        X, y, _, _ = ds.get_data(target=ds.default_target_attribute)
        df = X.copy()
        df["target"] = y.values
        if len(df) > MAX_ROWS:
            df, _ = train_test_split(df, train_size=MAX_ROWS,
                                     stratify=df["target"], random_state=SEED)
        df.to_csv(RAW / f"{name}.csv", index=False)
        print(name, df.shape)

def load(name):
    df = pd.read_csv(RAW / f"{name}.csv")
    y = df.pop("target")
    return df, y

if __name__ == "__main__":
    download_all()