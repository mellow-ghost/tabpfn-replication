import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from data import DATASETS, load

rows = []
fig, axes = plt.subplots(2, 3, figsize=(12, 6))
for ax, name in zip(axes.ravel(), DATASETS):
    X, y = load(name)
    counts = y.value_counts().sort_index()
    ax.bar(counts.index.astype(str), counts.values)
    ax.set_title(name)
    ax.set_xlabel("Class")
    ax.set_ylabel("Number of samples")
    rows.append({
        "dataset": name, "openml_id": DATASETS[name],
        "rows": len(X), "features": X.shape[1],
        "classes": y.nunique(),
        "majority_share": round(counts.max() / len(y), 3),
    })
plt.tight_layout()
plt.savefig("figures/class_balance.png", dpi=300)
table = pd.DataFrame(rows)
table.to_csv("results/datasets_table.csv", index=False)
print(table)