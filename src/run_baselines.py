from sklearn.pipeline import Pipeline
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from data import DATASETS
from preprocess import make_preprocessor
from evaluate import evaluate

# Tuning: inner 3-fold validation, only on the training fold
INNER = StratifiedKFold(n_splits=3, shuffle=True, random_state=42)

def make_logreg():
    pipe = Pipeline([("prep", make_preprocessor(scale=True)),
                     ("clf", LogisticRegression(max_iter=2000))])
    grid = {"clf__C": [0.01, 0.1, 1, 10, 100]}
    return GridSearchCV(pipe, grid, cv=INNER, scoring="roc_auc_ovr", n_jobs=-1)

def make_knn():
    pipe = Pipeline([("prep", make_preprocessor(scale=True)),
                     ("clf", KNeighborsClassifier())])
    grid = {"clf__n_neighbors": [1, 3, 5, 7, 11, 15, 21, 31],
            "clf__weights": ["uniform", "distance"]}
    return GridSearchCV(pipe, grid, cv=INNER, scoring="roc_auc_ovr", n_jobs=-1)

if __name__ == "__main__":
    for d in DATASETS:
        evaluate("logreg", make_logreg, d)
        evaluate("knn", make_knn, d)