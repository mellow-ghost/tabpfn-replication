import json
from pathlib import Path

from sklearn.model_selection import RandomizedSearchCV, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier

from data import SEED
from preprocess import make_preprocessor


CONFIG_PATH = Path("config/model_search.json")


def _load_search_config():
    with CONFIG_PATH.open(encoding="utf-8") as config_file:
        return json.load(config_file)


def make_tabpfn(**overrides):
    """TabPFN v2, the model evaluated in Hollmann et al. (Nature, 2025).

    The installed package defaults to a newer TabPFN release, so the version
    is pinned explicitly to keep this a replication of the published model.
    """
    from tabpfn import TabPFNClassifier
    from tabpfn.constants import ModelVersion

    return TabPFNClassifier.create_default_for_version(
        ModelVersion.V2, random_state=SEED, **overrides
    )


def make_xgboost_pipeline():
    from xgboost import XGBClassifier

    return Pipeline([
        ("prep", make_preprocessor()),
        ("clf", XGBClassifier(
            random_state=SEED,
            n_jobs=1,
            tree_method="hist",
            verbosity=0,
        )),
    ])


def make_xgboost(n_iter=None):
    config = _load_search_config()
    search = config["search"]
    pipeline = make_xgboost_pipeline()
    distributions = {
        f"clf__{name}": values
        for name, values in config["xgboost"].items()
    }
    return RandomizedSearchCV(
        pipeline,
        distributions,
        n_iter=n_iter or search["n_iter"],
        scoring=search["scoring"],
        cv=StratifiedKFold(
            n_splits=search["inner_folds"],
            shuffle=True,
            random_state=search["random_state"],
        ),
        random_state=search["random_state"],
        n_jobs=search["n_jobs"],
        refit=True,
    )


def make_random_forest_pipeline():
    return Pipeline([
        ("prep", make_preprocessor()),
        ("clf", RandomForestClassifier(
            random_state=SEED,
            n_jobs=1,
        )),
    ])


def make_random_forest(n_iter=None):
    config = _load_search_config()
    search = config["search"]
    pipeline = make_random_forest_pipeline()
    distributions = {
        f"clf__{name}": values
        for name, values in config["random_forest"].items()
    }
    return RandomizedSearchCV(
        pipeline,
        distributions,
        n_iter=n_iter or search["n_iter"],
        scoring=search["scoring"],
        cv=StratifiedKFold(
            n_splits=search["inner_folds"],
            shuffle=True,
            random_state=search["random_state"],
        ),
        random_state=search["random_state"],
        n_jobs=search["n_jobs"],
        refit=True,
    )
