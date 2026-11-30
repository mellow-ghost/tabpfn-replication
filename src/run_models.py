import argparse

from data import DATASETS
from evaluate import evaluate
from models import make_random_forest, make_tabpfn, make_xgboost


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--datasets", nargs="+", choices=DATASETS)
    parser.add_argument(
        "--models",
        nargs="+",
        choices=("tabpfn", "xgboost", "random_forest"),
        default=("tabpfn", "xgboost", "random_forest"),
    )
    parser.add_argument("--folds", nargs="+", type=int)
    args = parser.parse_args()

    model_factories = {
        "tabpfn": make_tabpfn,
        "xgboost": make_xgboost,
        "random_forest": make_random_forest,
    }
    for dataset in args.datasets or DATASETS:
        for model_name in args.models:
            evaluate(
                model_name,
                model_factories[model_name],
                dataset,
                folds=set(args.folds) if args.folds else None,
            )
