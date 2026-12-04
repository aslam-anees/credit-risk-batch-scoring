"""Reproduce the original model-family comparison using development rows only."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV, StratifiedKFold, cross_val_predict
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, KBinsDiscretizer, OneHotEncoder, StandardScaler
from threadpoolctl import threadpool_limits

from src.data_pipeline import CATEGORICAL, FEATURES, NUMERIC, SEED, SOURCE, load_source, split_source
from src.evaluate import metrics, select_threshold
from src.train import MODEL_PARAMS, THRESHOLD, forest_pipeline


def preprocessor(mode="raw", bins=4, scale=True):
    steps = []
    if mode in ("raw", "both"):
        steps.append(("numeric_raw", StandardScaler() if scale else "passthrough", NUMERIC))
    if mode == "log":
        steps.append(("numeric_log", Pipeline([
            ("log1p", FunctionTransformer(np.log1p, feature_names_out="one-to-one")),
            ("scale", StandardScaler()),
        ]), NUMERIC))
    if mode in ("bins", "both"):
        steps.append(("quantile_bins", KBinsDiscretizer(
            n_bins=bins, encode="onehot-dense", strategy="quantile",
            quantile_method="averaged_inverted_cdf", subsample=None,
        ), NUMERIC))
    steps.append(("categories", OneHotEncoder(handle_unknown="ignore", sparse_output=False), CATEGORICAL))
    return ColumnTransformer(steps)


def search_specs():
    representations = [("raw", 4), ("log", 4)] + [
        (mode, bins) for mode in ("bins", "both") for bins in (3, 4, 5)
    ]
    lr = Pipeline([("prepare", preprocessor()), ("model", LogisticRegression(max_iter=3000, random_state=SEED))])
    gb = Pipeline([
        ("prepare", preprocessor(scale=False)),
        ("model", GradientBoostingClassifier(min_samples_leaf=5, subsample=0.8, random_state=SEED)),
    ])
    return {
        "Logistic Regression": (lr, [
            {"prepare": [preprocessor(mode, bins)], "model__C": [0.03, 0.1, 1],
             "model__class_weight": [None, "balanced"]} for mode, bins in representations
        ]),
        "Random Forest": (forest_pipeline(), {
            "model__max_depth": [4, 8], "model__min_samples_leaf": [1, 5],
            "model__class_weight": [None, "balanced"],
        }),
        "Gradient Boosting": (gb, {
            "model__n_estimators": [100, 200], "model__learning_rate": [0.05, 0.1],
            "model__max_depth": [1, 2],
        }),
    }


def fit_search(model, grid, X, y, folds):
    return GridSearchCV(
        clone(model), grid, scoring="average_precision", cv=folds,
        n_jobs=1, refit=True, error_score="raise",
    ).fit(X, y)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=SOURCE)
    parser.add_argument("--output", type=Path, default=Path("runs/nested_selection.csv"))
    args = parser.parse_args()
    frame = load_source(args.source)
    dev, _ = split_source(frame)
    X = frame.loc[dev, FEATURES].reset_index(drop=True)
    y = frame.loc[dev, "bad_credit"].to_numpy()
    specs = search_specs()
    outer = StratifiedKFold(5, shuffle=True, random_state=SEED)
    rows = []
    with threadpool_limits(limits=1):
        for name, (model, grid) in specs.items():
            for fold, (fit, valid) in enumerate(outer.split(X, y), 1):
                fit_X, fit_y = X.iloc[fit], y[fit]
                inner = StratifiedKFold(3, shuffle=True, random_state=100 + fold)
                search = fit_search(model, grid, fit_X, fit_y, inner)
                candidate = search.best_estimator_
                scores = cross_val_predict(candidate, fit_X, fit_y, cv=inner, method="predict_proba")[:, 1]
                threshold, _ = select_threshold(fit_y, scores)
                result = metrics(y[valid], candidate.predict_proba(X.iloc[valid])[:, 1], threshold)
                rows.append({"family": name, "fold": fold, **result})
                print(f"{name}, outer fold {fold}: AP {result['ap']:.4f}", flush=True)

        fold_results = pd.DataFrame(rows)
        comparison = fold_results.groupby("family", sort=False).agg(
            mean_ap=("ap", "mean"), sd_ap=("ap", "std"), cost=("cost", "sum")
        )
        chosen = comparison.mean_ap.idxmax()
        lr = comparison.loc["Logistic Regression"]
        if comparison.loc[chosen, "mean_ap"] - lr.mean_ap <= 0.01 and lr.cost <= comparison.loc[chosen, "cost"]:
            chosen = "Logistic Regression"
        if chosen != "Random Forest":
            raise ValueError(f"Unexpected family selected: {chosen}")
        inner = StratifiedKFold(3, shuffle=True, random_state=SEED)
        forest, grid = specs[chosen]
        candidate = fit_search(forest, grid, X, y, inner).best_estimator_
        actual = candidate.named_steps["model"].get_params()
        if any(actual[key] != value for key, value in MODEL_PARAMS.items()):
            raise ValueError("Selected parameters do not match the frozen model")
        scores = cross_val_predict(candidate, X, y, cv=outer, method="predict_proba")[:, 1]
        if select_threshold(y, scores)[0] != THRESHOLD:
            raise ValueError("Selected threshold does not match the frozen threshold")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    comparison.to_csv(args.output)
    fold_results.to_csv(args.output.with_name("nested_fold_metrics.csv"), index=False)
    print(comparison.round(4).to_string())


if __name__ == "__main__":
    main()
