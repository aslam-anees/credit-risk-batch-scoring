"""Refit the frozen credit model, serialize it, and reproduce held-out results."""
from hashlib import sha256
from importlib.metadata import version
from pathlib import Path
import argparse
import json
import os
import tempfile

import joblib
import numpy as np
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from threadpoolctl import threadpool_limits

from src.data_pipeline import CATEGORICAL, FEATURES, NUMERIC, SEED, SOURCE_HASH, SOURCE, SPLIT_HASH, load_source, split_source
from src.evaluate import bootstrap, metrics, pr_points, select_threshold

ARTIFACT = Path("artifacts/credit-risk.joblib")
THRESHOLD = 0.20
MODEL_PARAMS = {
    "n_estimators": 200, "max_depth": 8, "min_samples_leaf": 1,
    "max_features": "sqrt", "class_weight": None, "random_state": SEED, "n_jobs": 1,
}


def forest_pipeline():
    prepare = ColumnTransformer([
        ("numeric_raw", "passthrough", NUMERIC),
        ("categories", OneHotEncoder(handle_unknown="ignore", sparse_output=False), CATEGORICAL),
    ])
    return Pipeline([("prepare", prepare), ("model", RandomForestClassifier(**MODEL_PARAMS))])


def numeric_profile(values):
    inner = np.unique(np.quantile(values, np.arange(0.1, 1, 0.1)))
    edges = inner[(inner > np.min(values)) & (inner < np.max(values))].tolist()
    return {
        "edges": edges,
        "counts": np.histogram(values, bins=[-np.inf, *edges, np.inf])[0].tolist(),
    }


def build_reference(inputs, scores):
    return {
        "numeric": {name: numeric_profile(inputs[name].to_numpy()) for name in NUMERIC},
        "categorical": {
            name: {int(k): int(v) for k, v in inputs[name].value_counts().items()}
            for name in CATEGORICAL
        },
        "score": numeric_profile(scores),
    }


def write_artifact(bundle, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as handle:
        temporary = Path(handle.name)
    try:
        joblib.dump(bundle, temporary, compress=3)
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=SOURCE)
    parser.add_argument("--artifact", type=Path, default=ARTIFACT)
    parser.add_argument("--metrics", type=Path, default=Path("runs/evaluation.json"))
    parser.add_argument("--bootstrap", type=int, default=1000)
    args = parser.parse_args()
    if args.bootstrap < 1:
        parser.error("--bootstrap must be positive")
    frame = load_source(args.source)
    dev, test = split_source(frame)
    X = frame.loc[dev, FEATURES].reset_index(drop=True)
    y = frame.loc[dev, "bad_credit"].to_numpy()
    model = forest_pipeline()
    folds = StratifiedKFold(5, shuffle=True, random_state=SEED)
    with threadpool_limits(limits=1):
        development_scores = cross_val_predict(model, X, y, cv=folds, method="predict_proba")[:, 1]
        selected, threshold_table = select_threshold(y, development_scores)
        if selected != THRESHOLD:
            raise ValueError("Reproduced threshold differs from the frozen operating point")
        model.fit(X, y)
    reference = build_reference(X, development_scores)
    release = {
        "name": "sgc-rf-v1", "dataset_sha256": SOURCE_HASH, "split_sha256": SPLIT_HASH,
        "threshold": THRESHOLD, "model_params": MODEL_PARAMS,
        "scikit_learn": version("scikit-learn"), "schema_version": 1,
    }
    release_id = sha256(json.dumps(release, sort_keys=True).encode()).hexdigest()[:12]
    bundle = {
        "pipeline": model, "release": release, "model_id": f"sgc-rf-v1-{release_id}",
        "features": FEATURES, "reference": reference,
        "supported_ranges": {col: [int(X[col].min()), int(X[col].max())] for col in NUMERIC},
    }
    write_artifact(bundle, args.artifact)

    labels = frame.loc[test, "bad_credit"].to_numpy()
    scores = model.predict_proba(frame.loc[test, FEATURES])[:, 1]
    prior = np.full(len(test), y.mean())
    results = {
        "development": {"rows": len(y), "bad": int(y.sum()), "threshold_sweep": threshold_table},
        "test": {
            "rows": len(test), "bad": int(labels.sum()),
            "prior": metrics(labels, prior, 0.50), "always_review": metrics(labels, prior, 0.0),
            "default": metrics(labels, scores, 0.50),
            "selected": metrics(labels, scores, THRESHOLD),
            "intervals": bootstrap(labels, scores, THRESHOLD, args.bootstrap),
            "pr_curve": pr_points(labels, scores),
        },
        "model_id": bundle["model_id"], "artifact_bytes": args.artifact.stat().st_size,
        "artifact_sha256": sha256(args.artifact.read_bytes()).hexdigest(),
        "supported_ranges": bundle["supported_ranges"],
    }
    args.metrics.parent.mkdir(parents=True, exist_ok=True)
    args.metrics.write_text(json.dumps(results, indent=2) + "\n")
    print(f"Model {bundle['model_id']} saved to {args.artifact}")
    print(json.dumps(results["test"]["selected"], indent=2))


if __name__ == "__main__":
    main()
