"""Compare one valid batch with the saved training distributions."""
import argparse
import json
from pathlib import Path

import numpy as np

from serving.predict_batch import load_model, read_records, score_records

MIN_VOLUME = 200


def psi(reference_counts, current_counts):
    # Half a pseudocount per bin keeps absent categories finite.
    p = np.asarray(reference_counts, dtype=float) + 0.5
    q = np.asarray(current_counts, dtype=float) + 0.5
    p /= p.sum()
    q /= q.sum()
    return float(np.sum((q - p) * np.log(q / p)))


def numeric_psi(profile, values):
    counts, _ = np.histogram(values, bins=[-np.inf, *profile["edges"], np.inf])
    return psi(profile["counts"], counts)


def measure(bundle, ids, frame):
    output = score_records(bundle, ids, frame)
    reference = bundle["reference"]
    fields = {name: numeric_psi(profile, frame[name]) for name, profile in reference["numeric"].items()}
    for name, baseline in reference["categorical"].items():
        current = frame[name].value_counts()
        observed = [int(current.get(code, 0)) for code in baseline]
        unknown = len(frame) - sum(observed)
        fields[name] = psi([*baseline.values(), 0], [*observed, unknown])
    fields["risk_score"] = numeric_psi(reference["score"], output.risk_score)
    enough = len(frame) >= MIN_VOLUME
    return {
        "model_id": bundle["model_id"], "records": len(frame), "volume_ok": enough,
        "psi": dict(sorted(fields.items(), key=lambda pair: -pair[1])),
        "review_rate": float(output.route.ne("standard_queue").mean()),
        "novel_category_rate": float(output.quality_flags.str.contains("unseen:", regex=False).mean()),
        "quality_route_rate": float(output.route.eq("review_data_quality").mean()),
        "investigate": [name for name, value in fields.items() if enough and value >= 0.10],
        "candidate_alerts": [name for name, value in fields.items() if enough and value >= 0.25],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--artifact", type=Path, required=True)
    parser.add_argument("--input", type=Path, required=True)
    args = parser.parse_args()
    bundle = load_model(args.artifact)
    ids, frame = read_records(args.input)
    print(json.dumps(measure(bundle, ids, frame), indent=2))


if __name__ == "__main__":
    main()
