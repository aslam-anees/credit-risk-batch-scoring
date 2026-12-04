"""Validate a CSV, score it as one matrix, and publish results atomically."""
from collections import Counter
import argparse
import csv
import json
import logging
import os
from pathlib import Path
import re
import sys
import tempfile
from time import perf_counter

import joblib
import numpy as np
import pandas as pd

from src.data_pipeline import CATEGORICAL, FEATURES, INPUT_COLUMNS, NUMERIC

OUTPUT_COLUMNS = ["record_id", "risk_score", "route", "quality_flags", "model_id"]
LIMITS = {"duration": 1200, "amount": 10_000_000}
MAX_ROWS = 100_000
ID_PATTERN = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,63}")
INTEGER = re.compile(r"[0-9]{1,9}")
LOG = logging.getLogger("credit_batch")


class InputError(ValueError):
    pass


class ArtifactError(ValueError):
    pass


def load_model(path):
    """Load only operator-supplied artifacts from the trusted build directory."""
    try:
        bundle = joblib.load(path)
        compatible = (
            bundle["features"] == FEATURES and bundle["release"]["schema_version"] == 1
            and 0 < bundle["release"]["threshold"] < 1
            and bundle["pipeline"].classes_.tolist() == [0, 1]
            and set(bundle["supported_ranges"]) == set(NUMERIC)
            and set(bundle["reference"]["categorical"]) == set(CATEGORICAL)
        )
        if not compatible:
            raise ValueError("Unsupported model or schema")
    except Exception as exc:
        raise ArtifactError(f"Model unavailable or incompatible ({type(exc).__name__})") from exc
    return bundle


def read_records(path):
    ids, values, seen_ids = [], [], set()
    try:
        with Path(path).open(encoding="utf-8-sig", newline="") as stream:
            reader = csv.reader(stream, strict=True)
            header = next(reader, [])
            if len(header) != len(INPUT_COLUMNS) or set(header) != set(INPUT_COLUMNS):
                missing = sorted(set(INPUT_COLUMNS) - set(header))
                extra = len(set(header) - set(INPUT_COLUMNS))
                raise InputError(f"Invalid CSV header (missing={missing}, extra={extra}, duplicates={len(header) != len(set(header))})")
            id_index = header.index("record_id")
            field_indexes = [(name, header.index(name)) for name in FEATURES]
            for row in reader:
                if len(values) == MAX_ROWS:
                    raise InputError(f"Batch exceeds the {MAX_ROWS:,}-record limit")
                if len(row) != len(header):
                    raise InputError(f"Line {reader.line_num} has an incorrect number of fields")
                record_id = row[id_index]
                if ID_PATTERN.fullmatch(record_id) is None or record_id in seen_ids:
                    raise InputError(f"Line {reader.line_num} has an invalid or duplicate record_id")
                record = []
                for name, index in field_indexes:
                    field = row[index]
                    if INTEGER.fullmatch(field) is None:
                        raise InputError(f"Line {reader.line_num}, {name}: expected an unsigned integer")
                    number = int(field)
                    if name in LIMITS and not 1 <= number <= LIMITS[name]:
                        raise InputError(f"Line {reader.line_num}, {name}: outside accepted bounds")
                    if name in CATEGORICAL and number > 999:
                        raise InputError(f"Line {reader.line_num}, {name}: category outside accepted bounds")
                    record.append(number)
                ids.append(record_id)
                seen_ids.add(record_id)
                values.append(record)
    except (csv.Error, OSError, UnicodeError) as exc:
        raise InputError(f"Cannot read CSV ({type(exc).__name__})") from exc
    if not values:
        raise InputError("CSV has no data rows")
    return ids, pd.DataFrame(values, columns=FEATURES)


def score_records(bundle, ids, features):
    scores = bundle["pipeline"].predict_proba(features)[:, 1]
    if not np.isfinite(scores).all() or (scores < 0).any() or (scores > 1).any():
        raise ValueError("Model produced invalid scores")
    flags = [[] for _ in ids]
    for name, counts in bundle["reference"]["categorical"].items():
        for row in np.flatnonzero(~features[name].isin(counts).to_numpy()):
            flags[row].append(f"unseen:{name}")
    for name, (low, high) in bundle["supported_ranges"].items():
        for row in np.flatnonzero(~features[name].between(low, high).to_numpy()):
            flags[row].append(f"outside_training_range:{name}")
    threshold = bundle["release"]["threshold"]
    route = [
        "review_data_quality" if row_flags else "review_risk" if score >= threshold else "standard_queue"
        for row_flags, score in zip(flags, scores)
    ]
    output = pd.DataFrame({
        "record_id": ids, "risk_score": scores, "route": route,
        "quality_flags": ["|".join(row_flags) for row_flags in flags], "model_id": bundle["model_id"],
    })
    return output


def write_predictions(output, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        mode="w", dir=path.parent, encoding="utf-8", newline="", delete=False
    ) as handle:
        temporary = Path(handle.name)
        try:
            output.to_csv(handle, index=False)
            handle.flush()
            os.fsync(handle.fileno())
            handle.close()
            os.replace(temporary, path)
        finally:
            temporary.unlink(missing_ok=True)


def run_batch(bundle, input_path, output_path):
    started = perf_counter()
    ids, features = read_records(input_path)
    output = score_records(bundle, ids, features)
    write_predictions(output, output_path)
    return {
        "status": "ok", "model_id": bundle["model_id"], "records": len(ids),
        "duration_ms": round(1000 * (perf_counter() - started), 3),
        "routes": dict(Counter(output.route)),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--artifact", type=Path, required=True)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s", stream=sys.stderr)
    try:
        if args.output.resolve() in (args.input.resolve(), args.artifact.resolve()):
            raise InputError("Output must have a separate path from the input and model")
        started = perf_counter()
        bundle = load_model(args.artifact)
        load_ms = round(1000 * (perf_counter() - started), 3)
        LOG.info(json.dumps({**run_batch(bundle, args.input, args.output), "load_ms": load_ms}))
    except InputError as exc:
        LOG.error(json.dumps({"status": "invalid_input", "reason": str(exc)}))
        return 2
    except ArtifactError as exc:
        LOG.error(json.dumps({"status": "artifact_unavailable", "reason": str(exc)}))
        return 3
    except Exception as exc:
        LOG.error(json.dumps({"status": "scoring_or_write_failure", "error_type": type(exc).__name__}))
        return 4
    return 0


if __name__ == "__main__":
    sys.exit(main())
