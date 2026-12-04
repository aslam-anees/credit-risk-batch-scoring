"""Benchmark CSV read, validation, inference and atomic output on this host."""
import argparse
import json
from pathlib import Path
import platform
import subprocess
import sys
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from serving.predict_batch import load_model, read_records, run_batch

SIZES = (200, 2000, 10000)


def summarize(milliseconds, rows):
    p50, p95, p99 = np.percentile(milliseconds, [50, 95, 99])
    return {
        "runs": len(milliseconds), "rows_per_run": rows, "p50_ms": p50,
        "p95_ms": p95, "p99_ms": p99, "median_rows_per_second": rows * 1000 / p50,
    }


def bench_command(artifact, source, output):
    started = perf_counter()
    subprocess.run(
        [sys.executable, "-m", "serving.predict_batch", "--artifact", str(artifact),
         "--input", str(source), "--output", str(output)],
        check=True, capture_output=True, text=True,
    )
    return (perf_counter() - started) * 1000


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--artifact", type=Path, required=True)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--warm-runs", type=int, default=101)
    parser.add_argument("--cold-runs", type=int, default=11)
    args = parser.parse_args()
    if min(args.warm_runs, args.cold_runs) < 1:
        parser.error("Run counts must be positive")
    _, heldout = read_records(args.input)
    bundle = load_model(args.artifact)
    model = bundle["pipeline"]
    results = {
        "platform": platform.platform(), "machine": platform.machine(),
        "python": platform.python_version(), "model_id": bundle["model_id"], "batches": [],
    }
    if platform.system() == "Darwin":
        results["cpu"] = subprocess.check_output(
            ["sysctl", "-n", "machdep.cpu.brand_string"], text=True
        ).strip()
    with TemporaryDirectory(prefix="credit-benchmark-") as temp, threadpool_limits(limits=1):
        directory = Path(temp)
        for count in SIZES:
            source = directory / "input.csv"
            target = directory / "output.csv"
            sample = heldout.iloc[np.arange(count) % len(heldout)].copy()
            sample.insert(0, "record_id", [f"bench-{i:06d}" for i in range(count)])
            sample.to_csv(source, index=False)
            for _ in range(3):
                run_batch(bundle, source, target)
            warm = []
            for _ in range(args.warm_runs):
                started = perf_counter()
                run_batch(bundle, source, target)
                warm.append((perf_counter() - started) * 1000)
            cold = [bench_command(args.artifact, source, target) for _ in range(args.cold_runs)]
            result = {
                "warm_batch": summarize(warm, count),
                "new_process": summarize(cold, count),
            }
            results["batches"].append(result)
            print(json.dumps(result), flush=True)
        X = heldout.iloc[:200]
        vector, sequential = [], []
        model.predict_proba(X)
        for _ in range(5):
            started = perf_counter()
            expected = model.predict_proba(X)[:, 1]
            vector.append((perf_counter() - started) * 1000)
            started = perf_counter()
            predictions = np.concatenate([model.predict_proba(X.iloc[[i]])[:, 1] for i in range(len(X))])
            sequential.append((perf_counter() - started) * 1000)
            np.testing.assert_allclose(expected, predictions, atol=1e-12, rtol=0)
        results["model_only_200"] = {
            "repetitions": 5, "vector_p50_ms": np.median(vector),
            "row_by_row_p50_ms": np.median(sequential),
            "median_speedup": np.median(sequential) / np.median(vector),
        }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(results, indent=2) + "\n")


if __name__ == "__main__":
    main()
