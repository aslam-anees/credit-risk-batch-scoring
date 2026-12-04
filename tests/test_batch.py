"""Test the complete submission CLI against the trained pipeline."""
import csv
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest

import numpy as np
import pandas as pd

from serving.monitor import measure, psi
from serving.predict_batch import load_model, read_records
from src.data_pipeline import INPUT_COLUMNS

ARTIFACT = Path(os.environ.get("CREDIT_ARTIFACT", "artifacts/credit-risk.joblib"))
VALID = Path("examples/input.csv")
RECORD = VALID.read_text().splitlines()[1].split(",")


class BatchTests(unittest.TestCase):
    def setUp(self):
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.directory = Path(temporary.name)
        self.output = self.directory / "scored.csv"

    def run_batch(self, input_path=VALID, artifact=ARTIFACT):
        return subprocess.run(
            [sys.executable, "-m", "serving.predict_batch", "--artifact", str(artifact),
             "--input", str(input_path), "--output", str(self.output)],
            capture_output=True, text=True,
        )

    def inputs(self, rows, columns=INPUT_COLUMNS):
        path = self.directory / "input.csv"
        with path.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.writer(handle)
            writer.writerow(columns)
            writer.writerows(rows)
        return path

    def test_ids_scores_and_quality_routing(self):
        run = self.run_batch()
        self.assertEqual(run.returncode, 0, run.stderr)
        output = pd.read_csv(self.output)
        ids, features = read_records(VALID)
        bundle = load_model(ARTIFACT)
        self.assertEqual(output.record_id.tolist(), ids)
        np.testing.assert_allclose(output.risk_score, bundle["pipeline"].predict_proba(features)[:, 1], rtol=0, atol=1e-12)
        self.assertEqual(output.route.tolist(), ["standard_queue", "review_risk", "review_data_quality"])
        self.assertIn("unseen:status", output.quality_flags.iloc[2])
        self.assertIn("outside_training_range:amount", output.quality_flags.iloc[2])

    def test_invalid_missing_duplicate_and_malformed(self):
        self.output.write_text("previous successful batch\n")
        cases = {
            "empty": [],
            "missing_value": [RECORD[:3] + [""] + RECORD[4:]],
            "non_integer": [RECORD[:2] + ["inf"] + RECORD[3:]],
            "numeric_bound": [RECORD[:2] + ["1201"] + RECORD[3:]],
            "duplicate": [RECORD, RECORD],
            "invalid_id": [["=7"] + RECORD[1:]],
            "ragged": [RECORD[:-1]],
        }
        for case, rows in cases.items():
            with self.subTest(case=case):
                result = self.run_batch(self.inputs(rows))
                self.assertEqual(result.returncode, 2, result.stderr)
                self.assertEqual(self.output.read_text(), "previous successful batch\n")
        result = self.run_batch(self.inputs([RECORD + ["0"]], INPUT_COLUMNS + ["bad_credit"]))
        self.assertEqual(result.returncode, 2, result.stderr)

    def test_missing_and_unreadable_artifact(self):
        broken = self.directory / "broken.joblib"
        broken.write_bytes(b"broken artifact")
        for artifact in (broken, self.directory / "missing.joblib"):
            with self.subTest(artifact=artifact):
                result = self.run_batch(artifact=artifact)
                self.assertEqual(result.returncode, 3, result.stderr)
                self.assertFalse(self.output.exists())

    def test_publish_failure(self):
        self.output.mkdir()
        result = self.run_batch()
        self.assertEqual(result.returncode, 4, result.stderr)
        self.assertTrue(self.output.is_dir())
        self.assertEqual(list(self.directory.iterdir()), [self.output])

    def test_monitor_mask_and_shift(self):
        self.assertAlmostEqual(psi([4, 4], [4, 4]), 0)
        ids, batch = read_records(VALID)
        bundle = load_model(ARTIFACT)
        self.assertFalse(measure(bundle, ids, batch)["volume_ok"])
        frame = pd.concat([batch.iloc[[0]]] * 200, ignore_index=True)
        frame["amount"] = 9_000_000
        ids = [str(i) for i in range(200)]
        metrics = measure(bundle, ids, frame)
        self.assertIn("amount", metrics["candidate_alerts"])
        self.assertEqual(metrics["quality_route_rate"], 1.0)


if __name__ == "__main__":
    unittest.main()
