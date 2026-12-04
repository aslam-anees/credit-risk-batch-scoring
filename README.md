# Credit risk batch scoring

A production ML engineering case study using the corrected South German Credit dataset. A batch job assigns historical loan records to a standard queue, a risk-review queue, or a data-quality review queue. It never makes a credit approval decision. The fitted forest and its preprocessing are bundled together so scoring needs neither outcome labels nor a copy of the training data.

## Reproduce the run

From the repository root, with Python 3.12 on macOS or Linux:

```sh
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m pip check

python -m src.data_pipeline --example-out runs/holdout.csv
python -m src.train
python -m serving.predict_batch --artifact artifacts/credit-risk.joblib \
  --input examples/input.csv --output runs/demo-scored.csv
python -m unittest discover -s tests -v
```

The first data command downloads the official UCI archive and verifies the source file against the pinned SHA-256. A verified local copy can be provided with `--source`. Training writes the trusted Joblib bundle to `artifacts/` and the evaluation to `runs/evaluation.json`. The label-free holdout CSV can also exercise the scorer.

The prior project fixed the seed-42 stratified 800/200 split, model family, hyperparameters, and 0.20 threshold before its held-out evaluation. This case study reproduces that experiment and uses the same test outcomes as a retrospective check. The full model-family audit reruns five outer and three inner stratified folds on the 800 development rows.

```sh
python -m src.validate_selection
python -m serving.benchmark --artifact artifacts/credit-risk.joblib \
  --input runs/holdout.csv --output runs/benchmark.json
python -m serving.monitor --artifact artifacts/credit-risk.joblib --input runs/holdout.csv
```

Run the benchmark in isolation for comparative timings. It uses 101 measured warm batches and 11 newly launched CLI processes per size, with repeat rows and fresh identifiers solely to vary workload. The tracked [evidence](evidence/) contains the aggregate results from the report run. Current machine timings will vary.

## Batch contract

The input is a UTF-8 CSV with the exact column set shown in [the example](examples/input.csv). Column order may vary. Each batch needs 1–100,000 rows, unique IDs of 1–64 ASCII letters, digits, dots, underscores or hyphens starting with a letter or digit, and 17 unsigned-integer predictors. `duration` is in months (1–1200) and `amount` is the transformed historical source value (1–10,000,000). The other 15 values are source category codes (0–999 at the transport boundary). A categorical code absent from training, or a valid number outside the observed training range, produces a data-quality review and an explanatory flag. Blank cells, malformed CSVs, and out-of-bound values reject the whole file. See the UCI code table for category meanings.

The output preserves the IDs and their order and contains `risk_score`, `route`, `quality_flags`, and `model_id`. The score is a historical ranking signal, and the 0.20 cutoff applies only to rows with no quality flags. The demo CSV is synthetic. The score on a data-quality row is diagnostic, and its route takes precedence.

| Exit | Meaning | Action |
| --- | --- | --- |
| 0 | Batch published | Consume the output for this run ID |
| 2 | Invalid input | Quarantine the file, correct the feed and replay |
| 3 | Model missing or incompatible | Validate the approved artifact or use the last known good release |
| 4 | Scoring or output failure | Alert, retain the input and retry under the same release |

The command logs JSON to stderr. Each successful output is published by atomic replacement. Schedule batches with unique run-specific paths and acknowledge a file only after exit 0. Give the scorer read access to operator-verified model bundles only, since Joblib deserialization executes trusted Python objects.

## Results and limits

On 200 previously held-out records (60 bad), the forest achieved AP 0.6645 versus 0.3000 for the prior baseline. The 0.20 cutoff found 56 of 60 bad credits and flagged 82 of 140 good credits. Under the illustrative loss of 5 units per miss and 1 per false flag, the cost was 102 versus 195 at 0.50, at the cost of sending 69% of records to review.

The monitoring command reports PSI for numeric fields, categories and scores, plus the share routed to review and the novel-category rate. The saved score reference comes from out-of-fold development predictions. Flag PSI at 0.10 and investigate repeated breaches at 0.25 with sufficient volume. Confirm sustained degradation against matured outcomes before evaluating a replacement model. The experiment uses an old, oversampled, approved-loan cohort. Operational acceptance requires a representative contemporary dataset, a capacity check and a fairness assessment.

## Code and data

| Path | Purpose |
| --- | --- |
| `src/data_pipeline.py` | Official data fetch, checksum and frozen partition |
| `src/train.py`, `src/validate_selection.py`, `src/evaluate.py` | Model, selection audit and metrics |
| `serving/predict_batch.py` | Batch validation, inference and output |
| `serving/benchmark.py`, `serving/monitor.py` | Runtime profiling and drift measurement |
| `tests/`, `examples/`, `evidence/` | CLI checks, synthetic input and aggregate results |

Data source is [South German Credit, UCI Machine Learning Repository](https://doi.org/10.24432/C5QG88), donated by Ulrike Grömping under CC BY 4.0. No raw dataset, model binary, report, or student identifier is included in this repository.
