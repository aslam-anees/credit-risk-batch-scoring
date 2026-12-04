"""Fetch the corrected UCI release and reproduce the original stratified split."""
from hashlib import sha256
from io import BytesIO
from pathlib import Path
from urllib.request import urlopen
from zipfile import ZipFile
import argparse
import json

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

URL = "https://archive.ics.uci.edu/static/public/573/south+german+credit+update.zip"
SOURCE = Path("data/SouthGermanCredit.asc")
SOURCE_HASH = "5f363343f356ca38a0236baab849e472846399b2176ccc5bd686483dd8a7562f"
SPLIT_HASH = "8f1c6b9c1d71b261504aa2d6052625954b3ee8f12503805d92f6664930c28251"
SEED = 42
SOURCE_NAMES = (
    "laufkont laufzeit moral verw hoehe sparkont beszeit rate famges buerge wohnzeit "
    "verm alter weitkred wohn bishkred beruf pers telef gastarb kredit"
).split()
COLUMNS = (
    "status duration credit_history purpose amount savings employment_duration "
    "installment_rate personal_status_sex other_debtors present_residence property "
    "age other_installment_plans housing number_credits job people_liable telephone "
    "foreign_worker credit_risk"
).split()
EXCLUDED = ["age", "personal_status_sex", "foreign_worker", "credit_risk"]
FEATURES = [name for name in COLUMNS if name not in EXCLUDED]
NUMERIC = ["duration", "amount"]
CATEGORICAL = [name for name in FEATURES if name not in NUMERIC]
INPUT_COLUMNS = ["record_id", *FEATURES]


def load_source(path=SOURCE):
    path = Path(path)
    if path.exists():
        raw = path.read_bytes()
    else:
        with urlopen(URL, timeout=30) as response:
            with ZipFile(BytesIO(response.read())) as archive:
                raw = archive.read("SouthGermanCredit.asc")
    if sha256(raw).hexdigest() != SOURCE_HASH:
        raise ValueError("UCI data checksum mismatch")
    frame = pd.read_csv(BytesIO(raw), sep=r"\s+")
    if frame.columns.tolist() != SOURCE_NAMES or frame.shape != (1000, 21):
        raise ValueError("Unexpected data structure")
    if frame.isna().any().any() or frame.duplicated().any():
        raise ValueError("Unexpected missing or duplicate source records")
    frame.columns = COLUMNS
    if frame.credit_risk.value_counts().to_dict() != {1: 700, 0: 300}:
        raise ValueError("Unexpected label counts")
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(raw)
    frame["bad_credit"] = 1 - frame.credit_risk
    return frame


def split_source(frame):
    dev, test = train_test_split(
        frame.index.to_numpy(), test_size=0.2, stratify=frame.bad_credit, random_state=SEED
    )
    dev_hash = sha256(np.asarray(dev, dtype="<i8").tobytes()).hexdigest()
    if dev_hash != SPLIT_HASH or len(set(dev) & set(test)):
        raise ValueError("Split does not match the documented experiment")
    cross_partition = frame.loc[np.r_[dev, test], FEATURES].duplicated().loc[test].sum()
    if cross_partition:
        raise ValueError("Duplicate feature vectors reach the held-out data")
    return dev, test


def records(frame):
    result = frame[FEATURES].copy()
    result.insert(0, "record_id", [f"row-{row + 1:04}" for row in frame.index])
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=SOURCE)
    parser.add_argument("--example-out", type=Path)
    args = parser.parse_args()
    frame = load_source(args.source)
    dev, test = split_source(frame)
    if args.example_out:
        args.example_out.parent.mkdir(parents=True, exist_ok=True)
        records(frame.loc[test]).to_csv(args.example_out, index=False)
    print(json.dumps({
        "rows": len(frame), "features": len(FEATURES),
        "development": len(dev), "test": len(test), "sha256": SOURCE_HASH,
    }))


if __name__ == "__main__":
    main()
