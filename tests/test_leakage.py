
import json
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
PARQUET = ROOT / "data" / "processed" / "clean_students.parquet"
SPLITS = ROOT / "data" / "processed" / "splits.json"


def load_artifacts():
    assert PARQUET.exists(), "Run the audit script first"
    assert SPLITS.exists(), "splits.json is missing"

    frame = pd.read_parquet(PARQUET)

    with SPLITS.open("r", encoding="utf-8") as f:
        splits = json.load(f)

    return frame, splits


def test_student_ids_are_unique():
    frame, _ = load_artifacts()

    assert frame.student_id.is_unique
    assert len(frame) == 1275


def test_lockbox_and_dev_are_disjoint():
    _, splits = load_artifacts()

    dev = set(splits["dev"]["student_ids"])
    lockbox = set(splits["lockbox"]["student_ids"])

    assert dev.isdisjoint(lockbox)
    assert len(dev | lockbox) == 1275


def test_train_validation_are_disjoint():
    _, splits = load_artifacts()

    assert len(splits["cv"]["repeats"]) == 3

    for repeat in splits["cv"]["repeats"]:
        assert len(repeat["folds"]) == 5

        for fold in repeat["folds"]:
            train_ids = set(fold["train_student_ids"])
            val_ids = set(fold["val_student_ids"])

            assert train_ids.isdisjoint(val_ids)
            assert train_ids | val_ids == set(splits["dev"]["student_ids"])


def test_no_synthetic_records():
    frame, splits = load_artifacts()

    assert not frame["is_synthetic"].astype(bool).any()
    assert splits["augmentation_applied"] is False
    assert splits["synthetic_records_included"] is False
