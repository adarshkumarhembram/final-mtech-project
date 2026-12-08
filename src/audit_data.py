
"""Stage 1 data audit and leakage-safe student-level splits."""

import argparse
import itertools
import logging
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import StratifiedKFold, train_test_split

from .utils import (
    build_student_frame,
    configure_logging,
    load_json_records,
    sha256_file,
    write_json,
)

LOGGER = logging.getLogger("stage1.audit")


def duplicate_audit(frame, threshold=0.92):
    exact_groups = []

    for text, group in frame.groupby("text", sort=False):
        if len(group) > 1:
            exact_groups.append({
                "student_ids": group.student_id.tolist(),
                "text_length": len(text),
            })

    vectorizer = TfidfVectorizer(
        analyzer="char",
        ngram_range=(2, 5),
        min_df=1,
    )

    matrix = vectorizer.fit_transform(frame["text"].fillna(""))
    similarities = (matrix @ matrix.T).tocoo()

    exact_pairs = {
        frozenset(pair)
        for group in exact_groups
        for pair in itertools.combinations(group["student_ids"], 2)
    }

    near_pairs = []

    for i, j, score in zip(
        similarities.row,
        similarities.col,
        similarities.data,
    ):
        if i < j and score >= threshold:
            id_a = str(frame.iloc[i].student_id)
            id_b = str(frame.iloc[j].student_id)

            if frozenset([id_a, id_b]) not in exact_pairs:
                near_pairs.append({
                    "student_id_a": id_a,
                    "student_id_b": id_b,
                    "cosine_similarity": round(float(score), 6),
                })

    near_pairs.sort(
        key=lambda x: x["cosine_similarity"],
        reverse=True,
    )

    return {
        "exact_duplicate_text_groups": exact_groups,
        "exact_duplicate_text_group_count": len(exact_groups),
        "near_duplicate_pairs": near_pairs,
        "near_duplicate_pair_count": len(near_pairs),
        "threshold": threshold,
        "method": "Character TF-IDF 2-5 grams cosine similarity",
    }


def make_splits(frame):
    indices = np.arange(len(frame))

    dev_idx, lockbox_idx = train_test_split(
        indices,
        test_size=0.15,
        random_state=0,
        stratify=frame["strata"],
    )

    dev = frame.iloc[dev_idx].reset_index(drop=True)
    lockbox = frame.iloc[lockbox_idx].reset_index(drop=True)

    repeats = []

    for repeat in range(3):
        splitter = StratifiedKFold(
            n_splits=5,
            shuffle=True,
            random_state=repeat,
        )

        folds = []

        for fold, (train_idx, val_idx) in enumerate(
            splitter.split(dev, dev["strata"]),
            start=1,
        ):
            train_ids = dev.iloc[train_idx].student_id.astype(str).tolist()
            val_ids = dev.iloc[val_idx].student_id.astype(str).tolist()

            assert set(train_ids).isdisjoint(val_ids)

            folds.append({
                "fold": fold,
                "train_student_ids": train_ids,
                "val_student_ids": val_ids,
            })

        repeats.append({
            "repeat": repeat,
            "random_state": repeat,
            "folds": folds,
        })

    dev_ids = dev.student_id.astype(str).tolist()
    lockbox_ids = lockbox.student_id.astype(str).tolist()

    assert set(dev_ids).isdisjoint(lockbox_ids)

    return {
        "protocol": "Student-level split",
        "stratification_key": "strata = y_phq * 2 + y_gad",
        "lockbox": {
            "test_size": 0.15,
            "random_state": 0,
            "student_ids": lockbox_ids,
        },
        "dev": {
            "student_ids": dev_ids,
        },
        "cv": {
            "n_splits": 5,
            "n_repeats": 3,
            "repeats": repeats,
        },
        "augmentation_applied": False,
        "synthetic_records_included": False,
    }


def length_stats(frame):
    lengths = frame["text"].str.len()

    return {
        "mean": round(float(lengths.mean()), 3),
        "median": float(lengths.median()),
        "min": int(lengths.min()),
        "max": int(lengths.max()),
        "percent_exceeding": {
            str(n): round(float((lengths > n).mean() * 100), 2)
            for n in [96, 128, 256, 512]
        },
    }


def create_report(frame, digest, duplicates, splits):
    stats = length_stats(frame)

    report = [
        "# Stage 1 Data Audit",
        "",
        "## Dataset",
        f"- Total students: {len(frame)}",
        f"- SHA-256: `{digest}`",
        "- One row per student",
        "- Unicode NFKC normalization applied",
        "- Short answers retained",
        "- No synthetic records",
        "",
        "## Utterance count",
        f"- Minimum: {frame.utterance_count.min()}",
        f"- Maximum: {frame.utterance_count.max()}",
        f"- Distribution: {dict(Counter(frame.utterance_count))}",
        "",
        "## Text length statistics",
        f"- Mean: {stats['mean']}",
        f"- Median: {stats['median']}",
        f"- Minimum: {stats['min']}",
        f"- Maximum: {stats['max']}",
        f"- Percentage >96: {stats['percent_exceeding']['96']}%",
        f"- Percentage >128: {stats['percent_exceeding']['128']}%",
        f"- Percentage >256: {stats['percent_exceeding']['256']}%",
        f"- Percentage >512: {stats['percent_exceeding']['512']}%",
        "",
        "## Labels",
        f"- PHQ binary: {frame.y_phq.value_counts().to_dict()}",
        f"- GAD binary: {frame.y_gad.value_counts().to_dict()}",
        f"- PHQ severity: {frame.phq_severity.value_counts().to_dict()}",
        f"- GAD severity: {frame.gad_severity.value_counts().to_dict()}",
        "",
        "## Duplicate audit",
        f"- Exact duplicate groups: {duplicates['exact_duplicate_text_group_count']}",
        f"- Near duplicate pairs: {duplicates['near_duplicate_pair_count']}",
        "- Near duplicate detection: character TF-IDF 2-5 grams",
        "- Duplicate candidates are retained for manual review",
        "",
        "## Data splits",
        f"- Development students: {len(splits['dev']['student_ids'])}",
        f"- Lockbox students: {len(splits['lockbox']['student_ids'])}",
        "- Lockbox: 15%, random_state=0",
        "- Development: 5-fold cross-validation, 3 repeats",
        "- Student-level split; no student overlap",
        "- No augmentation performed",
        "",
        "## Reproducibility",
        "- Split IDs saved in data/processed/splits.json",
        "- Preprocessing must be fitted only on training folds",
        "- Augmentation, if used later, must be training-fold-only",
    ]

    return "\n".join(report) + "\n"


def run(project_root):
    raw_path = project_root / "data" / "raw" / "wav_select.json"
    processed_dir = project_root / "data" / "processed"
    results_dir = project_root / "results"

    if not raw_path.exists():
        raise FileNotFoundError(
            f"Dataset not found: {raw_path}\n"
            "Put wav_select.json inside data/raw/"
        )

    processed_dir.mkdir(parents=True, exist_ok=True)
    results_dir.mkdir(parents=True, exist_ok=True)

    LOGGER.info("Calculating dataset SHA-256")
    digest = sha256_file(raw_path)

    LOGGER.info("Loading JSON dataset")
    records = load_json_records(raw_path)

    LOGGER.info("Building student-level dataframe")
    frame = build_student_frame(records)

    LOGGER.info("Students loaded: %d", len(frame))

    LOGGER.info("Running duplicate audit")
    duplicates = duplicate_audit(frame)

    LOGGER.info(
        "Exact groups: %d | Near pairs: %d",
        duplicates["exact_duplicate_text_group_count"],
        duplicates["near_duplicate_pair_count"],
    )

    LOGGER.info("Creating student-level splits")
    splits = make_splits(frame)

    LOGGER.info("Saving Parquet")
    frame.to_parquet(
        processed_dir / "clean_students.parquet",
        index=False,
    )

    LOGGER.info("Saving split IDs")
    write_json(splits, processed_dir / "splits.json")

    write_json(
        {
            "sha256": digest,
            "n_students": len(frame),
            "duplicates": duplicates,
            "text_length": length_stats(frame),
        },
        results_dir / "data_audit.json",
    )

    report = create_report(frame, digest, duplicates, splits)

    (results_dir / "data_audit.md").write_text(
        report,
        encoding="utf-8",
    )

    LOGGER.info("Stage 1 audit completed successfully")
    LOGGER.info("Output: %s", processed_dir / "clean_students.parquet")


if __name__ == "__main__":
    configure_logging()

    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--project-root",
        type=Path,
        default=Path(__file__).resolve().parents[1],
    )

    args = parser.parse_args()
    run(args.project_root.resolve())
