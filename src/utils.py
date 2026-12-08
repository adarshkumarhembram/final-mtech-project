
"""Shared utilities for the Stage 1 student-level data audit."""
from __future__ import annotations

import hashlib
import json
import logging
import unicodedata
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

LOGGER = logging.getLogger(__name__)


def configure_logging():
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(message)s",
    )


def sha256_file(path, chunk_size=1024 * 1024):
    digest = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(chunk_size), b""):
            digest.update(chunk)
    return digest.hexdigest()


def normalize_text(value):
    text = unicodedata.normalize("NFKC", str(value or ""))
    text = "".join(
        ch for ch in text
        if unicodedata.category(ch) not in {"Cc", "Cf", "Cs"}
    )
    return " ".join(text.split())


def load_json_records(path):
    with Path(path).open("r", encoding="utf-8") as f:
        payload = json.load(f)
    if not isinstance(payload, list):
        raise ValueError("Expected a JSON array")
    return payload


def build_student_frame(records):
    rows = []

    for i, record in enumerate(records):
        try:
            student_id = str(record["user_id"])
            phq_score = int(record["phq-label"]["score"])
            gad_score = int(record["gad-label"]["score"])
            audios = record["audios"]
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError(f"Invalid record at index {i}: {exc}") from exc

        if not isinstance(audios, dict) or not audios:
            raise ValueError(f"Student {student_id} has no utterances")

        utterances = [normalize_text(v) for v in audios.values()]
        text = normalize_text(" ".join(utterances))

        rows.append({
            "student_id": student_id,
            "text": text,
            "phq_score": phq_score,
            "gad_score": gad_score,
            "utterance_count": len(audios),
            "text_length": len(text),
            "is_synthetic": False,
        })

    frame = pd.DataFrame(rows)

    if frame.empty:
        raise ValueError("No records found")

    if not frame["student_id"].is_unique:
        raise AssertionError("Duplicate student IDs found")

    frame["y_phq"] = (frame["phq_score"] >= 10).astype(int)
    frame["y_gad"] = (frame["gad_score"] >= 10).astype(int)

    frame["phq_severity"] = pd.cut(
        frame["phq_score"],
        bins=[-np.inf, 4, 9, np.inf],
        labels=[0, 1, 2],
    ).astype(int)

    frame["gad_severity"] = pd.cut(
        frame["gad_score"],
        bins=[-np.inf, 4, 9, np.inf],
        labels=[0, 1, 2],
    ).astype(int)

    frame["strata"] = frame["y_phq"] * 2 + frame["y_gad"]

    return frame


def write_json(payload, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    with path.open("w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)
        f.write("\n")
