
"""Stage 2: Exploratory Data Analysis for Mandarin student transcripts."""

import json
import logging
from collections import Counter
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from transformers import AutoTokenizer

from .utils import normalize_text

LOGGER = logging.getLogger("stage2.eda")

ROOT = Path(__file__).resolve().parents[1]
RAW_FILE = ROOT / "data" / "raw" / "wav_select.json"
OUT_DIR = ROOT / "results" / "eda"

TOKENIZER_NAME = "bert-base-chinese"
MAX_LENGTHS = [96, 128, 256, 512]


def load_records():
    with RAW_FILE.open("r", encoding="utf-8") as f:
        records = json.load(f)

    if not isinstance(records, list):
        raise ValueError("Dataset must be a JSON list")

    return records


def make_utterance_tables(records):
    utterance_counter = Counter()
    utterance_rows = []

    for record in records:
        student_id = str(record["user_id"])

        for filename, raw_text in record["audios"].items():
            text = normalize_text(raw_text)

            if text:
                utterance_counter[text] += 1

            utterance_rows.append({
                "student_id": student_id,
                "utterance_file": filename,
                "text": text,
                "character_length": len(text),
            })

    utterances = pd.DataFrame(utterance_rows)

    common = pd.DataFrame(
        [
            {"utterance": text, "frequency": count}
            for text, count in utterance_counter.most_common(100)
        ]
    )

    return utterances, common


def tokenize_texts(frame):
    LOGGER.info("Loading tokenizer: %s", TOKENIZER_NAME)

    tokenizer = AutoTokenizer.from_pretrained(TOKENIZER_NAME)

    rows = []

    for row in frame.itertuples(index=False):
        text = row.text

        encoded = tokenizer(
            text,
            add_special_tokens=True,
            truncation=False,
        )

        token_ids = encoded["input_ids"]
        total_tokens = len(token_ids)

        result = {
            "student_id": row.student_id,
            "character_length": len(text),
            "token_length": total_tokens,
        }

        for limit in MAX_LENGTHS:
            retained = min(total_tokens, limit)

            result[f"truncated_at_{limit}"] = total_tokens > limit
            result[f"retained_tokens_at_{limit}"] = retained
            result[f"retained_fraction_at_{limit}"] = (
                retained / total_tokens if total_tokens else 1.0
            )

        rows.append(result)

    return pd.DataFrame(rows)


def make_class_tables(frame):
    binary = pd.DataFrame({
        "label": ["PHQ negative", "PHQ positive",
                  "GAD negative", "GAD positive"],
        "count": [
            int((frame["y_phq"] == 0).sum()),
            int((frame["y_phq"] == 1).sum()),
            int((frame["y_gad"] == 0).sum()),
            int((frame["y_gad"] == 1).sum()),
        ],
    })

    severity = pd.DataFrame({
        "task": (
            ["PHQ"] * 3 + ["GAD"] * 3
        ),
        "severity": (
            ["0-4", "5-9", ">=10"] * 2
        ),
        "count": [
            int((frame["phq_score"].between(0, 4)).sum()),
            int((frame["phq_score"].between(5, 9)).sum()),
            int((frame["phq_score"] >= 10).sum()),
            int((frame["gad_score"].between(0, 4)).sum()),
            int((frame["gad_score"].between(5, 9)).sum()),
            int((frame["gad_score"] >= 10).sum()),
        ],
    })

    return binary, severity


def make_plots(lengths, token_data, binary, severity, common):
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    # Character-length distribution
    plt.figure(figsize=(9, 5))
    plt.hist(lengths["text_length"], bins=40)
    plt.xlabel("Characters per student")
    plt.ylabel("Number of students")
    plt.title("Student transcript character-length distribution")
    plt.tight_layout()
    plt.savefig(OUT_DIR / "character_length_distribution.png", dpi=200)
    plt.close()

    # Token-length distribution
    plt.figure(figsize=(9, 5))
    plt.hist(token_data["token_length"], bins=40)
    plt.xlabel("BERT tokens per student")
    plt.ylabel("Number of students")
    plt.title("BERT token-length distribution")
    plt.tight_layout()
    plt.savefig(OUT_DIR / "token_length_distribution.png", dpi=200)
    plt.close()

    # Binary label counts
    plt.figure(figsize=(9, 5))
    plt.bar(binary["label"], binary["count"])
    plt.ylabel("Number of students")
    plt.title("PHQ/GAD binary class distribution")
    plt.xticks(rotation=20, ha="right")
    plt.tight_layout()
    plt.savefig(OUT_DIR / "binary_class_distribution.png", dpi=200)
    plt.close()

    # Severity counts
    plt.figure(figsize=(8, 5))
    for task in ["PHQ", "GAD"]:
        subset = severity[severity["task"] == task]
        plt.plot(
            subset["severity"],
            subset["count"],
            marker="o",
            label=task,
        )
    plt.xlabel("Severity category")
    plt.ylabel("Number of students")
    plt.title("PHQ/GAD severity distribution")
    plt.legend()
    plt.tight_layout()
    plt.savefig(OUT_DIR / "severity_distribution.png", dpi=200)
    plt.close()


def build_report(frame, lengths, token_data, utterances, common,
                 binary, severity):
    lines = [
        "# Stage 2: Exploratory Data Analysis",
        "",
        "## Dataset",
        f"- Students: {len(frame)}",
        f"- Utterances: {len(utterances)}",
        f"- Tokenizer: {TOKENIZER_NAME}",
        "",
        "## Character length",
        f"- Mean: {lengths['text_length'].mean():.2f}",
        f"- Median: {lengths['text_length'].median():.2f}",
        f"- Minimum: {lengths['text_length'].min()}",
        f"- Maximum: {lengths['text_length'].max()}",
        "",
        "## BERT token length",
        f"- Mean: {token_data['token_length'].mean():.2f}",
        f"- Median: {token_data['token_length'].median():.2f}",
        f"- Minimum: {token_data['token_length'].min()}",
        f"- Maximum: {token_data['token_length'].max()}",
        "",
        "## Truncation analysis",
    ]

    for limit in MAX_LENGTHS:
        truncated = token_data[f"truncated_at_{limit}"].mean() * 100
        retained = (
            token_data[f"retained_fraction_at_{limit}"].mean() * 100
        )
        lines.append(
            f"- Max length {limit}: {truncated:.2f}% records truncated; "
            f"mean retained token fraction {retained:.2f}%"
        )

    lines.extend([
        "",
        "## Binary class distribution",
    ])

    for row in binary.itertuples(index=False):
        lines.append(f"- {row.label}: {row.count}")

    lines.extend([
        "",
        "## Severity distribution",
    ])

    for row in severity.itertuples(index=False):
        lines.append(
            f"- {row.task} {row.severity}: {row.count}"
        )

    lines.extend([
        "",
        "## Most common utterances",
        "",
        "See `common_utterances.csv` for the top 100 normalized utterances.",
        "",
        "## Outputs",
        "- student_token_lengths.csv",
        "- common_utterances.csv",
        "- binary_class_distribution.csv",
        "- severity_distribution.csv",
        "- character_length_distribution.png",
        "- token_length_distribution.png",
        "- binary_class_distribution.png",
        "- severity_distribution.png",
    ])

    return "\n".join(lines) + "\n"


def main():
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(message)s",
    )

    OUT_DIR.mkdir(parents=True, exist_ok=True)

    LOGGER.info("Loading dataset")
    records = load_records()

    LOGGER.info("Creating utterance tables")
    utterances, common = make_utterance_tables(records)

    LOGGER.info("Building student dataframe")
    rows = []

    for record in records:
        utterance_texts = [
            normalize_text(value)
            for value in record["audios"].values()
        ]

        rows.append({
            "student_id": str(record["user_id"]),
            "text": normalize_text(" ".join(utterance_texts)),
            "phq_score": int(record["phq-label"]["score"]),
            "gad_score": int(record["gad-label"]["score"]),
        })

    frame = pd.DataFrame(rows)

    if not frame["student_id"].is_unique:
        raise AssertionError("Student IDs are not unique")

    frame["y_phq"] = (frame["phq_score"] >= 10).astype(int)
    frame["y_gad"] = (frame["gad_score"] >= 10).astype(int)

    lengths = pd.DataFrame({
        "student_id": frame["student_id"],
        "text_length": frame["text"].str.len(),
    })

    LOGGER.info("Calculating BERT token lengths")
    token_data = tokenize_texts(frame)

    binary, severity = make_class_tables(frame)

    LOGGER.info("Saving EDA tables")
    utterances.to_csv(
        OUT_DIR / "all_utterances.csv",
        index=False,
        encoding="utf-8-sig",
    )
    common.to_csv(
        OUT_DIR / "common_utterances.csv",
        index=False,
        encoding="utf-8-sig",
    )
    token_data.to_csv(
        OUT_DIR / "student_token_lengths.csv",
        index=False,
        encoding="utf-8-sig",
    )
    binary.to_csv(
        OUT_DIR / "binary_class_distribution.csv",
        index=False,
        encoding="utf-8-sig",
    )
    severity.to_csv(
        OUT_DIR / "severity_distribution.csv",
        index=False,
        encoding="utf-8-sig",
    )

    LOGGER.info("Generating figures")
    make_plots(lengths, token_data, binary, severity, common)

    report = build_report(
        frame, lengths, token_data, utterances,
        common, binary, severity,
    )

    (OUT_DIR / "eda_report.md").write_text(
        report,
        encoding="utf-8",
    )

    LOGGER.info("Stage 2 EDA completed")
    LOGGER.info("Output directory: %s", OUT_DIR)


if __name__ == "__main__":
    main()
