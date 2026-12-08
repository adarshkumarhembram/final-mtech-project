"""Verify raw JSON schema, missing values, utterance counts and character lengths."""
import argparse, hashlib, json, statistics, unicodedata
from collections import Counter
from pathlib import Path


def normalize(text: str) -> str:
    text = unicodedata.normalize("NFKC", text)
    text = "".join(ch for ch in text if unicodedata.category(ch) not in {"Cc", "Cf", "Cs"})
    return " ".join(text.split()).strip()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("json_path", type=Path, help="Path to wav_select.json")
    parser.add_argument("--report", type=Path, default=Path("schema_length_verification.md"))
    args = parser.parse_args()

    raw_bytes = args.json_path.read_bytes()
    records = json.loads(raw_bytes.decode("utf-8"))
    if not isinstance(records, list):
        raise TypeError("Expected top-level JSON array")

    required = {"user_id", "phq-label", "gad-label", "audios"}
    ids, utterance_counts, lengths = [], [], []
    schema_errors, missing = [], Counter()
    empty_utterances = 0

    for idx, record in enumerate(records):
        if not isinstance(record, dict):
            schema_errors.append(f"Record {idx}: not a JSON object")
            continue
        absent = required - set(record)
        if absent:
            schema_errors.append(f"Record {idx}: missing keys {sorted(absent)}")

        uid = record.get("user_id")
        ids.append(uid)
        if uid is None or (isinstance(uid, str) and not uid.strip()):
            missing["user_id"] += 1

        for label_key, score_key in (("phq-label", "PHQ score"), ("gad-label", "GAD score")):
            label = record.get(label_key)
            if not isinstance(label, dict) or label.get("score") is None:
                missing[score_key] += 1

        audios = record.get("audios")
        if not isinstance(audios, dict):
            missing["audios object"] += 1
            audios = {}
        utterance_counts.append(len(audios))
        pieces = []
        for utterance_name, utterance in audios.items():
            if utterance is None:
                missing["utterance text"] += 1
                continue
            if not isinstance(utterance, str):
                schema_errors.append(f"Record {idx}, {utterance_name}: transcript is not a string")
                continue
            cleaned = normalize(utterance)
            if not cleaned:
                empty_utterances += 1
            pieces.append(cleaned)
        lengths.append(len(" ".join(pieces).strip()))

    n = len(records)
    duplicate_ids = len(ids) - len(set(ids))
    thresholds = {limit: sum(length > limit for length in lengths) for limit in (96, 128, 256, 512)}
    sha = hashlib.sha256(raw_bytes).hexdigest()

    lines = [
        "# Raw JSON Schema and Character-Length Verification", "",
        f"- Source file: `{args.json_path}`",
        f"- SHA-256: `{sha}`",
        f"- Top-level JSON: array ({n:,} records)",
        f"- Unique student IDs: {len(set(ids)):,} / {n:,}",
        f"- Duplicate student IDs: {duplicate_ids}",
        f"- Required-key/schema errors: {len(schema_errors)}",
        f"- Missing values: {dict(missing) if missing else 'None'}",
        f"- Empty transcript utterances after normalization: {empty_utterances}",
        "", "## Utterances per student", "",
        "| Utterances | Students |", "|---:|---:|",
    ]
    lines += [f"| {k} | {v} |" for k, v in sorted(Counter(utterance_counts).items())]
    lines += [
        "", "**Note:** The source does not contain exactly 7–9 utterances for every student. "
        "All records are retained; counts outside 7–9 are reported rather than dropped.",
        "", "## Concatenated text length (characters)", "",
        "| Statistic | Characters |", "|---|---:|",
        f"| Mean | {statistics.mean(lengths):.3f} |",
        f"| Median | {statistics.median(lengths):.0f} |",
        f"| Minimum | {min(lengths)} |", f"| Maximum | {max(lengths)} |",
        "", "## Character truncation thresholds", "",
        "| Limit | Records longer than limit | Percentage longer | Percentage at or below |",
        "|---:|---:|---:|---:|",
    ]
    lines += [
        f"| {limit} | {count:,} | {count/n*100:.2f}% | {(n-count)/n*100:.2f}% |"
        for limit, count in thresholds.items()
    ]
    lines += [
        "", "## Verification result", "",
        "- Schema and required nested fields: " + ("PASS" if not schema_errors else "FAIL"),
        "- Missing student IDs, PHQ/GAD scores, audio objects or transcript values: " + ("NONE FOUND" if not missing else "FOUND"),
        "- Unique student IDs: " + ("PASS" if duplicate_ids == 0 else "FAIL"),
        "- Short answers are retained; no minimum text-length filter is applied.",
        "- Character lengths use NFKC normalization, removal of Unicode control/format/surrogate characters, and whitespace collapse, matching the Stage 1 cleaning protocol.",
    ]
    if schema_errors:
        lines += ["", "## Schema errors", ""] + [f"- {e}" for e in schema_errors]

    args.report.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Verified {n} records; schema errors={len(schema_errors)}; duplicate IDs={duplicate_ids}")
    print(f"Report written: {args.report.resolve()}")

if __name__ == "__main__":
    main()
