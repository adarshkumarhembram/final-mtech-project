
"""Stage 3: B0-B2 baselines using saved student-level repeated CV splits."""

import json
import logging
from pathlib import Path

import numpy as np
import pandas as pd

from scipy.stats import pearsonr, spearmanr
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import (
    average_precision_score,
    balanced_accuracy_score,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    precision_score,
    recall_score,
    r2_score,
    roc_auc_score,
    confusion_matrix,
)

LOGGER = logging.getLogger("stage3.baselines")

ROOT = Path(__file__).resolve().parents[1]
DATA_FILE = ROOT / "data" / "processed" / "clean_students.parquet"
SPLIT_FILE = ROOT / "data" / "processed" / "splits.json"
OUT_DIR = ROOT / "results" / "baselines"

TEXT_COL = "text"
ID_COL = "student_id"

BINARY_TARGETS = {
    "PHQ": ("y_phq", "phq_score"),
    "GAD": ("y_gad", "gad_score"),
}


def load_data():
    frame = pd.read_parquet(DATA_FILE)
    with SPLIT_FILE.open("r", encoding="utf-8") as f:
        splits = json.load(f)

    required = {
        ID_COL, TEXT_COL, "phq_score", "gad_score",
        "y_phq", "y_gad",
    }
    missing = required - set(frame.columns)

    if missing:
        raise ValueError(f"Missing columns in dataset: {sorted(missing)}")

    if not frame[ID_COL].is_unique:
        raise AssertionError("Student IDs are not unique")

    frame[ID_COL] = frame[ID_COL].astype(str)
    frame[TEXT_COL] = frame[TEXT_COL].fillna("").astype(str)

    return frame, splits


def validate_splits(frame, splits):
    """Check saved CV splits without generating any new split."""

    all_ids = set(frame[ID_COL])
    lockbox_ids = set(splits["lockbox"]["student_ids"])
    dev_ids = set(splits["dev"]["student_ids"])

    if lockbox_ids & dev_ids:
        raise AssertionError("Lockbox and dev IDs overlap")

    if lockbox_ids | dev_ids != all_ids:
        raise AssertionError("Lockbox and dev do not cover the dataset")

    if splits.get("augmentation_applied") is not False:
        raise AssertionError("Unexpected augmentation status")

    if splits.get("synthetic_records_included") is not False:
        raise AssertionError("Synthetic records must not be included")

    cv = splits["cv"]
    repeats = cv["repeats"]

    if len(repeats) != cv["n_repeats"]:
        raise AssertionError("Unexpected number of CV repeats")

    for repeat_data in repeats:
        folds = repeat_data["folds"]

        if len(folds) != cv["n_splits"]:
            raise AssertionError("Unexpected number of folds")

        validation_seen = []

        for fold in folds:
            train_ids = set(fold["train_student_ids"])
            val_ids = set(fold["val_student_ids"])

            if train_ids & val_ids:
                raise AssertionError("Train/validation overlap")

            if not train_ids <= dev_ids or not val_ids <= dev_ids:
                raise AssertionError("CV contains a non-dev student")

            if train_ids | val_ids != dev_ids:
                raise AssertionError("Fold does not cover the dev set")

            validation_seen.extend(val_ids)

        if len(validation_seen) != len(set(validation_seen)):
            raise AssertionError(
                "A student appears in validation more than once "
                "within the same repeat"
            )

        if set(validation_seen) != dev_ids:
            raise AssertionError(
                "Validation folds do not cover all dev students"
            )

    LOGGER.info(
        "Split validation passed: %d dev, %d lockbox, %d repeats x %d folds",
        len(dev_ids),
        len(lockbox_ids),
        cv["n_repeats"],
        cv["n_splits"],
    )


def classification_metrics(y_true, y_score):
    y_true = np.asarray(y_true, dtype=int)
    y_score = np.asarray(y_score, dtype=float)
    y_pred = (y_score >= 0.5).astype(int)

    tn, fp, fn, tp = confusion_matrix(
        y_true, y_pred, labels=[0, 1]
    ).ravel()

    specificity = tn / (tn + fp) if (tn + fp) else np.nan

    return {
        "roc_auc": roc_auc_score(y_true, y_score)
        if len(np.unique(y_true)) == 2 else np.nan,
        "pr_auc": average_precision_score(y_true, y_score),
        "f1": f1_score(y_true, y_pred, zero_division=0),
        "balanced_accuracy": balanced_accuracy_score(y_true, y_pred),
        "precision": precision_score(
            y_true, y_pred, zero_division=0
        ),
        "sensitivity": recall_score(
            y_true, y_pred, zero_division=0
        ),
        "specificity": specificity,
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
    }


def regression_metrics(y_true, y_pred):
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)

    pearson = pearsonr(y_true, y_pred).statistic
    spearman = spearmanr(y_true, y_pred).statistic

    return {
        "mae": mean_absolute_error(y_true, y_pred),
        "rmse": np.sqrt(mean_squared_error(y_true, y_pred)),
        "pearson_r": pearson,
        "spearman_rho": spearman,
        "r2": r2_score(y_true, y_pred),
    }


def fit_fold_models(train, valid):
    """Fit TF-IDF on training text only, then fit B1 and B2."""

    vectorizer = TfidfVectorizer(
        analyzer="char",
        ngram_range=(1, 3),
        min_df=2,
        sublinear_tf=True,
        max_features=100000,
    )

    x_train = vectorizer.fit_transform(train[TEXT_COL])
    x_valid = vectorizer.transform(valid[TEXT_COL])

    predictions = []

    for task, (binary_col, score_col) in BINARY_TARGETS.items():
        y_train_binary = train[binary_col].astype(int).to_numpy()
        y_valid_binary = valid[binary_col].astype(int).to_numpy()

        # B0: Majority/prior predictor
        prior = float(y_train_binary.mean())

        for idx, student_id in enumerate(valid[ID_COL]):
            predictions.append({
                "student_id": student_id,
                "task": task,
                "model": "B0",
                "y_true": int(y_valid_binary[idx]),
                "y_score": prior,
            })

        # B1: Character TF-IDF + Logistic Regression
        classifier = LogisticRegression(
            C=1.0,
            class_weight="balanced",
            max_iter=3000,
            random_state=0,
            solver="liblinear",
        )
        classifier.fit(x_train, y_train_binary)

        positive_index = list(classifier.classes_).index(1)
        probabilities = classifier.predict_proba(x_valid)[:, positive_index]

        for idx, student_id in enumerate(valid[ID_COL]):
            predictions.append({
                "student_id": student_id,
                "task": task,
                "model": "B1",
                "y_true": int(y_valid_binary[idx]),
                "y_score": float(probabilities[idx]),
            })

        # B2: Character TF-IDF + Ridge regression
        y_train_score = train[score_col].astype(float).to_numpy()
        y_valid_score = valid[score_col].astype(float).to_numpy()

        regressor = Ridge(alpha=1.0)
        regressor.fit(x_train, y_train_score)
        score_predictions = regressor.predict(x_valid)

        for idx, student_id in enumerate(valid[ID_COL]):
            predictions.append({
                "student_id": student_id,
                "task": task,
                "model": "B2",
                "y_true": float(y_valid_score[idx]),
                "y_score": float(score_predictions[idx]),
            })

    return predictions


def calculate_metrics(predictions):
    """Calculate metrics on pooled out-of-fold predictions per repeat."""

    rows = []

    for (repeat, task, model), group in predictions.groupby(
        ["repeat", "task", "model"]
    ):
        if model in ("B0", "B1"):
            metrics = classification_metrics(
                group["y_true"], group["y_score"]
            )
        else:
            metrics = regression_metrics(
                group["y_true"], group["y_score"]
            )

        rows.append({
            "repeat": repeat,
            "task": task,
            "model": model,
            **metrics,
        })

    return pd.DataFrame(rows)


def summarize_metrics(repeat_metrics):
    metric_columns = [
        col for col in repeat_metrics.columns
        if col not in ("repeat", "task", "model")
    ]

    summary = (
        repeat_metrics
        .groupby(["task", "model"])[metric_columns]
        .agg(["mean", "std"])
    )

    summary.columns = [
        f"{metric}_{stat}"
        for metric, stat in summary.columns
    ]

    return summary.reset_index()


def main():
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(message)s",
    )

    OUT_DIR.mkdir(parents=True, exist_ok=True)

    LOGGER.info("Loading processed student data and saved splits")
    frame, splits = load_data()

    validate_splits(frame, splits)

    dev_ids = set(splits["dev"]["student_ids"])
    dev = frame[frame[ID_COL].isin(dev_ids)].copy()

    LOGGER.info("Dev students: %d", len(dev))
    LOGGER.info("Starting B0, B1 and B2 experiments")

    all_predictions = []

    for repeat_data in splits["cv"]["repeats"]:
        repeat_number = repeat_data["repeat"]
        LOGGER.info("Starting repeat %d", repeat_number)

        for fold in repeat_data["folds"]:
            fold_number = fold["fold"]

            train_ids = set(fold["train_student_ids"])
            valid_ids = set(fold["val_student_ids"])

            train = dev[dev[ID_COL].isin(train_ids)].copy()
            valid = dev[dev[ID_COL].isin(valid_ids)].copy()

            if set(train[ID_COL]) & set(valid[ID_COL]):
                raise AssertionError("Train/validation student overlap")

            LOGGER.info(
                "Repeat %d | Fold %d | Train %d | Validation %d",
                repeat_number,
                fold_number,
                len(train),
                len(valid),
            )

            fold_predictions = fit_fold_models(train, valid)

            for row in fold_predictions:
                row["repeat"] = repeat_number
                row["fold"] = fold_number

            all_predictions.extend(fold_predictions)

    predictions = pd.DataFrame(all_predictions)

    LOGGER.info("Calculating pooled out-of-fold metrics")
    repeat_metrics = calculate_metrics(predictions)
    summary = summarize_metrics(repeat_metrics)

    predictions.to_csv(
        OUT_DIR / "oof_predictions.csv",
        index=False,
    )
    repeat_metrics.to_csv(
        OUT_DIR / "repeat_metrics.csv",
        index=False,
    )
    summary.to_csv(
        OUT_DIR / "baseline_summary.csv",
        index=False,
    )

    report = [
        "# Stage 3: Baseline Results",
        "",
        "Evaluation uses saved student-level repeated stratified CV.",
        "Lockbox students were not used.",
        "",
        "## Models",
        "- B0: Majority/prior predictor",
        "- B1: Character TF-IDF (1-3 grams) + Logistic Regression",
        "- B2: Character TF-IDF (1-3 grams) + Ridge regression",
        "",
        "TF-IDF vocabulary was fitted separately on each training fold.",
        "Metrics below are calculated on pooled out-of-fold predictions",
        "within each repeat. Summary reports mean and standard deviation",
        "across the three repeats.",
        "",
        "## Results",
        "",
        summary.to_markdown(index=False, floatfmt=".4f"),
        "",
        "## Important",
        "- B0 and B1 are binary classification baselines.",
        "- B2 predicts raw PHQ/GAD scores (regression).",
        "- No lockbox evaluation was performed.",
        "- No augmentation was applied.",
        "",
    ]

    (OUT_DIR / "baseline_report.md").write_text(
        "\n".join(report),
        encoding="utf-8",
    )

    LOGGER.info("Baseline experiments completed successfully")
    LOGGER.info("Results saved in: %s", OUT_DIR)


if __name__ == "__main__":
    main()
