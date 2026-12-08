
"""Stage 3: Leakage-safe operating-point analysis for B1."""

import json
import logging
from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    confusion_matrix,
    roc_auc_score,
    average_precision_score,
    f1_score,
    balanced_accuracy_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import StratifiedKFold


ROOT = Path(__file__).resolve().parents[1]
DATA_FILE = ROOT / "data" / "processed" / "clean_students.parquet"
SPLIT_FILE = ROOT / "data" / "processed" / "splits.json"
OUT_DIR = ROOT / "results" / "baselines"

ID_COL = "student_id"
TEXT_COL = "text"

TARGETS = {
    "PHQ": "y_phq",
    "GAD": "y_gad",
}

INNER_SPLITS = 5
SPECIFICITY_TARGET = 0.90
LOGGER = logging.getLogger("stage3.operating_points")


def fit_classifier(train, valid):
    """Fit preprocessing and classifier on train only."""

    vectorizer = TfidfVectorizer(
        analyzer="char",
        ngram_range=(1, 3),
        min_df=2,
        sublinear_tf=True,
        max_features=100000,
    )

    x_train = vectorizer.fit_transform(train[TEXT_COL])
    x_valid = vectorizer.transform(valid[TEXT_COL])

    y_train = train["_target"].astype(int).to_numpy()

    classifier = LogisticRegression(
        C=1.0,
        class_weight="balanced",
        max_iter=3000,
        random_state=0,
        solver="liblinear",
    )

    classifier.fit(x_train, y_train)
    positive_index = list(classifier.classes_).index(1)

    return classifier.predict_proba(x_valid)[:, positive_index]


def get_inner_oof_scores(train, task, repeat, fold):
    """Generate inner OOF scores using only the outer training students."""

    target_col = TARGETS[task]
    data = train.copy()
    data["_target"] = data[target_col].astype(int)

    y = data["_target"].to_numpy()

    if len(np.unique(y)) != 2:
        raise ValueError(
            f"{task}: outer training fold does not contain both classes"
        )

    class_counts = np.bincount(y, minlength=2)
    n_splits = min(INNER_SPLITS, int(class_counts.min()))

    if n_splits < 2:
        raise ValueError(
            f"{task}: insufficient minority-class samples for inner CV"
        )

    random_state = 10000 + int(repeat) * 100 + int(fold)

    splitter = StratifiedKFold(
        n_splits=n_splits,
        shuffle=True,
        random_state=random_state,
    )

    inner_scores = np.full(len(data), np.nan)

    for inner_train_idx, inner_valid_idx in splitter.split(
        data, y
    ):
        inner_train = data.iloc[inner_train_idx].copy()
        inner_valid = data.iloc[inner_valid_idx].copy()

        scores = fit_classifier(inner_train, inner_valid)
        inner_scores[inner_valid_idx] = scores

    if np.isnan(inner_scores).any():
        raise AssertionError("Some inner OOF predictions are missing")

    return y, inner_scores


def calculate_rates(y, scores, threshold):
    """Calculate classification rates at a fixed threshold."""

    predictions = (scores >= threshold).astype(int)

    tn, fp, fn, tp = confusion_matrix(
        y, predictions, labels=[0, 1]
    ).ravel()

    sensitivity = tp / (tp + fn) if (tp + fn) else np.nan
    specificity = tn / (tn + fp) if (tn + fp) else np.nan

    return {
        "threshold": float(threshold),
        "sensitivity": float(sensitivity),
        "specificity": float(specificity),
        "precision": float(
            precision_score(y, predictions, zero_division=0)
        ),
        "f1": float(
            f1_score(y, predictions, zero_division=0)
        ),
        "balanced_accuracy": float(
            balanced_accuracy_score(y, predictions)
        ),
        "roc_auc": float(roc_auc_score(y, scores)),
        "pr_auc": float(average_precision_score(y, scores)),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
    }


def select_thresholds(y, scores):
    """Select thresholds using inner OOF predictions only."""

    candidates = np.unique(
        np.concatenate(([0.0], scores, [1.0 + 1e-10]))
    )

    evaluated = []

    for threshold in candidates:
        metrics = calculate_rates(y, scores, threshold)
        evaluated.append(metrics)

    # Highest sensitivity among thresholds meeting target specificity.
    feasible = [
        row for row in evaluated
        if row["specificity"] >= SPECIFICITY_TARGET
    ]

    best_specificity_target = max(
        feasible,
        key=lambda row: (
            row["sensitivity"],
            row["specificity"],
            row["threshold"],
        ),
    )

    # Youden J = sensitivity + specificity - 1.
    best_youden = max(
        evaluated,
        key=lambda row: (
            row["sensitivity"] + row["specificity"] - 1,
            row["specificity"],
            row["threshold"],
        ),
    )

    return {
        "specificity_90": best_specificity_target["threshold"],
        "youden": best_youden["threshold"],
    }


def main():
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(message)s",
    )

    OUT_DIR.mkdir(parents=True, exist_ok=True)

    frame = pd.read_parquet(DATA_FILE)

    with SPLIT_FILE.open("r", encoding="utf-8") as f:
        splits = json.load(f)

    frame[ID_COL] = frame[ID_COL].astype(str)
    frame[TEXT_COL] = frame[TEXT_COL].fillna("").astype(str)

    if not frame[ID_COL].is_unique:
        raise AssertionError("Student IDs are not unique")

    dev_ids = set(splits["dev"]["student_ids"])
    lockbox_ids = set(splits["lockbox"]["student_ids"])

    if dev_ids & lockbox_ids:
        raise AssertionError("Dev and lockbox overlap")

    if dev_ids | lockbox_ids != set(frame[ID_COL]):
        raise AssertionError("Saved splits do not cover all students")

    dev = frame[frame[ID_COL].isin(dev_ids)].copy()

    all_predictions = []
    threshold_records = []

    for repeat_data in splits["cv"]["repeats"]:
        repeat = repeat_data["repeat"]

        for fold_data in repeat_data["folds"]:
            fold = fold_data["fold"]

            train_ids = set(fold_data["train_student_ids"])
            valid_ids = set(fold_data["val_student_ids"])

            if train_ids & valid_ids:
                raise AssertionError("Train/validation overlap")

            train = dev[dev[ID_COL].isin(train_ids)].copy()
            valid = dev[dev[ID_COL].isin(valid_ids)].copy()

            if set(train[ID_COL]) != train_ids:
                raise AssertionError("Missing outer training students")

            if set(valid[ID_COL]) != valid_ids:
                raise AssertionError("Missing outer validation students")

            LOGGER.info(
                "Repeat %s | Fold %s | Train %d | Validation %d",
                repeat, fold, len(train), len(valid),
            )

            for task, target_col in TARGETS.items():
                # Threshold selection uses outer training data only.
                inner_y, inner_scores = get_inner_oof_scores(
                    train, task, repeat, fold
                )

                thresholds = select_thresholds(
                    inner_y, inner_scores
                )

                # Refit model on the complete outer training fold.
                outer_scores = fit_classifier(
                    train.assign(_target=train[target_col].astype(int)),
                    valid.assign(_target=valid[target_col].astype(int)),
                )

                y_valid = valid[target_col].astype(int).to_numpy()

                for method, threshold in thresholds.items():
                    metrics = calculate_rates(
                        y_valid, outer_scores, threshold
                    )

                    threshold_records.append({
                        "repeat": repeat,
                        "fold": fold,
                        "task": task,
                        "method": method,
                        "threshold": threshold,
                        "inner_train_students": len(train),
                        "inner_oof_students": len(inner_y),
                    })

                    for idx, student_id in enumerate(valid[ID_COL]):
                        all_predictions.append({
                            "student_id": student_id,
                            "repeat": repeat,
                            "fold": fold,
                            "task": task,
                            "method": method,
                            "y_true": int(y_valid[idx]),
                            "y_score": float(outer_scores[idx]),
                            "threshold": float(threshold),
                            "y_pred": int(
                                outer_scores[idx] >= threshold
                            ),
                        })

    predictions = pd.DataFrame(all_predictions)
    thresholds = pd.DataFrame(threshold_records)

    # Check each dev student receives exactly one outer OOF prediction
    # per repeat, task and threshold method.
    counts = predictions.groupby(
        ["repeat", "task", "method"]
    )["student_id"].nunique()

    expected = len(dev_ids)

    if not (counts == expected).all():
        raise AssertionError(
            "OOF predictions do not cover every dev student exactly once"
        )

    repeat_rows = []

    for (repeat, task, method), group in predictions.groupby(
        ["repeat", "task", "method"]
    ):
        metrics = calculate_rates(
            group["y_true"].to_numpy(),
            group["y_score"].to_numpy(),
            # Each student has the threshold selected for their outer fold.
            # Use stored predictions for threshold-dependent metrics below.
            0.5,
        )

        y = group["y_true"].to_numpy()
        pred = group["y_pred"].to_numpy()
        score = group["y_score"].to_numpy()

        tn, fp, fn, tp = confusion_matrix(
            y, pred, labels=[0, 1]
        ).ravel()

        repeat_rows.append({
            "repeat": repeat,
            "task": task,
            "method": method,
            "sensitivity": tp / (tp + fn),
            "specificity": tn / (tn + fp),
            "precision": precision_score(
                y, pred, zero_division=0
            ),
            "f1": f1_score(y, pred, zero_division=0),
            "balanced_accuracy": balanced_accuracy_score(y, pred),
            "roc_auc": roc_auc_score(y, score),
            "pr_auc": average_precision_score(y, score),
            "tn": tn,
            "fp": fp,
            "fn": fn,
            "tp": tp,
        })

    repeat_metrics = pd.DataFrame(repeat_rows)

    metric_columns = [
        col for col in repeat_metrics.columns
        if col not in ["repeat", "task", "method"]
    ]

    summary = (
        repeat_metrics
        .groupby(["task", "method"])[metric_columns]
        .agg(["mean", "std"])
    )

    summary.columns = [
        f"{metric}_{stat}"
        for metric, stat in summary.columns
    ]
    summary = summary.reset_index()

    predictions.to_csv(
        OUT_DIR / "operating_point_oof_predictions.csv",
        index=False,
    )
    thresholds.to_csv(
        OUT_DIR / "operating_point_fold_thresholds.csv",
        index=False,
    )
    repeat_metrics.to_csv(
        OUT_DIR / "operating_point_repeat_metrics.csv",
        index=False,
    )
    summary.to_csv(
        OUT_DIR / "operating_point_summary.csv",
        index=False,
    )

    report = [
        "# Stage 3: Leakage-safe Operating-point Analysis",
        "",
        "- Model: B1 character TF-IDF + Logistic Regression",
        "- Outer evaluation: saved repeated 5-fold CV x 3",
        "- Threshold selection: inner stratified CV on outer training fold",
        "- Specificity-constrained threshold: maximize sensitivity subject to specificity >= 0.90",
        "- Youden threshold: maximize sensitivity + specificity - 1",
        "- Outer validation labels were not used for threshold selection",
        "- Lockbox was not used",
        "",
        "## Results",
        "",
        summary.to_markdown(index=False, floatfmt=".4f"),
        "",
        "## Important interpretation",
        "",
        "The 0.90 specificity requirement applies to inner training OOF predictions. "
        "Outer validation specificity may be above or below 0.90.",
        "",
    ]

    (OUT_DIR / "operating_point_report.md").write_text(
        "\n".join(report),
        encoding="utf-8",
    )

    LOGGER.info("Operating-point analysis completed")
    LOGGER.info("Results saved in %s", OUT_DIR)


if __name__ == "__main__":
    main()
