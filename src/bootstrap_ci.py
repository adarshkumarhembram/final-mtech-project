
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import (
    roc_auc_score,
    average_precision_score,
    f1_score,
    balanced_accuracy_score,
    precision_score,
    recall_score,
    confusion_matrix,
    mean_absolute_error,
    mean_squared_error,
    r2_score,
)
from scipy.stats import pearsonr, spearmanr


ROOT = Path(__file__).resolve().parents[1]
INPUT = ROOT / "results" / "baselines" / "oof_predictions.csv"
OUT_DIR = ROOT / "results" / "baselines"
OUT_DIR.mkdir(parents=True, exist_ok=True)

N_BOOTSTRAPS = 1000
RANDOM_SEED = 42


def find_column(df, candidates, description):
    for col in candidates:
        if col in df.columns:
            return col
    raise ValueError(
        f"Cannot identify {description}. Available columns: {list(df.columns)}"
    )


def safe_corr(func, y_true, y_pred):
    if np.std(y_true) == 0 or np.std(y_pred) == 0:
        return np.nan
    try:
        return float(func(y_true, y_pred)[0])
    except Exception:
        return np.nan


def classification_metrics(y, score):
    pred = (score >= 0.5).astype(int)

    tn, fp, fn, tp = confusion_matrix(
        y, pred, labels=[0, 1]
    ).ravel()

    return {
        "ROC_AUC": roc_auc_score(y, score),
        "PR_AUC": average_precision_score(y, score),
        "F1": f1_score(y, pred, zero_division=0),
        "balanced_accuracy": balanced_accuracy_score(y, pred),
        "precision": precision_score(y, pred, zero_division=0),
        "sensitivity": recall_score(y, pred, zero_division=0),
        "specificity": tn / (tn + fp) if (tn + fp) else np.nan,
    }


def regression_metrics(y, pred):
    return {
        "MAE": mean_absolute_error(y, pred),
        "RMSE": np.sqrt(mean_squared_error(y, pred)),
        "Pearson": safe_corr(pearsonr, y, pred),
        "Spearman": safe_corr(spearmanr, y, pred),
        "R2": r2_score(y, pred),
    }


def main():
    if not INPUT.exists():
        raise FileNotFoundError(f"Missing input file: {INPUT}")

    df = pd.read_csv(INPUT)

    # Identify columns used by the OOF prediction file.
    student_col = find_column(
        df, ["student_id", "id"], "student ID column"
    )
    repeat_col = find_column(
        df, ["repeat", "repeat_id"], "repeat column"
    )
    task_col = find_column(
        df, ["task", "target"], "task column"
    )
    model_col = find_column(
        df, ["model", "baseline"], "model column"
    )
    true_col = find_column(
        df, ["y_true", "true", "actual"], "true-label column"
    )
    pred_col = find_column(
        df, ["y_score", "score", "y_pred", "prediction", "pred"],
        "prediction/score column"
    )

    # B0 and B1 are classification; B2 is regression.
    rng = np.random.default_rng(RANDOM_SEED)
    results = []

    for task in sorted(df[task_col].dropna().unique()):
        task_df = df[df[task_col] == task].copy()

        for model in sorted(task_df[model_col].dropna().unique()):
            model_df = task_df[task_df[model_col] == model].copy()

            repeats = sorted(model_df[repeat_col].unique())
            student_ids = model_df[student_col].dropna().unique()

            if len(repeats) == 0 or len(student_ids) == 0:
                continue

            is_regression = str(model).upper() == "B2"
            metric_fn = regression_metrics if is_regression else classification_metrics

            # Store each student's predictions separately for each repeat.
            grouped = {
                r: {
                    sid: model_df[
                        (model_df[repeat_col] == r)
                        & (model_df[student_col] == sid)
                    ]
                    for sid in student_ids
                }
                for r in repeats
            }

            bootstrap_values = {}

            for b in range(N_BOOTSTRAPS):
                sampled_ids = rng.choice(
                    student_ids,
                    size=len(student_ids),
                    replace=True,
                )

                per_repeat = []

                for r in repeats:
                    pieces = [
                        grouped[r][sid]
                        for sid in sampled_ids
                        if not grouped[r][sid].empty
                    ]

                    if not pieces:
                        continue

                    sample = pd.concat(pieces, ignore_index=True)
                    y = sample[true_col].to_numpy(dtype=float)
                    p = sample[pred_col].to_numpy(dtype=float)

                    try:
                        if not is_regression and len(np.unique(y)) < 2:
                            continue

                        metrics = metric_fn(y, p)
                        per_repeat.append(metrics)
                    except Exception:
                        continue

                if not per_repeat:
                    continue

                # Average repeat-level metrics for this student bootstrap sample.
                metric_names = per_repeat[0].keys()
                for name in metric_names:
                    value = np.nanmean(
                        [m[name] for m in per_repeat]
                    )
                    bootstrap_values.setdefault(name, []).append(value)

            # Point estimates and percentile confidence intervals.
            for metric, values in bootstrap_values.items():
                values = np.asarray(values, dtype=float)
                values = values[np.isfinite(values)]

                if len(values) == 0:
                    continue

                results.append({
                    "task": task,
                    "model": model,
                    "metric": metric,
                    "bootstrap_mean": float(np.mean(values)),
                    "CI_95_lower": float(np.percentile(values, 2.5)),
                    "CI_95_upper": float(np.percentile(values, 97.5)),
                    "valid_bootstraps": len(values),
                })

            print(f"Completed: {task} - {model}")

    output = pd.DataFrame(results)
    csv_path = OUT_DIR / "bootstrap_ci.csv"
    output.to_csv(csv_path, index=False)

    report_path = OUT_DIR / "bootstrap_ci_report.md"
    with open(report_path, "w", encoding="utf-8") as f:
        f.write("# Student-level Bootstrap Confidence Intervals\n\n")
        f.write(f"- Bootstrap samples: {N_BOOTSTRAPS}\n")
        f.write(f"- Random seed: {RANDOM_SEED}\n")
        f.write("- Resampling unit: student ID\n")
        f.write("- CI method: percentile 95% interval\n")
        f.write("- Repeat-level metrics averaged within each bootstrap sample\n\n")
        f.write(output.to_markdown(index=False, floatfmt=".4f"))
        f.write("\n")

    print("\nBootstrap analysis complete.")
    print(f"CSV: {csv_path}")
    print(f"Report: {report_path}")


if __name__ == "__main__":
    main()
