"""Evaluate how extreme class prevalence changes held-out model metrics."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd


def _singleton_metrics(majority_scores: np.ndarray, majority_label: int, singleton_score: float, threshold: float) -> dict:
    """Compute metrics for one singleton choice without rebuilding a DataFrame."""
    majority_predicted = majority_scores >= threshold
    singleton_predicted = singleton_score >= threshold
    if majority_label == 0:
        tn = int((~majority_predicted).sum())
        fp = int(majority_predicted.sum())
        tp, fn = int(singleton_predicted), int(not singleton_predicted)
        # With one positive, AP is the reciprocal of its rank; tied scores
        # enter the ranking as one threshold group.
        average_precision = 1.0 / (1 + int((majority_scores >= singleton_score).sum()))
    else:
        tp = int(majority_predicted.sum())
        fn = int((~majority_predicted).sum())
        fp, tn = int(singleton_predicted), int(not singleton_predicted)
        # Average precision for multiple positives and one negative. Process
        # tied scores together, matching sklearn's threshold-based definition.
        score_values = np.concatenate((majority_scores, [singleton_score]))
        labels = np.concatenate((np.ones(len(majority_scores), dtype=int), [0]))
        order = np.argsort(-score_values, kind="mergesort")
        sorted_scores, sorted_labels = score_values[order], labels[order]
        total_positive = len(majority_scores)
        true_positive = false_positive = 0
        average_precision = 0.0
        index = 0
        while index < len(sorted_scores):
            end = index + 1
            while end < len(sorted_scores) and sorted_scores[end] == sorted_scores[index]:
                end += 1
            group_positive = int(sorted_labels[index:end].sum())
            group_total = end - index
            true_positive += group_positive
            false_positive += group_total - group_positive
            if group_positive:
                average_precision += (group_positive / total_positive) * (true_positive / (true_positive + false_positive))
            index = end

    total_positive = tp + fn
    predicted_positive = tp + fp
    precision = tp / predicted_positive if predicted_positive else 0.0
    recall = tp / total_positive if total_positive else 0.0
    return {
        "accuracy": (tn + tp) / (tn + fp + fn + tp),
        "precision": precision,
        "recall": recall,
        "f1": 2 * precision * recall / (precision + recall) if precision + recall else 0.0,
        "false_positive_rate": fp / (fp + tn) if fp + tn else 0.0,
        "false_negative_rate": fn / (fn + tp) if fn + tp else 0.0,
        "average_precision": float(average_precision),
        "confusion_matrix": [[tn, fp], [fn, tp]],
    }


METRIC_NAMES = (
    "accuracy", "precision", "recall", "f1", "false_positive_rate",
    "false_negative_rate", "average_precision",
)


def _summarize(values: list[dict]) -> dict:
    summary = {}
    for name in METRIC_NAMES:
        numbers = np.asarray([row[name] for row in values], dtype=float)
        summary[name] = {
            "mean": float(numbers.mean()),
            "std": float(numbers.std(ddof=1)) if len(numbers) > 1 else 0.0,
            "minimum": float(numbers.min()),
            "maximum": float(numbers.max()),
        }
    summary["mean_confusion_matrix"] = np.mean(
        np.asarray([row["confusion_matrix"] for row in values], dtype=float), axis=0
    ).tolist()
    return summary


def extreme_imbalance_study(predictions: pd.DataFrame) -> dict:
    """Enumerate each possible singleton class member in held-out predictions.

    The trained models, scores, and thresholds remain fixed. For every model
    and seed, one case keeps all normal accounts plus one suspicious account;
    the reverse case keeps all suspicious accounts plus one normal account.
    """
    required = {"account_id", "true_target", "score", "predicted_suspicious", "threshold", "model", "seed"}
    missing = required - set(predictions.columns)
    if missing:
        raise ValueError(f"prediction data missing columns: {sorted(missing)}")
    frame = predictions.copy()
    frame["true_target"] = pd.to_numeric(frame.true_target, errors="coerce")
    frame["score"] = pd.to_numeric(frame.score, errors="coerce")
    frame["threshold"] = pd.to_numeric(frame.threshold, errors="coerce")
    frame = frame.dropna(subset=["true_target", "score", "threshold"])
    if not set(frame.true_target.unique()).issubset({0, 1}):
        raise ValueError("true_target must contain only 0 and 1")

    cases = {
        "one_suspicious_rest_normal": (1, 0),
        "one_normal_rest_suspicious": (0, 1),
    }
    output = {
        "description": "Exhaustive singleton resampling of held-out predictions; models and thresholds are unchanged.",
        "models": {},
    }
    for model_name, model_rows in frame.groupby("model", sort=True):
        model_report = {}
        for case_name, (minority_label, majority_label) in cases.items():
            seed_reports = {}
            pooled_rows = []
            class_counts = []
            for seed, seed_rows in model_rows.groupby("seed", sort=True):
                minority = seed_rows.loc[seed_rows.true_target.eq(minority_label)]
                majority = seed_rows.loc[seed_rows.true_target.eq(majority_label)]
                if minority.empty or majority.empty:
                    continue
                class_counts.append({"minority": len(minority), "majority": len(majority)})
                seed_results = []
                majority_scores = majority.score.to_numpy(dtype=float)
                threshold_values = seed_rows.threshold.unique()
                if len(threshold_values) != 1:
                    raise ValueError("a model and seed must use one fixed threshold")
                threshold = float(threshold_values[0])
                for singleton_score in minority.score.to_numpy(dtype=float):
                    measured = _singleton_metrics(majority_scores, majority_label, float(singleton_score), threshold)
                    seed_results.append(measured)
                    pooled_rows.append(measured)
                seed_reports[str(seed)] = {
                    "singleton_choices": len(seed_results),
                    "class_counts": {"normal": len(majority) if majority_label == 0 else 1,
                                     "suspicious": 1 if minority_label == 1 else len(majority)},
                    "metrics": _summarize(seed_results),
                }
            if not pooled_rows:
                raise ValueError(f"model {model_name} has no held-out rows for {case_name}")
            first_counts = class_counts[0]
            model_report[case_name] = {
                "class_counts_per_seed": {"normal": first_counts["majority"] if majority_label == 0 else 1,
                                           "suspicious": 1 if minority_label == 1 else first_counts["majority"]},
                "seed_results": seed_reports,
                "across_singleton_choices_and_seeds": _summarize(pooled_rows),
            }
        output["models"][str(model_name)] = model_report
    return output


def main() -> None:
    parser = argparse.ArgumentParser(description="Study extreme class imbalance from held-out model predictions")
    parser.add_argument("--predictions", default="outputs/ml_early/heldout_account_predictions.csv")
    parser.add_argument("--output", default="outputs/ml_early/imbalance_study.json")
    args = parser.parse_args()
    predictions = pd.read_csv(args.predictions)
    report = extreme_imbalance_study(predictions)
    target = Path(args.output)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))
    print(f"Saved imbalance study: {target}")


if __name__ == "__main__":
    main()
