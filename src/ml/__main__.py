"""Run reproducible account model comparison on local synthetic CSVs."""

import json
from pathlib import Path
import argparse

import pandas as pd
import numpy as np

from graph.builder import build_graph, load_graph_data
from src.detection.detector import detect_patterns
from src.detection.rules import DetectionRules
from .features import FEATURE_COLUMNS, RELATIONSHIP_FEATURES, extract_account_features
from .pipeline import (future_account_labels, observed_account_labels, scenario_groups,
                       select_temporal_cutoff, select_detection_cutoff, train_and_evaluate,
                       predict_accounts, save_model, model_explanations, compare_rule_findings)


def main() -> None:
    parser = argparse.ArgumentParser(description="Train and compare leakage-aware account classifiers")
    parser.add_argument("--accounts", default="data/raw/accounts.csv")
    parser.add_argument("--transactions", default="data/raw/transactions.csv")
    parser.add_argument("--output-dir", default="outputs/ml")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--threshold", type=float, default=None, help="Use fixed threshold; otherwise maximize validation recall under the FPR ceiling")
    parser.add_argument("--target-fpr", type=float, default=0.05, help="Maximum validation false-positive rate used when selecting a threshold")
    parser.add_argument("--repeats", type=int, default=1, help="Run grouped evaluation with this many deterministic seeds")
    parser.add_argument("--feature-fraction", type=float, default=0.7, help="Chronological fraction used for feature observation window")
    parser.add_argument("--task", choices=("early-detection", "beforehand"), default="early-detection",
                        help="Score after suspicious activity begins, or predict later participation from earlier activity")
    parser.add_argument("--detection-delay-minutes", type=int, default=6,
                        help="For early detection, minutes after the first suspicious transfer before scoring")
    parser.add_argument("--without-relationship-features", action="store_true", help="Compare against the same data without relationship history features")
    args = parser.parse_args()
    accounts, transactions = load_graph_data(args.accounts, args.transactions)
    if args.task == "early-detection":
        cutoff = select_detection_cutoff(transactions, delay_minutes=args.detection_delay_minutes)
        labels = observed_account_labels(accounts, transactions, cutoff)
        groups = scenario_groups(accounts, transactions)
    else:
        cutoff = select_temporal_cutoff(transactions, train_fraction=args.feature_fraction)
        labels = future_account_labels(accounts, transactions, cutoff)
        groups = scenario_groups(accounts, transactions, cutoff=cutoff)
    features = extract_account_features(accounts, transactions, cutoff=cutoff)
    columns = [column for column in FEATURE_COLUMNS if not args.without_relationship_features or column not in RELATIONSHIP_FEATURES]
    try:
        results = [train_and_evaluate(features, labels, groups, seed=args.seed + offset, threshold=args.threshold, max_false_positive_rate=args.target_fpr, feature_columns=columns) for offset in range(args.repeats)]
    except ValueError as error:
        raise SystemExit(f"Cannot run leakage-safe model evaluation on this dataset: {error}. Generate more independent labeled scenarios or use controlled fixtures.") from error
    output = Path(args.output_dir); output.mkdir(parents=True, exist_ok=True)
    result = results[-1]
    summary = {"task": args.task, "label_definition": "accounts with suspicious transfers observed by action time" if args.task == "early-detection" else "accounts participating in suspicious transfers after feature cutoff",
               "class_distribution": labels.target.value_counts().sort_index().to_dict(), "scores": result["scores"],
               "temporal_cutoff": cutoff.isoformat(), "feature_fraction": args.feature_fraction,
               "repeated_evaluation": {"seeds": [args.seed + i for i in range(args.repeats)], "mean_test_metrics": {}, "std_test_metrics": {}},
               "pattern_metrics": {}}
    summary["feature_columns"] = columns
    for model_name in result["scores"]:
        metric_names = result["scores"][model_name]["test_metrics"]
        numeric_keys = [key for key, value in metric_names.items() if isinstance(value, (int, float))]
        summary["repeated_evaluation"]["mean_test_metrics"][model_name] = {
            key: float(np.mean([run["scores"][model_name]["test_metrics"][key] for run in results])) for key in numeric_keys
        }
        summary["repeated_evaluation"]["std_test_metrics"][model_name] = {
            key: float(np.std([run["scores"][model_name]["test_metrics"][key] for run in results], ddof=1 if len(results) > 1 else 0))
            for key in numeric_keys
        }
    test_ids = set(features.iloc[result["split"]["test"]].account_id.astype(str))
    strata_map = groups.attrs.get("strata_by_group", {})
    group_values = groups.reindex(features.account_id.astype(str)).to_numpy()
    summary["split_group_pattern_counts"] = {
        split_name: pd.Series([strata_map.get(group, "unknown") for group in group_values[indices]]).value_counts().to_dict()
        for split_name, indices in result["split"].items()
    }
    summary["split_independent_group_counts"] = {
        split_name: pd.Series([strata_map.get(group, "unknown") for group in set(group_values[indices])]).value_counts().to_dict()
        for split_name, indices in result["split"].items()
    }
    prediction_frames = []
    account_group = dict(zip(features.account_id.astype(str), group_values))
    for run in results:
        for frame in run["test_predictions"].values():
            frame = frame.copy()
            frame["pattern_group"] = [strata_map.get(account_group[a], "normal") for a in frame.account_id]
            prediction_frames.append(frame)
    pd.concat(prediction_frames, ignore_index=True).to_csv(output / "heldout_account_predictions.csv", index=False)
    test_labels = labels.loc[labels.account_id.astype(str).isin(test_ids)].copy()
    rf_predictions = predict_accounts(result["models"]["random_forest"], features.loc[features.account_id.astype(str).isin(test_ids)], threshold=result["scores"]["random_forest"]["threshold"])
    if len(transactions) <= 5000:
        rule_transactions = transactions
        if args.task == "early-detection":
            tx_times = pd.to_datetime(transactions.timestamp, errors="coerce", utc=True, format="ISO8601")
            rule_transactions = transactions.loc[tx_times.le(cutoff)]
        rule_findings = detect_patterns(build_graph(accounts, rule_transactions), DetectionRules())
        summary["rule_vs_ml_test"] = compare_rule_findings(rule_findings, rf_predictions, labels, test_ids)
    else:
        summary["rule_vs_ml_test"] = {"skipped": "rule cycle enumeration is limited to datasets of at most 5,000 transactions"}
    all_times = pd.to_datetime(transactions.timestamp, errors="coerce", utc=True, format="ISO8601")
    suspicious_mask = pd.to_numeric(transactions.is_suspicious, errors="coerce").eq(1)
    event_mask = all_times.le(cutoff) if args.task == "early-detection" else all_times.gt(cutoff)
    evaluated_suspicious = transactions.loc[event_mask & suspicious_mask]
    test_rows = features.loc[features.account_id.astype(str).isin(test_ids)].copy()
    test_probabilities = result["models"]["random_forest"].predict_proba(test_rows[FEATURE_COLUMNS])[:, 1]
    test_threshold = result["scores"]["random_forest"]["threshold"]
    test_predictions = (test_probabilities >= test_threshold).astype(int)
    for pattern in sorted(set(evaluated_suspicious.pattern_type)):
        involved = set(evaluated_suspicious.loc[evaluated_suspicious.pattern_type.eq(pattern), "sender_id"].astype(str)) | set(evaluated_suspicious.loc[evaluated_suspicious.pattern_type.eq(pattern), "receiver_id"].astype(str))
        pattern_truth = test_rows.account_id.astype(str).isin(involved).astype(int)
        from sklearn.metrics import precision_score, recall_score, f1_score
        summary["pattern_metrics"][pattern] = {"test_accounts": len(test_rows), "positive_accounts": int(pattern_truth.sum()),
            "precision_one_vs_rest": float(precision_score(pattern_truth, test_predictions, zero_division=0)),
            "recall_one_vs_rest": float(recall_score(pattern_truth, test_predictions, zero_division=0)),
            "f1_one_vs_rest": float(f1_score(pattern_truth, test_predictions, zero_division=0))}
    for name, model in result["models"].items():
        save_model(model, output / f"{name}.joblib")
        summary.setdefault("explanations", {})[name] = model_explanations(model)
    (output / "metrics.json").write_text(json.dumps(summary, indent=2, default=float) + "\n", encoding="utf-8")
    print("Account class distribution:", summary["class_distribution"])
    for name, values in result["scores"].items():
        print(name, json.dumps(values["test_metrics"], sort_keys=True))
    print(f"Results and trusted local model artifacts: {output}")


if __name__ == "__main__":
    main()
