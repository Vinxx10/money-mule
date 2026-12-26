"""Compare observation times using a fixed account target and scenario splits."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from graph.builder import load_graph_data
from .features import extract_account_features
from .pipeline import observed_account_labels, scenario_groups, select_detection_cutoff, train_and_evaluate


def compare(accounts_path, transactions_path, output_dir, repeats=3, seed=42):
    accounts, transactions = load_graph_data(accounts_path, transactions_path)
    delays = (3, 6, 12)
    cutoffs = {delay: select_detection_cutoff(transactions, delay_minutes=delay) for delay in delays}
    labels = observed_account_labels(accounts, transactions, cutoffs[12])
    groups = scenario_groups(accounts, transactions)
    report = {"target": "account involved in a labeled suspicious transfer by minute 12",
              "cutoffs": {str(k): v.isoformat() for k, v in cutoffs.items()}, "delays": {}}
    predictions = []
    for delay in delays:
        features = extract_account_features(accounts, transactions, cutoff=cutoffs[delay])
        runs = [train_and_evaluate(features, labels, groups, seed=seed + i) for i in range(repeats)]
        means = {}
        for name in runs[0]["scores"]:
            keys = [k for k, v in runs[0]["scores"][name]["test_metrics"].items() if isinstance(v, (int, float))]
            means[name] = {k: float(np.mean([r["scores"][name]["test_metrics"][k] for r in runs])) for k in keys}
            for run in runs:
                frame = run["test_predictions"][name].copy()
                frame["delay_minutes"] = delay
                predictions.append(frame)
        report["delays"][str(delay)] = means
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    (output / "metrics.json").write_text(json.dumps(report, indent=2) + "\n")
    pd.concat(predictions, ignore_index=True).to_csv(output / "heldout_predictions.csv", index=False)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--accounts", required=True)
    parser.add_argument("--transactions", required=True)
    parser.add_argument("--output-dir", default="outputs/ml_fixed_cohort")
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    print(json.dumps(compare(args.accounts, args.transactions, args.output_dir, args.repeats, args.seed), indent=2))
