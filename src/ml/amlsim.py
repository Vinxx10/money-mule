"""Train the account models on AMLSim's bundled node-labeled sample."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import re
import tarfile

import networkx as nx
import numpy as np
import pandas as pd

from .features import FEATURE_COLUMNS
from .pipeline import train_and_evaluate, save_model, load_model, model_explanations, _metrics


def load_amlsim_archive(path: str | Path) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """Read nodes/transactions directly from a sample archive without altering it."""
    archive_path = Path(path)
    try:
        archive = tarfile.open(archive_path, mode="r:gz")
    except (OSError, tarfile.TarError) as error:
        raise ValueError(f"cannot read AMLSim archive {archive_path}: {error}") from error
    with archive:
        members = {Path(member.name).name: member for member in archive.getmembers() if member.isfile()}
        if not {"metadata.txt", "nodes.csv", "transactions.csv"}.issubset(members):
            raise ValueError("archive must contain metadata.txt, nodes.csv, and transactions.csv")
        def read_csv(name: str) -> pd.DataFrame:
            stream = archive.extractfile(members[name])
            if stream is None:
                raise ValueError(f"could not read {name} from archive")
            with stream:
                return pd.read_csv(stream)
        accounts_raw = read_csv("nodes.csv")
        transactions_raw = read_csv("transactions.csv")
        metadata_stream = archive.extractfile(members["metadata.txt"])
        metadata = metadata_stream.read().decode("utf-8", errors="replace") if metadata_stream else ""

    required_accounts = {"nodeid", "isFraud", "init_balance"}
    required_transactions = {"sourceNodeId", "targetNodeId", "value", "time"}
    if required_accounts - set(accounts_raw.columns):
        raise ValueError(f"nodes.csv missing columns: {sorted(required_accounts - set(accounts_raw.columns))}")
    if required_transactions - set(transactions_raw.columns):
        raise ValueError(f"transactions.csv missing columns: {sorted(required_transactions - set(transactions_raw.columns))}")

    fraud = pd.to_numeric(accounts_raw.isFraud, errors="coerce")
    if fraud.isna().any() or not fraud.isin([0, 1]).all():
        raise ValueError("nodes.csv isFraud must contain only 0/1 values")
    account_ids = accounts_raw.nodeid.astype(str)
    accounts = pd.DataFrame({
        "account_id": account_ids,
        # AMLSim's sample does not provide these fields; missing age is left
        # missing for the training-only imputer, and account type is unknown.
        "account_age_days": np.nan,
        "account_type": "unknown",
        "initial_balance": pd.to_numeric(accounts_raw.init_balance, errors="coerce"),
        "target": fraud.astype(int),
    })
    if accounts.account_id.duplicated().any():
        raise ValueError("nodes.csv contains duplicate node IDs")

    tx = transactions_raw.copy()
    tx["amount"] = pd.to_numeric(tx.value, errors="coerce")
    tx["time_step"] = pd.to_numeric(tx.time, errors="coerce")
    tx = tx.dropna(subset=["sourceNodeId", "targetNodeId", "amount", "time_step"]).copy()
    tx["sender_id"] = tx.sourceNodeId.astype(str)
    tx["receiver_id"] = tx.targetNodeId.astype(str)
    # The sample gives an ordered integer step, not a calendar timestamp or
    # step duration. One step is represented as one day solely so the existing
    # temporal feature interface can consume it; absolute-time interpretation
    # is not claimed, and the report discloses this assumption.
    tx["timestamp"] = pd.Timestamp("2000-01-01", tz="UTC") + pd.to_timedelta(tx.time_step, unit="D")
    tx["transaction_id"] = [f"AMLSIM-{index:07d}" for index in range(len(tx))]
    known_accounts = set(accounts.account_id)
    invalid_refs = ~tx.sender_id.isin(known_accounts) | ~tx.receiver_id.isin(known_accounts)
    if invalid_refs.any():
        raise ValueError(f"transactions.csv contains {int(invalid_refs.sum())} unknown account references")
    transactions = tx[["transaction_id", "sender_id", "receiver_id", "amount", "timestamp", "time_step"]].copy()

    metadata_count = re.search(r"nodes:\s*[\d,]+\s*\(([\d,]+)\s+fraud nodes\)", metadata)
    metadata_fraud_count = int(metadata_count.group(1).replace(",", "")) if metadata_count else None
    report = {
        "archive": str(archive_path),
        "metadata": metadata.strip(),
        "accounts": len(accounts),
        "transactions": len(transactions),
        "account_fraud_count_from_nodes_csv": int(accounts.target.sum()),
        "account_normal_count_from_nodes_csv": int(accounts.target.eq(0).sum()),
        "metadata_fraud_count": metadata_fraud_count,
        "metadata_label_count_mismatch": metadata_fraud_count is not None and metadata_fraud_count != int(accounts.target.sum()),
        "time_step_min": float(tx.time_step.min()),
        "time_step_max": float(tx.time_step.max()),
    }
    return accounts, transactions, report


def account_stratified_groups(accounts: pd.DataFrame) -> pd.Series:
    """Use accounts as split units because AMLSim archive has no scenario IDs."""
    labels = accounts.set_index("account_id").target.astype(int)
    groups = pd.Series(labels.index, index=labels.index, name="group")
    groups.attrs["strata_by_group"] = {
        account: "normal" if target == 0 else "suspicious:amlsim"
        for account, target in labels.items()
    }
    return groups


def fraud_component_summary(accounts: pd.DataFrame, transactions: pd.DataFrame) -> dict:
    """Describe connected components among fraud-labeled endpoints."""
    positive_ids = set(accounts.loc[accounts.target.eq(1), "account_id"])
    graph = nx.Graph()
    graph.add_nodes_from(positive_ids)
    graph.add_edges_from(
        (row.sender_id, row.receiver_id)
        for row in transactions.itertuples(index=False)
        if row.sender_id in positive_ids and row.receiver_id in positive_ids
    )
    sizes = sorted((len(component) for component in nx.connected_components(graph)), reverse=True)
    return {"component_count": len(sizes), "largest_component_sizes": sizes[:10], "single_account_components": sum(size == 1 for size in sizes)}


def extract_amlsim_features(accounts: pd.DataFrame, transactions: pd.DataFrame) -> pd.DataFrame:
    """Build lightweight account summaries without expensive all-graph metrics."""
    tx = transactions.copy()
    incoming = tx.groupby("receiver_id").amount.agg(
        incoming_count="size", total_incoming="sum", average_incoming="mean", maximum_incoming="max"
    )
    outgoing = tx.groupby("sender_id").amount.agg(
        outgoing_count="size", total_outgoing="sum", average_outgoing="mean", maximum_outgoing="max"
    )
    senders = tx.groupby("receiver_id").sender_id.nunique().rename("unique_senders")
    receivers = tx.groupby("sender_id").receiver_id.nunique().rename("unique_receivers")
    frame = accounts[["account_id", "account_age_days", "initial_balance", "account_type"]].copy()
    for table in (incoming, outgoing, senders, receivers):
        table.index = table.index.astype(str)
        frame = frame.merge(table, left_on="account_id", right_index=True, how="left")
    frame["account_age_days"] = frame.account_age_days.fillna(0)

    step = pd.to_numeric(tx.time_step, errors="coerce")
    origin = float(step.max())
    tx["time_step"] = step
    tx["activity"] = 1
    for window, column in ((1, "tx_count_1d"), (7, "tx_count_7d"), (30, "tx_count_30d")):
        recent = tx.loc[tx.time_step >= origin - window]
        counts = pd.concat([recent.sender_id, recent.receiver_id]).value_counts()
        frame[column] = frame.account_id.map(counts).fillna(0)
    recent = tx.loc[tx.time_step >= origin - 7]
    counterparties: dict[str, set[str]] = {}
    for account, group in recent.groupby("sender_id"):
        counterparties.setdefault(str(account), set()).update(group.receiver_id.astype(str))
    for account, group in recent.groupby("receiver_id"):
        counterparties.setdefault(str(account), set()).update(group.sender_id.astype(str))
    frame["unique_counterparties_7d"] = frame.account_id.map(
        {account: len(values) for account, values in counterparties.items()}
    ).fillna(0)

    # The archive gives integer steps but no documented step duration. Hourly,
    # pass-through, PageRank, and motif features are therefore unavailable;
    # keep their schema columns constant instead of assigning guessed values.
    unavailable = {
        "average_intertransfer_minutes", "rapid_pass_through_ratio", "tx_count_1h", "tx_count_6h",
        "pagerank", "rapid_chain_indicator", "circular_indicator", "pass_through_indicator",
        "max_sender_fan_out_1h", "max_receiver_fan_in_1h",
        "recent_new_sender_count_1h", "recent_new_receiver_count_1h",
        "recent_known_sender_fraction_1h", "recent_known_receiver_fraction_1h",
        "activity_change_1h", "prior_pair_frequency_1h",
        "activity_change_1h", "prior_pair_frequency_1h",
    }
    for column in unavailable:
        frame[column] = 0.0
    frame["in_degree"] = frame.incoming_count.fillna(0)
    frame["out_degree"] = frame.outgoing_count.fillna(0)
    frame["degree_centrality"] = (frame.in_degree + frame.out_degree) / max(1, len(frame) - 1)
    frame["fan_in_indicator"] = (frame.unique_senders.fillna(0) >= 6).astype(int)
    frame["fan_out_indicator"] = (frame.unique_receivers.fillna(0) >= 6).astype(int)
    frame["account_type_business"] = 0
    return frame[["account_id", *FEATURE_COLUMNS]].replace([np.inf, -np.inf], np.nan).fillna(0)


def run_amlsim_training(archive_path: str | Path, output_dir: str | Path, *, seed: int = 42, repeats: int = 3, target_fpr: float = 0.05) -> dict:
    accounts, transactions, report = load_amlsim_archive(archive_path)
    features = extract_amlsim_features(accounts, transactions)
    labels = accounts[["account_id", "target"]].copy()
    groups = account_stratified_groups(accounts)
    try:
        runs = [train_and_evaluate(
            features, labels, groups, seed=seed + offset,
            max_false_positive_rate=target_fpr,
        ) for offset in range(repeats)]
    except ValueError as error:
        raise ValueError(f"AMLSim account-level evaluation could not run: {error}") from error

    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    final_run = runs[-1]
    report.update({
        "evaluation_type": "account-stratified transductive exploratory split",
        "label_source": "nodes.csv isFraud",
        "features_use_transactions_through": "maximum transaction time_step",
        "time_assumption": "integer time_step mapped to one day per step for temporal feature windows; exact real duration is not specified in this archive",
        "feature_limitations": "fast transaction aggregates and degrees are used; PageRank, rapid chains, cycles, pass-through, and hourly-window features are left constant because the source time-step duration and scenario labels are unavailable",
        "split_limitation": "archive has no alert/scenario IDs; accounts from the same laundering pattern may occur in train and test. Fraud-only component summary is descriptive, not used as a scenario split.",
        "fraud_only_component_summary": fraud_component_summary(accounts, transactions),
        "threshold_fpr_target": target_fpr,
        "seeds": [seed + offset for offset in range(repeats)],
        "scores": final_run["scores"],
        "mean_test_metrics": {},
        "std_test_metrics": {},
        "split_account_counts": {},
    })
    for model_name in final_run["scores"]:
        keys = [key for key, value in final_run["scores"][model_name]["test_metrics"].items() if isinstance(value, (int, float))]
        report["mean_test_metrics"][model_name] = {
            key: float(np.mean([run["scores"][model_name]["test_metrics"][key] for run in runs])) for key in keys
        }
        report["std_test_metrics"][model_name] = {
            key: float(np.std([run["scores"][model_name]["test_metrics"][key] for run in runs], ddof=1 if len(runs) > 1 else 0)) for key in keys
        }
    for split_name, indices in final_run["split"].items():
        subset = labels.iloc[indices]
        report["split_account_counts"][split_name] = {
            "accounts": len(subset), "normal": int(subset.target.eq(0).sum()), "suspicious": int(subset.target.eq(1).sum())
        }

    prediction_frames = []
    for run in runs:
        for predictions in run["test_predictions"].values():
            prediction_frames.append(predictions)
    pd.concat(prediction_frames, ignore_index=True).to_csv(output / "heldout_account_predictions.csv", index=False)
    for model_name, model in final_run["models"].items():
        save_model(model, output / f"{model_name}.joblib")
        report.setdefault("explanations", {})[model_name] = model_explanations(model)
    (output / "metrics.json").write_text(json.dumps(report, indent=2, default=float) + "\n", encoding="utf-8")
    return report


def evaluate_external_archives(model_dir: str | Path, archive_paths: list[str | Path]) -> dict:
    """Evaluate saved models on separate AMLSim archives without refitting or retuning."""
    model_dir = Path(model_dir)
    metrics_path = model_dir / "metrics.json"
    if not metrics_path.is_file():
        raise ValueError(f"training report not found: {metrics_path}")
    report = json.loads(metrics_path.read_text(encoding="utf-8"))
    model_names = list(report["scores"])
    models = {}
    for name in model_names:
        path = model_dir / f"{name}.joblib"
        if not path.is_file():
            raise ValueError(f"trained model not found: {path}")
        models[name] = load_model(path)

    evaluation: dict = {
        "protocol": "source-archive holdout; models and validation-selected thresholds are frozen",
        "scenario_id_limit": "archives do not expose scenario IDs; each external archive is a distinct simulation sample, but individual scenario groups cannot be isolated",
        "archives": {},
    }
    prediction_frames = []
    for archive_path in archive_paths:
        accounts, transactions, data_report = load_amlsim_archive(archive_path)
        features = extract_amlsim_features(accounts, transactions)
        labels = accounts.target.astype(int).to_numpy()
        archive_name = Path(archive_path).stem.replace(".tgz", "")
        one_archive = {
            "data": data_report,
            "class_prevalence": float(labels.mean()),
            "majority_class_accuracy_baseline": float(max(labels.mean(), 1 - labels.mean())),
            "models": {},
        }
        for name, model in models.items():
            threshold = float(report["scores"][name]["threshold"])
            probabilities = model.predict_proba(features[FEATURE_COLUMNS])[:, 1]
            measured = _metrics(labels, probabilities, threshold)
            one_archive["models"][name] = {"threshold_from_combined_archive_validation": threshold, "test_metrics": measured}
            prediction_frames.append(pd.DataFrame({
                "archive": archive_name,
                "account_id": accounts.account_id.astype(str),
                "true_target": labels,
                "score": probabilities,
                "predicted_suspicious": (probabilities >= threshold).astype(int),
                "threshold": threshold,
                "model": name,
            }))
        evaluation["archives"][archive_name] = one_archive

    report["external_archive_test"] = evaluation
    pd.concat(prediction_frames, ignore_index=True).to_csv(model_dir / "external_archive_predictions.csv", index=False)
    metrics_path.write_text(json.dumps(report, indent=2, default=float) + "\n", encoding="utf-8")
    return evaluation


def main() -> None:
    parser = argparse.ArgumentParser(description="Train the account models on a bundled AMLSim sample archive")
    parser.add_argument("--archive", default="AMLSim/sample/20K_fanin200cycle200.tgz")
    parser.add_argument("--output-dir", default="outputs/ml_amlsim")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--target-fpr", type=float, default=0.05)
    parser.add_argument("--evaluate-external", action="store_true", help="Evaluate saved models on the cycle-only and fan-in-only archives without retraining")
    parser.add_argument("--external-archive", action="append", help="Additional AMLSim archive to use for frozen-model evaluation; may be repeated")
    args = parser.parse_args()
    if args.evaluate_external:
        external = args.external_archive or [
            "AMLSim/sample/20K_cycle200.tgz",
            "AMLSim/sample/20K_fanin200.tgz",
        ]
        try:
            result = evaluate_external_archives(args.output_dir, external)
        except ValueError as error:
            raise SystemExit(str(error)) from error
        for archive, values in result["archives"].items():
            print(f"External test: {archive}")
            for model, metrics in values["models"].items():
                print(model, json.dumps(metrics["test_metrics"], sort_keys=True))
        print("External metrics and predictions saved under:", args.output_dir)
        return
    try:
        report = run_amlsim_training(args.archive, args.output_dir, seed=args.seed, repeats=args.repeats, target_fpr=args.target_fpr)
    except ValueError as error:
        raise SystemExit(str(error)) from error
    print("Accounts:", report["accounts"], "transactions:", report["transactions"])
    print("Account labels:", {"normal": report["account_normal_count_from_nodes_csv"], "suspicious": report["account_fraud_count_from_nodes_csv"]})
    print("Metadata label-count mismatch:", report["metadata_label_count_mismatch"])
    for model, metrics in report["mean_test_metrics"].items():
        print(model, json.dumps(metrics, sort_keys=True))
    print("Results and models:", args.output_dir)


if __name__ == "__main__":
    main()
