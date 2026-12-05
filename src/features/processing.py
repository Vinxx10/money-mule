"""Validation, loading, and feature engineering for transaction datasets."""

from __future__ import annotations

from dataclasses import dataclass
from math import log1p
from pathlib import Path

import pandas as pd


REQUIRED_TRANSACTION_COLUMNS = {
    "transaction_id",
    "sender_account",
    "receiver_account",
    "amount",
    "timestamp",
}
TRANSACTION_COLUMN_ALIASES = {"sender_id": "sender_account", "receiver_id": "receiver_account"}
REQUIRED_ACCOUNT_COLUMNS = {"account_id"}


@dataclass
class ValidationReport:
    total_rows: int
    valid_rows: int
    duplicate_rows: int
    invalid_rows: int
    issues: list[str]


@dataclass
class ProcessedDataset:
    transactions: pd.DataFrame
    account_features: pd.DataFrame
    transaction_features: pd.DataFrame
    graph_records: pd.DataFrame
    report: ValidationReport
    accounts: pd.DataFrame | None = None
    scenario_labels: pd.DataFrame | None = None


def load_transactions(path: str | Path) -> pd.DataFrame:
    """Load a transaction CSV while preserving source values for validation."""
    return pd.read_csv(path)


def load_accounts(path: str | Path) -> pd.DataFrame:
    """Load account records while retaining their metadata columns."""
    accounts = pd.read_csv(path)
    missing = REQUIRED_ACCOUNT_COLUMNS - set(accounts.columns)
    if missing:
        raise ValueError(f"missing required account columns: {sorted(missing)}")
    return accounts


def validate_transactions(transactions: pd.DataFrame) -> ValidationReport:
    transactions = _normalize_transaction_columns(transactions)
    missing = REQUIRED_TRANSACTION_COLUMNS - set(transactions.columns)
    if missing:
        raise ValueError(f"missing required transaction columns: {sorted(missing)}")
    duplicate_rows = int(transactions.duplicated(subset=["transaction_id"]).sum())
    numeric_amount = pd.to_numeric(transactions["amount"], errors="coerce")
    timestamps = pd.to_datetime(transactions["timestamp"], errors="coerce", utc=True)
    invalid_mask = (
        transactions[["transaction_id", "sender_account", "receiver_account"]].isna().any(axis=1)
        | numeric_amount.isna()
        | (numeric_amount <= 0)
        | timestamps.isna()
        | (transactions["sender_account"] == transactions["receiver_account"])
    )
    issues: list[str] = []
    if duplicate_rows:
        issues.append(f"{duplicate_rows} duplicate transaction IDs")
    if int(invalid_mask.sum()):
        issues.append(f"{int(invalid_mask.sum())} malformed transaction rows")
    return ValidationReport(len(transactions), len(transactions) - int(invalid_mask.sum()), duplicate_rows, int(invalid_mask.sum()), issues)


def _clean_transactions(transactions: pd.DataFrame) -> pd.DataFrame:
    result = _normalize_transaction_columns(transactions)
    result["amount"] = pd.to_numeric(result["amount"], errors="coerce")
    result["timestamp"] = pd.to_datetime(result["timestamp"], errors="coerce", utc=True)
    valid = (
        result["transaction_id"].notna()
        & result["sender_account"].notna()
        & result["receiver_account"].notna()
        & result["amount"].notna()
        & (result["amount"] > 0)
        & result["timestamp"].notna()
        & (result["sender_account"] != result["receiver_account"])
    )
    return result.loc[valid].drop_duplicates(subset=["transaction_id"], keep="first").reset_index(drop=True)


def _normalize_transaction_columns(transactions: pd.DataFrame) -> pd.DataFrame:
    """Accept both simulator endpoint names and the original processor names."""
    result = transactions.copy()
    for current, canonical in TRANSACTION_COLUMN_ALIASES.items():
        if current in result.columns and canonical not in result.columns:
            result = result.rename(columns={current: canonical})
    return result


def build_transaction_features(transactions: pd.DataFrame) -> pd.DataFrame:
    result = transactions[["transaction_id", "amount", "timestamp"]].copy()
    result["hour"] = result["timestamp"].dt.hour
    result["day_of_week"] = result["timestamp"].dt.dayofweek
    result["is_weekend"] = result["day_of_week"] >= 5
    result["log_amount"] = result["amount"].map(lambda value: log1p(float(value)))
    return result


def build_account_features(transactions: pd.DataFrame, accounts: pd.DataFrame | None = None) -> pd.DataFrame:
    incoming = transactions.groupby("receiver_account").agg(
        incoming_value=("amount", "sum"), incoming_count=("amount", "size"),
        average_incoming=("amount", "mean"), max_incoming=("amount", "max"),
    ).rename_axis("account_id")
    outgoing = transactions.groupby("sender_account").agg(
        outgoing_value=("amount", "sum"), outgoing_count=("amount", "size"),
        average_outgoing=("amount", "mean"), max_outgoing=("amount", "max"),
    ).rename_axis("account_id")
    counterparties = pd.concat(
        [transactions[["sender_account", "receiver_account"]].rename(columns={"sender_account": "account_id", "receiver_account": "counterparty"}),
         transactions[["sender_account", "receiver_account"]].rename(columns={"receiver_account": "account_id", "sender_account": "counterparty"})]
    ).groupby("account_id")["counterparty"].nunique().rename("unique_counterparties")
    features = incoming.join(outgoing, how="outer").join(counterparties, how="outer")
    if accounts is not None:
        if "account_id" not in accounts.columns:
            raise ValueError("account dataset must include account_id")
        if accounts["account_id"].duplicated().any():
            raise ValueError("account IDs must be unique")
        features = features.reindex(features.index.union(pd.Index(accounts["account_id"].astype(str), name="account_id")))
    features = features.reset_index()
    features["total_value"] = features["incoming_value"] + features["outgoing_value"]
    features["total_count"] = features["incoming_count"] + features["outgoing_count"]
    outgoing_values = features["outgoing_value"].astype(float)
    features["in_out_value_ratio"] = (
        features["incoming_value"].astype(float)
        .div(outgoing_values.where(outgoing_values.ne(0)))
        .fillna(0.0)
    )
    # Fill numeric aggregates column by column so pandas never needs to
    # downcast an object block while filling missing values.
    numeric_columns = features.select_dtypes(include="number").columns
    features[numeric_columns] = features[numeric_columns].fillna(0)
    if accounts is not None:
        features = accounts.merge(features, on="account_id", how="left", validate="one_to_one")
        numeric_columns = features.select_dtypes(include="number").columns
        features[numeric_columns] = features[numeric_columns].fillna(0)
    return features


def process_transactions(transactions: pd.DataFrame, accounts: pd.DataFrame | None = None) -> ProcessedDataset:
    report = validate_transactions(transactions)
    clean = _clean_transactions(transactions)
    tx_features = build_transaction_features(clean)
    account_features = build_account_features(clean, accounts)
    graph_records = clean[["sender_account", "receiver_account", "amount", "timestamp", "transaction_id"]].copy()
    labels = None
    if "is_suspicious" in clean.columns:
        label_columns = [name for name in ("transaction_id", "is_suspicious", "pattern_type", "scenario_id") if name in clean.columns]
        labels = clean[label_columns].copy()
    return ProcessedDataset(clean, account_features, tx_features, graph_records, report, accounts, labels)


def process_dataset(transactions_path: str | Path, accounts_path: str | Path) -> ProcessedDataset:
    """Load and process the paired raw account and transaction CSV files."""
    return process_transactions(load_transactions(transactions_path), load_accounts(accounts_path))


def summarize_dataset(processed: ProcessedDataset) -> dict[str, int | float | str | dict[str, int]]:
    transactions = processed.transactions
    return {
        "transaction_count": len(transactions),
        "total_transaction_rows": processed.report.total_rows,
        "account_count": len(processed.accounts) if processed.accounts is not None else len(processed.account_features),
        "active_account_count": int((processed.account_features["total_count"] > 0).sum()),
        "inactive_account_count": int((processed.account_features["total_count"] == 0).sum()),
        "total_value": float(transactions["amount"].sum()),
        "start_timestamp": transactions["timestamp"].min().isoformat() if len(transactions) else "",
        "end_timestamp": transactions["timestamp"].max().isoformat() if len(transactions) else "",
        "invalid_rows": processed.report.invalid_rows,
        "duplicate_rows": processed.report.duplicate_rows,
        "suspicious_transaction_count": int((transactions.get("is_suspicious", pd.Series(dtype=int)) == 1).sum()),
        "normal_transaction_count": int((transactions.get("is_suspicious", pd.Series(dtype=int)) == 0).sum()) if "is_suspicious" in transactions else len(transactions),
        "pattern_counts": transactions["pattern_type"].value_counts().sort_index().astype(int).to_dict() if "pattern_type" in transactions else {},
    }


__all__ = ["ProcessedDataset", "ValidationReport", "load_accounts", "load_transactions", "validate_transactions", "process_transactions", "process_dataset", "summarize_dataset"]
