import pandas as pd

from src.features.processing import process_dataset, process_transactions, summarize_dataset


def test_processing_filters_invalid_and_duplicate_rows() -> None:
    frame = pd.DataFrame([
        {"transaction_id": "1", "sender_account": "A", "receiver_account": "B", "amount": "10", "timestamp": "2024-01-01T10:00:00Z"},
        {"transaction_id": "1", "sender_account": "A", "receiver_account": "B", "amount": "10", "timestamp": "2024-01-01T10:00:00Z"},
        {"transaction_id": "2", "sender_account": "B", "receiver_account": "B", "amount": -2, "timestamp": "bad"},
    ])
    processed = process_transactions(frame)
    assert len(processed.transactions) == 1
    assert processed.report.duplicate_rows == 1
    assert processed.report.invalid_rows == 1


def test_features_and_summary_are_created() -> None:
    frame = pd.DataFrame([
        {"transaction_id": "1", "sender_account": "A", "receiver_account": "B", "amount": 10, "timestamp": "2024-01-01T10:00:00Z"},
        {"transaction_id": "2", "sender_account": "B", "receiver_account": "C", "amount": 20, "timestamp": "2024-01-02T11:00:00Z"},
    ])
    processed = process_transactions(frame)
    summary = summarize_dataset(processed)
    assert summary["transaction_count"] == 2
    assert summary["account_count"] == 3
    assert {"total_value", "unique_counterparties"}.issubset(processed.account_features.columns)
    assert {"hour", "day_of_week", "log_amount"}.issubset(processed.transaction_features.columns)


def test_account_dataset_keeps_inactive_accounts_and_full_summary(tmp_path) -> None:
    accounts = pd.DataFrame([
        {"account_id": "A", "account_age_days": 100, "account_type": "personal", "initial_balance": 500},
        {"account_id": "B", "account_age_days": 200, "account_type": "business", "initial_balance": 800},
        {"account_id": "C", "account_age_days": 300, "account_type": "personal", "initial_balance": 1000},
    ])
    transactions = pd.DataFrame([
        {"transaction_id": "1", "sender_id": "A", "receiver_id": "B", "amount": 25, "timestamp": "2024-01-01T10:00:00Z", "is_suspicious": 0, "pattern_type": "normal", "scenario_id": ""},
        {"transaction_id": "2", "sender_id": "B", "receiver_id": "A", "amount": 40, "timestamp": "2024-01-01T11:00:00Z", "is_suspicious": 1, "pattern_type": "circular", "scenario_id": "SCN-1"},
    ])
    accounts.to_csv(tmp_path / "accounts.csv", index=False)
    transactions.to_csv(tmp_path / "transactions.csv", index=False)
    processed = process_dataset(tmp_path / "transactions.csv", tmp_path / "accounts.csv")
    by_account = processed.account_features.set_index("account_id")
    summary = summarize_dataset(processed)
    assert list(by_account.index) == ["A", "B", "C"]
    assert by_account.loc["C", "total_count"] == 0
    assert by_account.loc["C", "account_type"] == "personal"
    assert summary["account_count"] == 3
    assert summary["active_account_count"] == 2
    assert summary["inactive_account_count"] == 1
    assert summary["suspicious_transaction_count"] == 1
    assert summary["pattern_counts"] == {"circular": 1, "normal": 1}
