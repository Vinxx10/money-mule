from pathlib import Path
import pandas as pd


ACCOUNT_COLUMNS = {"account_id", "account_age_days", "account_type", "initial_balance"}
TRANSACTION_COLUMNS = {"transaction_id", "sender_id", "receiver_id", "amount", "timestamp", "is_suspicious", "pattern_type", "scenario_id"}
PATTERNS = {"normal", "rapid_chain", "fan_in", "fan_out", "circular"}


def validate_datasets(accounts: pd.DataFrame, transactions: pd.DataFrame) -> None:
    missing_accounts = ACCOUNT_COLUMNS - set(accounts.columns)
    missing_transactions = TRANSACTION_COLUMNS - set(transactions.columns)
    if missing_accounts or missing_transactions:
        raise ValueError(f"missing columns: accounts={sorted(missing_accounts)}, transactions={sorted(missing_transactions)}")
    if not accounts["account_id"].is_unique:
        raise ValueError("account IDs must be unique")
    if not transactions["transaction_id"].is_unique:
        raise ValueError("transaction IDs must be unique")
    known = set(accounts["account_id"])
    if not set(transactions["sender_id"]).issubset(known) or not set(transactions["receiver_id"]).issubset(known):
        raise ValueError("every sender and receiver must exist in accounts")
    if (pd.to_numeric(transactions["amount"], errors="coerce") <= 0).any():
        raise ValueError("all transaction amounts must be positive")
    if pd.to_datetime(transactions["timestamp"], errors="coerce", utc=True).isna().any():
        raise ValueError("all timestamps must be valid")
    if not set(transactions["is_suspicious"]).issubset({0, 1}):
        raise ValueError("is_suspicious must contain only 0 or 1")
    if not set(transactions["pattern_type"]).issubset(PATTERNS):
        raise ValueError(f"pattern_type must be one of {sorted(PATTERNS)}")
    normal = transactions["is_suspicious"] == 0
    if not (transactions.loc[normal, "pattern_type"] == "normal").all():
        raise ValueError("normal transactions must have pattern_type=normal")
    suspicious = transactions["is_suspicious"] == 1
    if transactions.loc[suspicious, "scenario_id"].isna().any() or (transactions.loc[suspicious, "scenario_id"].astype(str).str.strip() == "").any():
        raise ValueError("suspicious transactions must have scenario IDs")


def validate_files(accounts_path: str | Path, transactions_path: str | Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    accounts_path, transactions_path = Path(accounts_path), Path(transactions_path)
    if not accounts_path.exists():
        raise FileNotFoundError(f"accounts file not found: {accounts_path}")
    if not transactions_path.exists():
        raise FileNotFoundError(f"transactions file not found: {transactions_path}")
    accounts, transactions = pd.read_csv(accounts_path), pd.read_csv(transactions_path)
    validate_datasets(accounts, transactions)
    return accounts, transactions
