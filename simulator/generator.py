from datetime import datetime, timedelta, timezone
from pathlib import Path
import numpy as np
import pandas as pd
from .config import GeneratorConfig
from .validation import validate_datasets


def generate_dataset(config: GeneratorConfig = GeneratorConfig()) -> tuple[pd.DataFrame, pd.DataFrame]:
    rng = np.random.default_rng(config.seed)
    ids = [f"ACC-{i:05d}" for i in range(1, config.num_accounts + 1)]
    accounts = pd.DataFrame({
        "account_id": ids,
        "account_age_days": rng.integers(30, 2500, config.num_accounts),
        "account_type": rng.choice(["personal", "business"], config.num_accounts, p=[.8, .2]),
        "initial_balance": np.round(rng.uniform(500, 100000, config.num_accounts), 2),
    })
    start = datetime(2024, 1, 1, tzinfo=timezone.utc)
    rows = []
    for i in range(config.num_normal_transactions):
        sender, receiver = rng.choice(ids, 2, replace=False)
        rows.append({"transaction_id": f"TX-{i:07d}", "sender_id": sender, "receiver_id": receiver, "amount": round(float(rng.uniform(20, 3000)), 2), "timestamp": (start + timedelta(hours=int(rng.integers(0, 24 * 30)))).isoformat(), "is_suspicious": 0, "pattern_type": "normal", "scenario_id": ""})
    patterns = ["rapid_chain", "fan_in", "fan_out", "circular"]
    tx_num = config.num_normal_transactions
    for scenario_num in range(config.num_suspicious_scenarios):
        pattern = patterns[scenario_num % len(patterns)]
        group = list(rng.choice(ids, 5, replace=False))
        scenario_id = f"SCN-{scenario_num + 1:04d}"
        if pattern == "rapid_chain": pairs = list(zip(group, group[1:]))
        elif pattern == "fan_in": pairs = [(source, group[0]) for source in group[1:]]
        elif pattern == "fan_out": pairs = [(group[0], target) for target in group[1:]]
        else: pairs = list(zip(group, group[1:] + group[:1]))
        base = start + timedelta(days=int(rng.integers(0, 25)))
        for offset, (sender, receiver) in enumerate(pairs):
            rows.append({"transaction_id": f"TX-{tx_num:07d}", "sender_id": sender, "receiver_id": receiver, "amount": round(float(rng.uniform(1000, 10000)), 2), "timestamp": (base + timedelta(minutes=offset * (3 if pattern == "rapid_chain" else 30))).isoformat(), "is_suspicious": 1, "pattern_type": pattern, "scenario_id": scenario_id})
            tx_num += 1
    transactions = pd.DataFrame(rows)
    validate_datasets(accounts, transactions)
    return accounts, transactions


def save_dataset(config: GeneratorConfig = GeneratorConfig(), output_dir: str | Path = "data/raw") -> tuple[pd.DataFrame, pd.DataFrame]:
    accounts, transactions = generate_dataset(config)
    output = Path(output_dir); output.mkdir(parents=True, exist_ok=True)
    accounts.to_csv(output / "accounts.csv", index=False)
    transactions.to_csv(output / "transactions.csv", index=False)
    normal = int((transactions.is_suspicious == 0).sum()); suspicious = len(transactions) - normal
    print(f"Accounts: {len(accounts)}\nTransactions: {len(transactions)}\nNormal transactions: {normal}\nSuspicious transactions: {suspicious}")
    print("By pattern:\n" + transactions["pattern_type"].value_counts().to_string())
    return accounts, transactions


if __name__ == "__main__":
    save_dataset()
