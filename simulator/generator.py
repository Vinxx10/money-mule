from datetime import datetime, timedelta, timezone
from pathlib import Path
import argparse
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
    requested_scenarios = config.num_suspicious_scenarios + config.num_normal_lookalike_scenarios
    if requested_scenarios * 5 > config.num_accounts:
        raise ValueError("need at least five dedicated accounts per suspicious or normal lookalike scenario")
    rows = []
    for i in range(config.num_normal_transactions):
        sender, receiver = rng.choice(ids, 2, replace=False)
        rows.append({"transaction_id": f"TX-{i:07d}", "sender_id": sender, "receiver_id": receiver, "amount": round(float(rng.uniform(20, 10000)), 2), "timestamp": (start + timedelta(hours=int(rng.integers(0, 24 * 30)))).isoformat(), "is_suspicious": 0, "pattern_type": "normal", "scenario_id": "", "behavior_group_id": ""})
    patterns = ["rapid_chain", "fan_in", "fan_out", "circular"]
    tx_num = config.num_normal_transactions
    # Keep planted scenario participants separate when capacity allows. This
    # creates independent scenario groups for leakage-safe ML evaluation.
    scenario_accounts = list(rng.permutation(ids))
    for scenario_num in range(config.num_suspicious_scenarios):
        pattern = patterns[scenario_num % len(patterns)]
        begin = scenario_num * 5
        if begin + 5 <= len(scenario_accounts):
            group = scenario_accounts[begin:begin + 5]
        else:
            group = list(rng.choice(ids, 5, replace=False))
        scenario_id = f"SCN-{scenario_num + 1:04d}"
        if pattern == "rapid_chain": pairs = list(zip(group, group[1:]))
        elif pattern == "fan_in": pairs = [(source, group[0]) for source in group[1:]]
        elif pattern == "fan_out": pairs = [(group[0], target) for target in group[1:]]
        else: pairs = list(zip(group, group[1:] + group[:1]))
        # Synchronize suspicious scenario starts so an early-detection
        # experiment can take one fair snapshot partway through every pattern.
        base = start + timedelta(days=config.scenario_start_day)
        for offset, (sender, receiver) in enumerate(pairs):
            rows.append({"transaction_id": f"TX-{tx_num:07d}", "sender_id": sender, "receiver_id": receiver, "amount": round(float(rng.uniform(20, 10000)), 2), "timestamp": (base + timedelta(minutes=offset * config.suspicious_interval_minutes)).isoformat(), "is_suspicious": 1, "pattern_type": pattern, "scenario_id": scenario_id, "behavior_group_id": scenario_id})
            tx_num += 1
    # Normal lookalikes share broad graph shapes and amount ranges with planted
    # scenarios, but their transfers are spread over 12-hour intervals. They
    # are hard negatives for topology while failing the rapid timing condition.
    normal_offset = config.num_suspicious_scenarios * 5
    for lookalike_num in range(config.num_normal_lookalike_scenarios):
        pattern = patterns[(lookalike_num + config.num_suspicious_scenarios) % len(patterns)]
        group = scenario_accounts[normal_offset + lookalike_num * 5:normal_offset + (lookalike_num + 1) * 5]
        if pattern == "rapid_chain": pairs = list(zip(group, group[1:]))
        elif pattern == "fan_in": pairs = [(source, group[0]) for source in group[1:]]
        elif pattern == "fan_out": pairs = [(group[0], target) for target in group[1:]]
        else: pairs = list(zip(group, group[1:] + group[:1]))
        base = start + timedelta(days=int(rng.integers(0, 25)))
        group_id = f"NORMAL-MOTIF-{lookalike_num + 1:04d}"
        for offset, (sender, receiver) in enumerate(pairs):
            rows.append({"transaction_id": f"TX-{tx_num:07d}", "sender_id": sender, "receiver_id": receiver, "amount": round(float(rng.uniform(20, 10000)), 2), "timestamp": (base + timedelta(hours=offset * 12)).isoformat(), "is_suspicious": 0, "pattern_type": "normal", "scenario_id": "", "behavior_group_id": group_id})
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
    parser = argparse.ArgumentParser(description="Generate reproducible synthetic account and transaction CSVs")
    parser.add_argument("--output-dir", default="data/raw", help="Directory for accounts.csv and transactions.csv")
    parser.add_argument("--accounts", type=int, default=50)
    parser.add_argument("--normal-transactions", type=int, default=250)
    parser.add_argument("--scenarios", type=int, default=8)
    parser.add_argument("--normal-lookalikes", type=int, default=0, help="Number of unlabeled normal fan/chain/cycle motifs")
    parser.add_argument("--scenario-start-day", type=int, default=25, help="Simulation day when planted suspicious scenarios begin")
    parser.add_argument("--suspicious-interval-minutes", type=int, default=3, help="Minutes between transfers in each planted suspicious pattern")
    parser.add_argument("--seed", type=int, default=42)
    arguments = parser.parse_args()
    save_dataset(GeneratorConfig(
        num_accounts=arguments.accounts,
        num_normal_transactions=arguments.normal_transactions,
        num_suspicious_scenarios=arguments.scenarios,
        seed=arguments.seed,
        num_normal_lookalike_scenarios=arguments.normal_lookalikes,
        scenario_start_day=arguments.scenario_start_day,
        suspicious_interval_minutes=arguments.suspicious_interval_minutes,
    ), arguments.output_dir)
