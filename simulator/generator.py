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
    motif_history = []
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
        motif_history.append((pairs, base, True))
        for offset, (sender, receiver) in enumerate(pairs):
            rows.append({"transaction_id": f"TX-{tx_num:07d}", "sender_id": sender, "receiver_id": receiver, "amount": round(float(rng.uniform(20, 10000)), 2), "timestamp": (base + timedelta(minutes=offset * config.suspicious_interval_minutes)).isoformat(), "is_suspicious": 1, "pattern_type": pattern, "scenario_id": scenario_id, "behavior_group_id": scenario_id})
            tx_num += 1
    # Normal lookalikes share broad graph shapes and amount ranges with planted
    # scenarios. By default they are spread over 12-hour intervals. An optional
    # fast fraction creates harder normal examples whose timing overlaps the
    # planted patterns, making it harder for a model to rely on speed alone.
    normal_offset = config.num_suspicious_scenarios * 5
    for lookalike_num in range(config.num_normal_lookalike_scenarios):
        pattern = patterns[(lookalike_num + config.num_suspicious_scenarios) % len(patterns)]
        group = scenario_accounts[normal_offset + lookalike_num * 5:normal_offset + (lookalike_num + 1) * 5]
        if pattern == "rapid_chain": pairs = list(zip(group, group[1:]))
        elif pattern == "fan_in": pairs = [(source, group[0]) for source in group[1:]]
        elif pattern == "fan_out": pairs = [(group[0], target) for target in group[1:]]
        else: pairs = list(zip(group, group[1:] + group[:1]))
        if config.normal_lookalike_start_day is None:
            lookalike_day = int(rng.integers(0, 25))
        else:
            lookalike_day = config.normal_lookalike_start_day
        jitter = int(rng.integers(0, config.normal_lookalike_start_jitter_minutes + 1))
        base = start + timedelta(days=lookalike_day, minutes=jitter)
        motif_history.append((pairs, base, False))
        group_id = f"NORMAL-MOTIF-{lookalike_num + 1:04d}"
        interval_minutes = (
            config.normal_lookalike_fast_interval_minutes
            if rng.random() < config.normal_lookalike_fast_fraction
            else 12 * 60
        )
        for offset, (sender, receiver) in enumerate(pairs):
            rows.append({"transaction_id": f"TX-{tx_num:07d}", "sender_id": sender, "receiver_id": receiver, "amount": round(float(rng.uniform(20, 10000)), 2), "timestamp": (base + timedelta(minutes=offset * interval_minutes)).isoformat(), "is_suspicious": 0, "pattern_type": "normal", "scenario_id": "", "behavior_group_id": group_id})
            tx_num += 1
    # Some counterparties have an established payment history. Both normal
    # and suspicious motifs can have history, with overlapping probabilities.
    # Historical transfers are ordinary observed records without scenario IDs.
    if config.relationship_history:
        history_rng = np.random.default_rng(config.seed + 100000)
        for pairs, base, suspicious in motif_history:
            probability = (config.suspicious_relationship_probability if suspicious
                           else config.normal_relationship_probability)
            for sender, receiver in pairs:
                if history_rng.random() >= probability:
                    continue
                days_ago = history_rng.choice(range(2, 21), size=int(history_rng.integers(1, 5)), replace=False)
                for days in days_ago:
                    timestamp = base - timedelta(days=int(days), hours=int(history_rng.integers(0, 24)))
                    rows.append({"transaction_id": f"TX-{tx_num:07d}", "sender_id": sender,
                                 "receiver_id": receiver, "amount": round(float(history_rng.uniform(20, 10000)), 2),
                                 "timestamp": timestamp.isoformat(), "is_suspicious": 0,
                                 "pattern_type": "normal", "scenario_id": "", "behavior_group_id": ""})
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
    parser.add_argument("--normal-lookalike-fast-fraction", type=float, default=0.0, help="Fraction of normal motifs with rapid transaction timing (harder negative examples)")
    parser.add_argument("--normal-lookalike-fast-interval-minutes", type=int, default=6, help="Minutes between transfers in rapid normal motifs")
    parser.add_argument("--normal-lookalike-start-day", type=int, default=None, help="Optional fixed simulation day for normal motifs")
    parser.add_argument("--normal-lookalike-start-jitter-minutes", type=int, default=0, help="Random start offset for normal motifs on the selected day")
    parser.add_argument("--relationship-history", action="store_true", help="Add synthetic prior payments between some motif counterparties")
    parser.add_argument("--normal-relationship-probability", type=float, default=0.7)
    parser.add_argument("--suspicious-relationship-probability", type=float, default=0.25)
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
        normal_lookalike_fast_fraction=arguments.normal_lookalike_fast_fraction,
        normal_lookalike_fast_interval_minutes=arguments.normal_lookalike_fast_interval_minutes,
        normal_lookalike_start_day=arguments.normal_lookalike_start_day,
        normal_lookalike_start_jitter_minutes=arguments.normal_lookalike_start_jitter_minutes,
        relationship_history=arguments.relationship_history,
        normal_relationship_probability=arguments.normal_relationship_probability,
        suspicious_relationship_probability=arguments.suspicious_relationship_probability,
    ), arguments.output_dir)
