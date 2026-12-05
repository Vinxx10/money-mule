"""Reproducible synthetic banking activity generator.

The generated transactions intentionally contain no fraud verdict. Scenario
metadata is written separately so it can be used as evaluation ground truth.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pandas as pd


SCENARIO_TYPES = ("rapid_chain", "fan_in", "fan_out", "circular")


@dataclass(frozen=True)
class GeneratorConfig:
    num_accounts: int = 50
    num_transactions: int = 250
    num_normal_transactions: int | None = None
    num_suspicious_scenarios: int | None = None
    start: datetime = datetime(2024, 1, 1, tzinfo=timezone.utc)
    days: int = 30
    suspicious_frequency: float = 0.15
    seed: int = 42
    scenario_types: tuple[str, ...] = SCENARIO_TYPES

    def __post_init__(self) -> None:
        if self.num_normal_transactions is not None and self.num_normal_transactions < 0:
            raise ValueError("num_normal_transactions cannot be negative")
        if self.num_suspicious_scenarios is not None and self.num_suspicious_scenarios < 0:
            raise ValueError("num_suspicious_scenarios cannot be negative")
        if self.num_accounts < 8 or self.num_transactions < 0:
            raise ValueError("num_accounts must be at least 8 and num_transactions cannot be negative")
        if not 0 <= self.suspicious_frequency <= 1:
            raise ValueError("suspicious_frequency must be between 0 and 1")
        unknown = set(self.scenario_types) - set(SCENARIO_TYPES)
        if unknown:
            raise ValueError(f"unknown scenario types: {sorted(unknown)}")


@dataclass
class SyntheticDataset:
    accounts: pd.DataFrame
    transactions: pd.DataFrame
    scenario_labels: pd.DataFrame

    @property
    def accounts_frame(self) -> pd.DataFrame:
        return self.accounts

    def save(self, output_dir: str | Path) -> None:
        path = Path(output_dir)
        path.mkdir(parents=True, exist_ok=True)
        self.accounts.to_csv(path / "accounts.csv", index=False)
        self.transactions.to_csv(path / "transactions.csv", index=False)
        self.scenario_labels.to_csv(path / "scenario_labels.csv", index=False)


def _timestamp(rng: np.random.Generator, start: datetime, days: int) -> datetime:
    return start + timedelta(seconds=int(rng.integers(0, max(1, days * 86_400))))


def _base_accounts(config: GeneratorConfig, rng: np.random.Generator) -> pd.DataFrame:
    account_ids = [f"ACC-{i:06d}" for i in range(1, config.num_accounts + 1)]
    return pd.DataFrame(
        {
            "account_id": account_ids,
            "account_age_days": rng.integers(30, 2_500, config.num_accounts),
            "account_type": rng.choice(["personal", "business"], config.num_accounts, p=[0.8, 0.2]),
            "initial_balance": np.round(rng.uniform(500, 100_000, config.num_accounts), 2),
        }
    )


def _normal_transactions(config: GeneratorConfig, accounts: list[str], rng: np.random.Generator) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    for i in range(config.num_transactions):
        sender, receiver = rng.choice(accounts, 2, replace=False)
        rows.append(
            {
                "transaction_id": f"TX-{i + 1:08d}",
                "sender_account": sender,
                "receiver_account": receiver,
                "amount": round(float(rng.lognormal(mean=4.2, sigma=0.7)), 2),
                "timestamp": _timestamp(rng, config.start, config.days).isoformat(),
                "is_suspicious": 0,
                "pattern_type": "normal",
                "scenario_id": "",
            }
        )
    return rows


def _scenario_rows(
    scenario: str, accounts: list[str], rng: np.random.Generator, start_id: int, start: datetime
) -> tuple[list[dict[str, object]], list[dict[str, object]]]:
    group = list(rng.choice(accounts, size=5, replace=False))
    scenario_id = f"SCN-{start_id:05d}"
    base_time = start + timedelta(days=int(rng.integers(0, 20)))
    rows: list[dict[str, object]] = []
    if scenario == "fan_in":
        pairs = [(source, group[0]) for source in group[1:]]
    elif scenario == "fan_out":
        pairs = [(group[0], target) for target in group[1:]]
    elif scenario == "circular":
        pairs = list(zip(group, group[1:] + group[:1]))
    else:  # rapid movement
        pairs = [(group[0], group[1]), (group[1], group[2]), (group[2], group[3])]
    for offset, (sender, receiver) in enumerate(pairs):
        rows.append(
            {
                "transaction_id": f"TX-S{start_id:05d}-{offset + 1}",
                "sender_account": sender,
                "receiver_account": receiver,
                "amount": round(float(rng.uniform(500, 5_000)), 2),
                "timestamp": (base_time + timedelta(minutes=offset * (2 if scenario == "rapid_movement" else 30))).isoformat(),
                "is_suspicious": 1,
                "pattern_type": scenario,
                "scenario_id": scenario_id,
            }
        )
    labels = [
        {"scenario_id": scenario_id, "scenario_type": scenario, "account_id": account, "label": 1}
        for account in group
    ]
    return rows, labels


def generate_dataset(config: GeneratorConfig = GeneratorConfig()) -> SyntheticDataset:
    """Generate accounts, transactions, and separate scenario ground truth."""
    rng = np.random.default_rng(config.seed)
    accounts = _base_accounts(config, rng)
    account_ids = accounts["account_id"].tolist()
    normal_count = config.num_transactions if config.num_normal_transactions is None else config.num_normal_transactions
    scenario_count = (int(round(normal_count * config.suspicious_frequency / 5))
                      if config.num_suspicious_scenarios is None else config.num_suspicious_scenarios)
    normal_config = replace(config, num_transactions=max(normal_count, 1), suspicious_frequency=0)
    transactions = _normal_transactions(normal_config, account_ids, rng)[:normal_count]
    labels: list[dict[str, object]] = []
    for index in range(scenario_count):
        if not config.scenario_types:
            break
        scenario = config.scenario_types[index % len(config.scenario_types)]
        # Maintain compatibility with the older descriptive names.
        scenario = {"central_hub": "fan_in", "distribution": "fan_out", "circular_flow": "circular", "rapid_movement": "rapid_chain"}.get(scenario, scenario)
        rows, scenario_labels = _scenario_rows(scenario, account_ids, rng, index + 1, config.start)
        transactions.extend(rows)
        labels.extend(scenario_labels)
    transaction_frame = pd.DataFrame(transactions)
    if transaction_frame.empty:
        transaction_frame = pd.DataFrame(columns=["transaction_id", "sender_id", "receiver_id", "amount", "timestamp", "is_suspicious", "pattern_type", "scenario_id"])
    transaction_frame = transaction_frame.rename(columns={"sender_account": "sender_id", "receiver_account": "receiver_id"})
    transaction_frame["timestamp"] = pd.to_datetime(transaction_frame["timestamp"], utc=True).astype(str)
    return SyntheticDataset(accounts, transaction_frame, pd.DataFrame(labels))


__all__ = ["GeneratorConfig", "SyntheticDataset", "SCENARIO_TYPES", "generate_dataset"]
