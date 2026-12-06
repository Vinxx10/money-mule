import pandas as pd

from simulator.config import GeneratorConfig
from simulator.generator import generate_dataset
from simulator.validation import validate_datasets


def test_task02_reproducibility_and_schema():
    a, t = generate_dataset(GeneratorConfig(20, 20, 4, 5))
    b, u = generate_dataset(GeneratorConfig(20, 20, 4, 5))
    assert a.equals(b) and t.equals(u)
    validate_datasets(a, t)
    assert set(t.pattern_type) >= {"normal", "rapid_chain", "fan_in", "fan_out", "circular"}


def test_scenarios_are_disjoint_when_account_capacity_allows():
    accounts, transactions = generate_dataset(GeneratorConfig(40, 5, 8, 13))
    scenario_members = transactions.loc[transactions.is_suspicious.eq(1)].groupby("scenario_id").apply(
        lambda rows: set(rows.sender_id) | set(rows.receiver_id), include_groups=False
    )
    member_sets = list(scenario_members)
    for index, members in enumerate(member_sets):
        assert all(members.isdisjoint(other) for other in member_sets[index + 1:])


def test_suspicious_and_normal_amounts_overlap_and_normal_lookalikes_remain_labeled_normal():
    accounts, tx = generate_dataset(GeneratorConfig(100, 20, 4, 13, 4))
    suspicious = tx.loc[tx.is_suspicious.eq(1), "amount"]
    normal = tx.loc[tx.is_suspicious.eq(0), "amount"]
    assert normal.min() < suspicious.max() and suspicious.min() < normal.max()
    lookalikes = tx.loc[tx.behavior_group_id.str.startswith("NORMAL-MOTIF", na=False)]
    assert len(lookalikes) > 0
    assert lookalikes.is_suspicious.eq(0).all()
    assert lookalikes.scenario_id.eq("").all()
    assert lookalikes.pattern_type.eq("normal").all()
    # Their transactions resemble a motif topologically but are not rapid.
    lookalike_times = pd.to_datetime(lookalikes.timestamp, utc=True)
    assert (lookalike_times.max() - lookalike_times.min()).total_seconds() >= 36 * 3600


def test_suspicious_patterns_share_a_start_for_partial_pattern_snapshots():
    _, tx = generate_dataset(GeneratorConfig(100, 20, 8, 19, 4))
    suspicious = tx.loc[tx.is_suspicious.eq(1)].copy()
    times = pd.to_datetime(suspicious.timestamp, utc=True)
    assert times.min() == pd.Timestamp("2024-01-26T00:00:00Z")
    assert times.max() <= times.min() + pd.Timedelta(minutes=12)
    for _, scenario in suspicious.groupby("scenario_id"):
        scenario_times = pd.to_datetime(scenario.timestamp, utc=True).sort_values()
        assert scenario_times.diff().dropna().eq(pd.Timedelta(minutes=3)).all()
