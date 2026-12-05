from src.data.generator import GeneratorConfig, generate_dataset


def test_generation_is_reproducible() -> None:
    config = GeneratorConfig(num_accounts=12, num_transactions=20, seed=7)
    first = generate_dataset(config)
    second = generate_dataset(config)
    assert first.accounts.equals(second.accounts)
    assert first.transactions.equals(second.transactions)
    assert first.scenario_labels.equals(second.scenario_labels)


def test_scenario_labels_are_separate_and_reference_accounts() -> None:
    dataset = generate_dataset(GeneratorConfig(num_accounts=15, num_transactions=50, seed=3))
    assert "label" not in dataset.transactions.columns
    assert set(dataset.scenario_labels["account_id"]).issubset(set(dataset.accounts["account_id"]))


def test_save_writes_three_structured_files(tmp_path) -> None:
    dataset = generate_dataset(GeneratorConfig(num_accounts=10, num_transactions=10, suspicious_frequency=0))
    dataset.save(tmp_path)
    assert (tmp_path / "accounts.csv").exists()
    assert (tmp_path / "transactions.csv").exists()
    assert (tmp_path / "scenario_labels.csv").exists()
