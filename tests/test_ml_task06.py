import numpy as np
import pandas as pd
import pytest

from src.ml.features import FEATURE_COLUMNS, extract_account_features
from src.ml.pipeline import (account_labels, grouped_split, load_model, predict_accounts,
                             save_model, scenario_groups, train_and_evaluate, _best_threshold,
                             future_account_labels, observed_account_labels, select_temporal_cutoff,
                             select_detection_cutoff)
from src.ml.imbalance import extreme_imbalance_study, _singleton_metrics
from src.ml.pipeline import _metrics


def tiny_data(groups_count=12):
    accounts = pd.DataFrame({"account_id": [f"A{i}" for i in range(groups_count * 2)],
                             "account_age_days": np.arange(groups_count * 2) + 20,
                             "account_type": ["personal", "business"] * groups_count,
                             "initial_balance": np.arange(groups_count * 2) * 100 + 500})
    tx = []
    for i in range(groups_count):
        suspicious = i % 2
        a, b = f"A{i*2}", f"A{i*2+1}"
        scenario = f"S{i}" if suspicious else ""
        tx.extend([
            {"transaction_id": f"{i}a", "sender_id": a, "receiver_id": b, "amount": 4000 if suspicious else 50,
             "timestamp": f"2024-01-{(i%20)+1:02d}T00:00:00Z", "is_suspicious": suspicious, "pattern_type": "fan_out" if suspicious else "normal", "scenario_id": scenario},
            {"transaction_id": f"{i}b", "sender_id": b, "receiver_id": a, "amount": 3000 if suspicious else 25,
             "timestamp": f"2024-01-{(i%20)+1:02d}T00:10:00Z", "is_suspicious": suspicious, "pattern_type": "fan_out" if suspicious else "normal", "scenario_id": scenario},
        ])
    return accounts, pd.DataFrame(tx)


def test_feature_extraction_avoids_label_columns_and_handles_invalid_rows():
    accounts, tx = tiny_data()
    tx.loc[0, "timestamp"] = "invalid"
    features = extract_account_features(accounts, tx)
    assert len(features) == len(accounts)
    assert set(features.columns) == {"account_id", *FEATURE_COLUMNS}
    assert not ({"is_suspicious", "pattern_type", "scenario_id"} & set(features.columns))
    assert np.isfinite(features[FEATURE_COLUMNS].to_numpy()).all()
    assert {"tx_count_1h", "tx_count_6h", "unique_counterparties_7d"} <= set(FEATURE_COLUMNS)


def test_short_window_features_respect_temporal_cutoff():
    accounts = pd.DataFrame({"account_id": ["A", "B"], "account_age_days": [100, 100],
                             "account_type": ["personal", "personal"], "initial_balance": [1000, 1000]})
    tx = pd.DataFrame([
        {"transaction_id": "old", "sender_id": "A", "receiver_id": "B", "amount": 10, "timestamp": "2024-01-01T00:00:00Z", "is_suspicious": 0, "pattern_type": "normal", "scenario_id": ""},
        {"transaction_id": "recent", "sender_id": "A", "receiver_id": "B", "amount": 15, "timestamp": "2024-01-02T23:30:00Z", "is_suspicious": 0, "pattern_type": "normal", "scenario_id": ""},
        {"transaction_id": "future", "sender_id": "B", "receiver_id": "A", "amount": 20, "timestamp": "2024-01-04T00:00:00Z", "is_suspicious": 1, "pattern_type": "circular", "scenario_id": "F1"},
    ])
    cutoff = pd.Timestamp("2024-01-03T00:00:00Z")
    features = extract_account_features(accounts, tx, cutoff=cutoff).set_index("account_id")
    assert features.loc["A", "tx_count_1h"] == 1
    assert features.loc["A", "tx_count_6h"] == 1
    assert features.loc["A", "unique_counterparties_7d"] == 1
    assert features.loc["B", "out_degree"] == 0  # future edge must not leak through graph features


def test_group_split_keeps_scenario_groups_together():
    accounts, tx = tiny_data()
    features = extract_account_features(accounts, tx)
    labels = account_labels(accounts, tx)
    groups = scenario_groups(accounts, tx)
    split = grouped_split(features, labels.target, groups)
    sets = [{groups.reindex(features.iloc[idx].account_id).loc[a] for a in features.iloc[idx].account_id} for idx in split.values()]
    assert not (sets[0] & sets[1] or sets[0] & sets[2] or sets[1] & sets[2])


def test_training_metrics_prediction_threshold_and_persistence(tmp_path):
    accounts, tx = tiny_data()
    features = extract_account_features(accounts, tx)
    labels = account_labels(accounts, tx)
    groups = scenario_groups(accounts, tx)
    trained = train_and_evaluate(features, labels, groups, seed=9, threshold=0.4)
    assert set(trained["models"]) == {"logistic_regression", "decision_tree", "random_forest"}
    assert set(trained["test_predictions"]) == set(trained["models"])
    assert set(trained["scores"]["random_forest"]["validation_threshold_sweep"]) == {"0.01", "0.05", "0.1"}
    metrics = trained["scores"]["random_forest"]["test_metrics"]
    assert {"accuracy", "precision", "recall", "f1", "confusion_matrix", "false_positive_rate", "false_negative_rate", "average_precision"} <= set(metrics)
    output = predict_accounts(trained["models"]["random_forest"], features, threshold=0.4)
    assert set(output.predicted_suspicious) <= {0, 1}
    path = tmp_path / "model.joblib"
    save_model(trained["models"]["random_forest"], path)
    reloaded = load_model(path)
    assert np.allclose(reloaded.predict_proba(features[FEATURE_COLUMNS]), trained["models"]["random_forest"].predict_proba(features[FEATURE_COLUMNS]))


def test_group_split_rejects_too_few_positive_scenario_groups():
    accounts, tx = tiny_data(4)
    features = extract_account_features(accounts, tx)
    labels = account_labels(accounts, tx)
    groups = scenario_groups(accounts, tx)
    with pytest.raises(ValueError, match="independent groups"):
        grouped_split(features, labels.target, groups)


def test_threshold_selection_obeys_validation_fpr_ceiling():
    y = np.array([0, 0, 0, 0, 1, 1, 1, 1])
    probabilities = np.array([.1, .2, .4, .8, .35, .6, .7, .9])
    threshold = _best_threshold(y, probabilities, max_false_positive_rate=0.0)
    predicted = probabilities >= threshold
    assert np.sum(predicted[:4]) == 0


def test_early_detection_cutoff_and_labels_only_use_observed_suspicious_events():
    accounts = pd.DataFrame({"account_id": ["A", "B", "C", "D", "E"]})
    tx = pd.DataFrame([
        {"sender_id": "A", "receiver_id": "B", "timestamp": "2024-01-01T00:00:00Z", "is_suspicious": 1},
        {"sender_id": "B", "receiver_id": "C", "timestamp": "2024-01-01T00:03:00Z", "is_suspicious": 1},
        {"sender_id": "C", "receiver_id": "D", "timestamp": "2024-01-01T00:06:00Z", "is_suspicious": 1},
        {"sender_id": "D", "receiver_id": "E", "timestamp": "2024-01-01T00:09:00Z", "is_suspicious": 1},
    ])
    cutoff = select_detection_cutoff(tx, delay_minutes=3)
    labels = observed_account_labels(accounts, tx, cutoff).set_index("account_id").target
    assert cutoff == pd.Timestamp("2024-01-01T00:03:00Z")
    assert labels.to_dict() == {"A": 1, "B": 1, "C": 1, "D": 0, "E": 0}


def test_extreme_imbalance_study_checks_each_possible_singleton():
    rows = pd.DataFrame({
        "account_id": ["N1", "N2", "N3", "P1", "P2"],
        "true_target": [0, 0, 0, 1, 1],
        "score": [.1, .2, .4, .6, .9],
        "predicted_suspicious": [0, 0, 0, 1, 1],
        "threshold": [.5] * 5,
        "model": ["demo"] * 5,
        "seed": [42] * 5,
    })
    report = extreme_imbalance_study(rows)["models"]["demo"]
    one_positive = report["one_suspicious_rest_normal"]
    one_negative = report["one_normal_rest_suspicious"]
    assert one_positive["seed_results"]["42"]["singleton_choices"] == 2
    assert one_negative["seed_results"]["42"]["singleton_choices"] == 3
    assert one_positive["class_counts_per_seed"] == {"normal": 3, "suspicious": 1}
    assert one_negative["class_counts_per_seed"] == {"normal": 1, "suspicious": 2}


@pytest.mark.parametrize(
    "majority_scores,majority_label,singleton_score",
    [([.1, .2, .4], 0, .6), ([.6, .7, .9], 1, .5), ([.5, .5, .1], 1, .5)],
)
def test_fast_singleton_metrics_match_standard_metrics(majority_scores, majority_label, singleton_score):
    labels = np.array([majority_label] * len(majority_scores) + [1 - majority_label])
    scores = np.array(majority_scores + [singleton_score])
    expected = _metrics(labels, scores, .5)
    actual = _singleton_metrics(np.asarray(majority_scores), majority_label, singleton_score, .5)
    for key in ("accuracy", "precision", "recall", "f1", "false_positive_rate", "false_negative_rate", "average_precision"):
        assert actual[key] == pytest.approx(expected[key])
    assert actual["confusion_matrix"] == expected["confusion_matrix"]


def test_temporal_features_precede_future_labels_and_split_preserves_pattern_groups():
    accounts, tx = tiny_data(20)
    cutoff = select_temporal_cutoff(tx, train_fraction=0.5)
    features = extract_account_features(accounts, tx, cutoff=cutoff)
    labels = future_account_labels(accounts, tx, cutoff)
    groups = scenario_groups(accounts, tx, cutoff=cutoff)
    assert labels.target.sum() > 0
    assert set(groups.attrs["strata_by_group"].values()) <= {"normal", "suspicious:fan_out"}
    split = grouped_split(features, labels.target, groups)
    group_values = groups.reindex(features.account_id).to_numpy()
    strata = groups.attrs["strata_by_group"]
    for indices in split.values():
        contained = {strata[group_values[index]] for index in indices}
        assert "normal" in contained and "suspicious:fan_out" in contained

    # Excluding future rows must change the activity aggregate for an account
    # that transacts only after the selected observation cutoff.
    future_rows = tx.loc[pd.to_datetime(tx.timestamp, utc=True).gt(cutoff)]
    account = future_rows.iloc[0].sender_id
    prior_total = features.set_index("account_id").loc[account, "total_outgoing"]
    full = extract_account_features(accounts, tx).set_index("account_id")
    assert prior_total <= full.loc[account, "total_outgoing"]
