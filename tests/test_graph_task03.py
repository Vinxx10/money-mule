import pandas as pd
from graph.builder import build_graph
from graph.metrics import calculate_metrics, bfs_traversal, dfs_traversal, reachable_accounts, shortest_path, louvain_communities, summarize_account_pairs, build_analysis_report


def fixture():
    accounts = pd.DataFrame([{"account_id": "A", "account_age_days": 1, "account_type": "personal", "initial_balance": 10}, {"account_id": "B", "account_age_days": 2, "account_type": "business", "initial_balance": 20}, {"account_id": "C", "account_age_days": 3, "account_type": "personal", "initial_balance": 30}])
    tx = pd.DataFrame([{ "transaction_id": "1", "sender_id": "A", "receiver_id": "B", "amount": 1, "timestamp": "2024-01-01T00:00:00Z", "is_suspicious": 0, "pattern_type": "normal", "scenario_id": ""}, {"transaction_id": "2", "sender_id": "A", "receiver_id": "B", "amount": 2, "timestamp": "2024-01-01T01:00:00Z", "is_suspicious": 1, "pattern_type": "fan_in", "scenario_id": "S1"}, {"transaction_id": "3", "sender_id": "B", "receiver_id": "C", "amount": 3, "timestamp": "2024-01-01T02:00:00Z", "is_suspicious": 0, "pattern_type": "normal", "scenario_id": ""}])
    return accounts, tx


def test_multidigraph_and_metrics():
    graph = build_graph(*fixture()); metrics = calculate_metrics(graph)
    assert graph.number_of_nodes() == 3 and graph.number_of_edges() == 3
    assert graph.has_edge("A", "B", "1") and graph.has_edge("A", "B", "2")
    assert graph.nodes["A"]["account_type"] == "personal"
    assert graph.edges["A", "B", "2"]["pattern_type"] == "fan_in"
    assert metrics["out_degree"]["A"] == 2 and metrics["in_degree"]["B"] == 2
    assert metrics["weakly_connected_components"] == 1
    assert set(metrics["pagerank"]) == {"A", "B", "C"}


def test_traversal_direction_and_paths():
    graph = build_graph(*fixture())
    assert bfs_traversal(graph, "A") == ["A", "B", "C"]
    assert set(dfs_traversal(graph, "A")) == {"A", "B", "C"}
    assert reachable_accounts(graph, "C") == {"C"}
    assert shortest_path(graph, "A", "C") == ["A", "B", "C"]
    import pytest
    with pytest.raises(KeyError, match="not present"):
        bfs_traversal(graph, "missing")


def test_density_components_and_repeated_transfer_summary():
    graph = build_graph(*fixture())
    metrics = calculate_metrics(graph)
    assert metrics["unique_directed_pairs"] == 2
    assert metrics["density"] == 2 / 6
    assert metrics["largest_weak_component_size"] == 3
    repeated = summarize_account_pairs(graph)
    assert repeated == [{"sender_id": "A", "receiver_id": "B", "transaction_count": 2, "total_amount": 3.0, "first_timestamp": "2024-01-01T00:00:00+00:00", "last_timestamp": "2024-01-01T01:00:00+00:00"}]


def test_louvain_and_report_keep_graph_unchanged():
    graph = build_graph(*fixture())
    before = graph.number_of_edges()
    groups = louvain_communities(graph, seed=1)
    report = build_analysis_report(graph, betweenness_k=2)
    assert sum(map(len, groups)) == graph.number_of_nodes()
    assert report["community_count"] >= 1
    assert report["betweenness_approximate"]
    assert graph.number_of_edges() == before
