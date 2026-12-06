from datetime import datetime, timedelta, timezone

import networkx as nx
import pytest

from src.detection.detector import detect_patterns
from src.detection.patterns import detect_fan_in, detect_fan_out, detect_rapid_chains, detect_circular_transfers, detect_rapid_pass_through
from src.detection.reports import write_csv_report, write_json_report
from src.detection.rules import DetectionRules


def make_graph(rows):
    graph = nx.MultiDiGraph()
    for tx_id, source, target, minutes, amount in rows:
        stamp = (datetime(2024, 1, 1, tzinfo=timezone.utc) + timedelta(minutes=minutes)).isoformat()
        graph.add_edge(source, target, key=tx_id, transaction_id=tx_id, amount=amount, timestamp=stamp)
    return graph


def test_fan_in_and_fan_out_keep_repeated_transaction_evidence():
    graph = make_graph([("a", "A", "H", 0, 10), ("b", "B", "H", 1, 10), ("c", "C", "H", 2, 10), ("d", "A", "H", 3, 8),
                        ("e", "H", "X", 4, 5), ("f", "H", "Y", 5, 5), ("g", "H", "Z", 6, 5)])
    rules = DetectionRules(fan_in_min_unique_senders=3, fan_out_min_unique_receivers=3)
    incoming = detect_fan_in(graph, rules)
    outgoing = detect_fan_out(graph, rules)
    assert incoming[0]["evidence"]["unique_sender_count"] == 3
    assert set(incoming[0]["transaction_ids"]) == {"a", "b", "c", "d"}
    assert outgoing[0]["evidence"]["unique_receiver_count"] == 3


def test_rapid_chain_requires_direction_and_order_and_window():
    graph = make_graph([("1", "A", "B", 0, 10), ("2", "B", "C", 3, 9), ("3", "C", "D", 5, 8),
                        ("4", "Z", "Y", 6, 5), ("5", "Y", "X", 80, 5)])
    findings = detect_rapid_chains(graph, DetectionRules(rapid_chain_min_hops=3, rapid_chain_window_minutes=10))
    assert ["1", "2", "3"] in [finding["transaction_ids"] for finding in findings]
    assert all("4" not in finding["transaction_ids"] for finding in findings)


def test_cycle_detection_bounded_and_time_windowed():
    graph = make_graph([("1", "A", "B", 0, 10), ("2", "B", "C", 4, 9), ("3", "C", "A", 8, 8)])
    findings = detect_circular_transfers(graph, DetectionRules(circular_max_length=3, circular_window_minutes=10))
    assert len(findings) == 1
    assert findings[0]["transaction_ids"] == ["1", "2", "3"]
    assert detect_circular_transfers(graph, DetectionRules(circular_max_length=2)) == []


def test_cycle_time_span_can_wrap_canonical_node_order_and_missing_time_is_skipped():
    graph = nx.MultiDiGraph()
    graph.add_edge("Z", "A", key="late", transaction_id="late", amount=3, timestamp="2024-01-01T01:00:00Z")
    graph.add_edge("A", "B", key="early", transaction_id="early", amount=3, timestamp="2024-01-01T00:00:00Z")
    graph.add_edge("B", "Z", key="middle", transaction_id="middle", amount=3, timestamp="2024-01-01T00:30:00Z")
    found = detect_circular_transfers(graph, DetectionRules(circular_max_length=3, circular_window_minutes=90))
    assert len(found) == 1
    assert found[0]["timestamps"] == ["2024-01-01T00:00:00+00:00", "2024-01-01T01:00:00+00:00"]
    assert found[0]["evidence"]["time_span_minutes"] == 60
    graph["B"]["Z"]["middle"]["timestamp"] = "bad timestamp"
    assert detect_circular_transfers(graph, DetectionRules(circular_max_length=3)) == []


def test_findings_include_effective_threshold_and_time_range():
    graph = make_graph([("1", "A", "H", 0, 10), ("2", "B", "H", 5, 10), ("3", "C", "H", 9, 10)])
    finding = detect_fan_in(graph, DetectionRules(fan_in_min_unique_senders=3))[0]
    assert finding["thresholds"] == {"fan_in_min_unique_senders": 3}
    assert finding["timestamps"] == ["2024-01-01T00:00:00+00:00", "2024-01-01T00:09:00+00:00"]
    assert finding["evidence"]["time_range"] == finding["timestamps"]


def test_pass_through_matches_each_outgoing_at_most_once():
    graph = make_graph([("in1", "S", "M", 0, 100), ("in2", "T", "M", 1, 100), ("out", "M", "R", 2, 90)])
    result = detect_rapid_pass_through(graph, DetectionRules(pass_through_min_percentage=.8, pass_through_window_minutes=10))
    assert result[0]["evidence"]["matched_percentage"] == .9
    assert result[0]["transaction_ids"] == ["in1", "out"]


def test_bad_timestamps_normal_activity_and_reports(tmp_path):
    graph = nx.MultiDiGraph()
    graph.add_edge("A", "B", key="bad", transaction_id="bad", amount=2, timestamp="not-a-date")
    graph.add_edge("B", "C", key="ok", transaction_id="ok", amount=2, timestamp="2024-01-01T00:00:00Z")
    rules = DetectionRules(fan_in_min_unique_senders=4, fan_out_min_unique_receivers=4)
    assert detect_patterns(graph, rules) == []
    findings = detect_patterns(make_graph([("1", "A", "B", 0, 4), ("2", "B", "A", 1, 4)]), DetectionRules())
    assert all("finding_id" in finding and "thresholds" in finding for finding in findings)
    write_json_report(findings, tmp_path / "report.json")
    write_csv_report(findings, tmp_path / "report.csv")
    assert (tmp_path / "report.json").exists() and (tmp_path / "report.csv").exists()


def test_rules_reject_invalid_thresholds():
    with pytest.raises(ValueError):
        DetectionRules(pass_through_min_percentage=1.1)
