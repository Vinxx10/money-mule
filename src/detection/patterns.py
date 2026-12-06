"""Pattern-specific scans over the existing transaction MultiDiGraph."""

from __future__ import annotations

from datetime import datetime, timezone
from itertools import islice, product
from typing import Any

import networkx as nx

from .rules import DetectionRules


def _parse_time(value: Any) -> datetime | None:
    if value is None:
        return None
    try:
        parsed = datetime.fromisoformat(str(value).replace("Z", "+00:00"))
        return parsed.replace(tzinfo=timezone.utc) if parsed.tzinfo is None else parsed.astimezone(timezone.utc)
    except (TypeError, ValueError):
        return None


def _edge_rows(graph: nx.MultiDiGraph):
    for source, target, key, data in graph.edges(keys=True, data=True):
        yield source, target, str(data.get("transaction_id", key)), data


def _time_range(rows: list[dict]) -> tuple[str | None, str | None]:
    times = [row["_time"] for row in rows if row.get("_time") is not None]
    if not times:
        return None, None
    return min(times).isoformat(), max(times).isoformat()


def detect_fan_in(graph: nx.MultiDiGraph, rules: DetectionRules) -> list[dict]:
    results = []
    for account in graph.nodes:
        incoming = [(u, str(d.get("transaction_id", k)), d) for u, _, k, d in graph.in_edges(account, keys=True, data=True)]
        senders = {u for u, _, _ in incoming}
        if len(senders) < rules.fan_in_min_unique_senders:
            continue
        rows = [{"transaction_id": tx, "_time": _parse_time(data.get("timestamp"))} for _, tx, data in incoming]
        start, end = _time_range(rows)
        results.append({"pattern_name": "fan_in", "accounts": [account, *sorted(senders, key=str)],
                        "transaction_ids": sorted({tx for _, tx, _ in incoming}), "timestamps": [start, end],
                        "reason": f"Account receives transfers from {len(senders)} unique senders.",
                        "thresholds": {"fan_in_min_unique_senders": rules.fan_in_min_unique_senders},
                        "evidence": {"account_id": account, "unique_sender_count": len(senders), "time_range": [start, end]}})
    return results


def detect_fan_out(graph: nx.MultiDiGraph, rules: DetectionRules) -> list[dict]:
    results = []
    for account in graph.nodes:
        outgoing = [(v, str(d.get("transaction_id", k)), d) for _, v, k, d in graph.out_edges(account, keys=True, data=True)]
        receivers = {v for v, _, _ in outgoing}
        if len(receivers) < rules.fan_out_min_unique_receivers:
            continue
        rows = [{"transaction_id": tx, "_time": _parse_time(data.get("timestamp"))} for _, tx, data in outgoing]
        start, end = _time_range(rows)
        results.append({"pattern_name": "fan_out", "accounts": [account, *sorted(receivers, key=str)],
                        "transaction_ids": sorted({tx for _, tx, _ in outgoing}), "timestamps": [start, end],
                        "reason": f"Account sends transfers to {len(receivers)} unique receivers.",
                        "thresholds": {"fan_out_min_unique_receivers": rules.fan_out_min_unique_receivers},
                        "evidence": {"account_id": account, "unique_receiver_count": len(receivers), "time_range": [start, end]}})
    return results


def _temporal_edges(graph: nx.MultiDiGraph) -> dict:
    by_pair: dict[tuple, list[dict]] = {}
    for source, target, tx_id, data in _edge_rows(graph):
        timestamp = _parse_time(data.get("timestamp"))
        if timestamp is not None:
            by_pair.setdefault((source, target), []).append({"transaction_id": tx_id, "timestamp": timestamp})
    for edges in by_pair.values():
        edges.sort(key=lambda item: (item["timestamp"], item["transaction_id"]))
    return by_pair


def detect_rapid_chains(graph: nx.MultiDiGraph, rules: DetectionRules) -> list[dict]:
    """Find simple directed paths with time-ordered transfers in a bounded window."""
    edges = _temporal_edges(graph)
    adjacency: dict[Any, list[Any]] = {}
    for source, target in edges:
        adjacency.setdefault(source, []).append(target)
    window_seconds = rules.rapid_chain_window_minutes * 60
    # Report paths at the configured minimum length. Longer paths contain
    # shorter qualifying subpaths and multiplying path lengths can explode on
    # a dense graph, so they are not redundantly enumerated.
    max_hops = max(1, min(rules.rapid_chain_min_hops, max(1, graph.number_of_nodes() - 1)))
    results, seen = [], set()
    # Start paths from each node and extend only within the bounded hop depth.
    for start in graph.nodes:
        stack = [(start, [start], [])]
        while stack:
            node, path, selected = stack.pop()
            if len(selected) >= rules.rapid_chain_min_hops:
                key = tuple(edge["transaction_id"] for edge in selected)
                if key not in seen:
                    seen.add(key)
                    results.append({"pattern_name": "rapid_chain", "accounts": path.copy(),
                                    "transaction_ids": list(key), "timestamps": [selected[0]["timestamp"].isoformat(), selected[-1]["timestamp"].isoformat()],
                                    "reason": f"A directed path of {len(selected)} transfers completed within {rules.rapid_chain_window_minutes} minutes.",
                                    "thresholds": {"rapid_chain_min_hops": rules.rapid_chain_min_hops, "rapid_chain_window_minutes": rules.rapid_chain_window_minutes},
                                    "evidence": {"hop_count": len(selected)}})
            if len(selected) >= max_hops:
                continue
            for nxt in adjacency.get(node, []):
                if nxt in path:
                    continue
                for edge in edges[(node, nxt)]:
                    if selected and edge["timestamp"] < selected[-1]["timestamp"]:
                        continue
                    chain = [*selected, edge]
                    if (chain[-1]["timestamp"] - chain[0]["timestamp"]).total_seconds() > window_seconds:
                        continue
                    stack.append((nxt, [*path, nxt], chain))
    return results


def detect_circular_transfers(graph: nx.MultiDiGraph, rules: DetectionRules) -> list[dict]:
    """Enumerate bounded simple cycles; missing or invalid timestamps are ignored."""
    simple = nx.DiGraph()
    simple.add_nodes_from(graph.nodes)
    simple.add_edges_from((u, v) for u, v in graph.edges() if u != v)
    by_pair = _temporal_edges(graph)
    results, seen = [], set()
    for cycle in nx.simple_cycles(simple, length_bound=rules.circular_max_length):
        if len(cycle) < 2 or len(cycle) > rules.circular_max_length:
            continue
        # Canonical rotation prevents reporting the same directed cycle twice.
        rotations = [tuple(cycle[i:] + cycle[:i]) for i in range(len(cycle))]
        canonical = min(rotations, key=lambda item: tuple(map(str, item)))
        if canonical in seen:
            continue
        seen.add(canonical)
        paths = list(zip(canonical, canonical[1:] + canonical[:1]))
        options = [by_pair.get(pair, []) for pair in paths]
        if any(not choices for choices in options):
            continue
        # A cycle has no natural first edge. Test bounded combinations by full
        # time span, rather than incorrectly requiring timestamps to increase
        # from the canonical first node around the cycle.
        # Cap combinations so parallel transfers cannot create an unbounded
        # Cartesian search on a modest machine.
        chosen = None
        for combination in islice(product(*options), 1000):
            selected = list(combination)
            earliest = min(edge["timestamp"] for edge in selected)
            latest = max(edge["timestamp"] for edge in selected)
            if (latest - earliest).total_seconds() <= rules.circular_window_minutes * 60:
                chosen = sorted(selected, key=lambda edge: (edge["timestamp"], edge["transaction_id"]))
                break
        if chosen is None:
            continue
        earliest, latest = chosen[0]["timestamp"], chosen[-1]["timestamp"]
        results.append({"pattern_name": "circular_transfer", "accounts": list(canonical),
                        "transaction_ids": [edge["transaction_id"] for edge in chosen],
                        "timestamps": [chosen[0]["timestamp"].isoformat(), chosen[-1]["timestamp"].isoformat()],
                        "reason": f"A directed cycle of {len(canonical)} accounts completed within {rules.circular_window_minutes} minutes.",
                        "thresholds": {"circular_max_length": rules.circular_max_length, "circular_window_minutes": rules.circular_window_minutes},
                        "evidence": {"cycle_length": len(canonical), "time_span_minutes": (latest - earliest).total_seconds() / 60}})
    return results


def detect_rapid_pass_through(graph: nx.MultiDiGraph, rules: DetectionRules) -> list[dict]:
    """Match each incoming transfer to a later outgoing transfer at same account.

    An outgoing transaction is assigned at most once, so unrelated transfers
    cannot inflate the pass-through percentage by being reused across inputs.
    """
    results = []
    limit = rules.pass_through_window_minutes * 60
    for account in graph.nodes:
        incoming, outgoing = [], []
        for source, _, key, data in graph.in_edges(account, keys=True, data=True):
            timestamp = _parse_time(data.get("timestamp"))
            try: amount = float(data.get("amount"))
            except (TypeError, ValueError): continue
            if timestamp and amount > 0:
                incoming.append({"transaction_id": str(data.get("transaction_id", key)), "timestamp": timestamp, "amount": amount, "counterparty": source})
        for _, target, key, data in graph.out_edges(account, keys=True, data=True):
            timestamp = _parse_time(data.get("timestamp"))
            try: amount = float(data.get("amount"))
            except (TypeError, ValueError): continue
            if timestamp and amount > 0:
                outgoing.append({"transaction_id": str(data.get("transaction_id", key)), "timestamp": timestamp, "amount": amount, "counterparty": target})
        used_outgoing, matched = set(), []
        for received in sorted(incoming, key=lambda row: row["timestamp"]):
            candidates = [(index, sent) for index, sent in enumerate(outgoing) if index not in used_outgoing and received["timestamp"] <= sent["timestamp"] and (sent["timestamp"] - received["timestamp"]).total_seconds() <= limit]
            if not candidates:
                continue
            index, sent = min(candidates, key=lambda pair: (pair[1]["timestamp"], pair[1]["transaction_id"]))
            used_outgoing.add(index)
            matched.append((received, sent))
        if not matched:
            continue
        total_in = sum(received["amount"] for received, _ in matched)
        total_out = sum(min(received["amount"], sent["amount"]) for received, sent in matched)
        ratio = total_out / total_in if total_in else 0
        if ratio < rules.pass_through_min_percentage:
            continue
        ordered = sorted([row for pair in matched for row in pair], key=lambda row: row["timestamp"])
        results.append({"pattern_name": "rapid_pass_through", "accounts": [account] + sorted({row["counterparty"] for pair in matched for row in pair}, key=str),
                        "transaction_ids": [row["transaction_id"] for row in ordered],
                        "timestamps": [ordered[0]["timestamp"].isoformat(), ordered[-1]["timestamp"].isoformat()],
                        "reason": f"Matched outgoing value is {ratio:.1%} of matched incoming value within {rules.pass_through_window_minutes} minutes.",
                        "thresholds": {"pass_through_min_percentage": rules.pass_through_min_percentage, "pass_through_window_minutes": rules.pass_through_window_minutes},
                        "evidence": {"matched_incoming_amount": total_in, "matched_outgoing_amount": total_out, "matched_percentage": ratio, "matched_pairs": len(matched), "time_range": [ordered[0]["timestamp"].isoformat(), ordered[-1]["timestamp"].isoformat()]}})
    return results
