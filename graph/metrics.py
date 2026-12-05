"""Structural and transaction-aware measurements for directed account graphs."""

from __future__ import annotations

from collections import Counter
from datetime import datetime
from typing import Hashable

import networkx as nx


def _require_account(graph: nx.DiGraph, account_id: Hashable) -> None:
    if account_id not in graph:
        raise KeyError(f"account {account_id!r} is not present in the graph")


def bfs_traversal(graph: nx.DiGraph, start_account: Hashable) -> list[Hashable]:
    """Return breadth-first visitation order following outgoing edges only."""
    _require_account(graph, start_account)
    return list(nx.bfs_tree(graph, start_account).nodes)


def dfs_traversal(graph: nx.DiGraph, start_account: Hashable) -> list[Hashable]:
    """Return depth-first visitation order following outgoing edges only."""
    _require_account(graph, start_account)
    return list(nx.dfs_preorder_nodes(graph, start_account))


def reachable_accounts(graph: nx.DiGraph, start_account: Hashable) -> set[Hashable]:
    """Accounts reachable from start by following transaction direction."""
    return set(bfs_traversal(graph, start_account))


def shortest_path(graph: nx.DiGraph, source: Hashable, target: Hashable) -> list[Hashable]:
    """Find a minimum-hop directed path; raises NetworkXNoPath when absent."""
    _require_account(graph, source)
    _require_account(graph, target)
    return nx.shortest_path(graph, source, target)


def rank_accounts(values: dict[Hashable, float], limit: int = 10) -> list[tuple[Hashable, float]]:
    return sorted(values.items(), key=lambda item: (-item[1], str(item[0])))[:limit]


def calculate_metrics(
    graph: nx.MultiDiGraph,
    *,
    betweenness_k: int | None = None,
    seed: int = 42,
    pagerank_alpha: float = 0.85,
) -> dict:
    """Compute structural measurements.

    A supplied ``betweenness_k`` samples source nodes, giving an approximation
    for larger networks. Multi-edge degree counts transactions; density uses
    unique directed pairs over the maximum possible ordered pairs.
    """
    node_count = graph.number_of_nodes()
    pair_graph = nx.DiGraph(graph)
    pair_count = pair_graph.number_of_edges()
    density = pair_count / (node_count * (node_count - 1)) if node_count > 1 else 0.0
    weak_components = list(nx.weakly_connected_components(graph))
    betweenness_options = {"normalized": True, "weight": None, "seed": seed}
    if betweenness_k is not None and 0 < betweenness_k < node_count:
        betweenness_options["k"] = betweenness_k
    betweenness = nx.betweenness_centrality(graph, **betweenness_options)
    return {
        "total_nodes": node_count,
        "total_edges": graph.number_of_edges(),
        "unique_directed_pairs": pair_count,
        "density": density,
        "in_degree": dict(graph.in_degree()),
        "out_degree": dict(graph.out_degree()),
        "total_degree": dict(graph.degree()),
        "weakly_connected_components": len(weak_components),
        "strongly_connected_components": nx.number_strongly_connected_components(graph),
        "largest_weak_component_size": max(map(len, weak_components), default=0),
        "in_degree_ranking": rank_accounts(dict(graph.in_degree())),
        "out_degree_ranking": rank_accounts(dict(graph.out_degree())),
        "degree_centrality": nx.degree_centrality(graph),
        "betweenness_centrality": betweenness,
        "betweenness_approximate": "k" in betweenness_options,
        "pagerank": nx.pagerank(graph, alpha=pagerank_alpha),
    }


def louvain_communities(graph: nx.MultiDiGraph, *, weight: str | None = "weight", seed: int = 42) -> list[set]:
    """Detect communities on a separate undirected projection.

    Direction is deliberately discarded for this algorithm because NetworkX
    Louvain operates on undirected graphs. Parallel transaction edges become
    a summed ``weight`` attribute in the projection; the input graph is intact.
    """
    projection = nx.Graph()
    projection.add_nodes_from(graph.nodes(data=True))
    for sender, receiver, data in graph.edges(data=True):
        if sender == receiver:
            continue
        edge_weight = float(data.get(weight, 1.0)) if weight else 1.0
        if projection.has_edge(sender, receiver):
            projection[sender][receiver]["weight"] += edge_weight
        else:
            projection.add_edge(sender, receiver, weight=edge_weight)
    if projection.number_of_edges() == 0:
        return [{node} for node in projection.nodes]
    return nx.community.louvain_communities(projection, weight="weight", seed=seed)


def summarize_account_pairs(graph: nx.MultiDiGraph) -> list[dict]:
    """Summarize parallel transfers without modifying or merging graph edges."""
    summaries = []
    for sender, receiver, edge_data in graph.edges(data=True):
        summaries.append((sender, receiver, edge_data))
    grouped: dict[tuple, list[dict]] = {}
    for sender, receiver, data in summaries:
        grouped.setdefault((sender, receiver), []).append(data)
    output = []
    for (sender, receiver), records in grouped.items():
        if len(records) < 2:
            continue
        timestamps = [datetime.fromisoformat(str(row["timestamp"]).replace("Z", "+00:00")) for row in records if row.get("timestamp")]
        output.append({
            "sender_id": sender,
            "receiver_id": receiver,
            "transaction_count": len(records),
            "total_amount": sum(float(row.get("amount", 0)) for row in records),
            "first_timestamp": min(timestamps).isoformat() if timestamps else "",
            "last_timestamp": max(timestamps).isoformat() if timestamps else "",
        })
    return sorted(output, key=lambda row: (-row["transaction_count"], str(row["sender_id"]), str(row["receiver_id"])))


def build_analysis_report(graph: nx.MultiDiGraph, *, top_n: int = 5, betweenness_k: int | None = 100, seed: int = 42) -> dict:
    metrics = calculate_metrics(graph, betweenness_k=betweenness_k, seed=seed)
    communities = louvain_communities(graph, seed=seed)
    metrics.update({
        "top_in_degree": metrics["in_degree_ranking"][:top_n],
        "top_out_degree": metrics["out_degree_ranking"][:top_n],
        "top_degree_centrality": rank_accounts(metrics["degree_centrality"], top_n),
        "community_count": len(communities),
        "community_sizes": sorted((len(group) for group in communities), reverse=True),
        "repeated_transactions": summarize_account_pairs(graph),
    })
    return metrics
