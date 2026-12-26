"""Leakage-conscious account features derived from accounts and transactions."""

from __future__ import annotations

import numpy as np
import pandas as pd
import networkx as nx
from bisect import bisect_left



FEATURE_COLUMNS = [
    "account_age_days", "initial_balance", "incoming_count", "outgoing_count",
    "unique_senders", "unique_receivers", "total_incoming", "total_outgoing",
    "average_incoming", "average_outgoing", "maximum_incoming", "maximum_outgoing",
    "average_intertransfer_minutes", "rapid_pass_through_ratio", "tx_count_1d",
    "tx_count_7d", "tx_count_30d", "in_degree", "out_degree", "degree_centrality",
    "pagerank", "fan_in_indicator", "fan_out_indicator", "rapid_chain_indicator",
    "circular_indicator", "pass_through_indicator", "account_type_business",
    "tx_count_1h", "tx_count_6h", "unique_counterparties_7d",
    "max_sender_fan_out_1h", "max_receiver_fan_in_1h",
    "recent_new_sender_count_1h", "recent_new_receiver_count_1h",
    "recent_known_sender_fraction_1h", "recent_known_receiver_fraction_1h",
    "activity_change_1h", "prior_pair_frequency_1h",
]

RELATIONSHIP_FEATURES = [
    "recent_new_sender_count_1h", "recent_new_receiver_count_1h",
    "recent_known_sender_fraction_1h", "recent_known_receiver_fraction_1h",
]

ACTIVITY_HISTORY_FEATURES = ["activity_change_1h", "prior_pair_frequency_1h"]


def extract_account_features(accounts: pd.DataFrame, transactions: pd.DataFrame, *, cutoff: pd.Timestamp | str | None = None) -> pd.DataFrame:
    """Create one row per account using observed transaction behavior only.

    Labels, scenario IDs, and planted pattern names are never inputs. Time
    windows use the latest observed transaction timestamp as the observation
    endpoint; this is a retrospective experiment, not a streaming snapshot.
    """
    required = {"account_id", "account_age_days", "initial_balance", "account_type"}
    if required - set(accounts.columns):
        raise ValueError(f"account data missing columns: {sorted(required - set(accounts.columns))}")
    tx = transactions.rename(columns={"sender_account": "sender_id", "receiver_account": "receiver_id"}).copy()
    required_tx = {"transaction_id", "sender_id", "receiver_id", "amount", "timestamp"}
    if required_tx - set(tx.columns):
        raise ValueError(f"transaction data missing columns: {sorted(required_tx - set(tx.columns))}")
    tx["amount"] = pd.to_numeric(tx["amount"], errors="coerce")
    tx["timestamp"] = pd.to_datetime(tx["timestamp"], errors="coerce", utc=True, format="ISO8601")
    tx = tx.dropna(subset=["sender_id", "receiver_id", "amount", "timestamp"])
    if cutoff is not None:
        cutoff = pd.to_datetime(cutoff, utc=True)
        tx = tx.loc[tx.timestamp.le(cutoff)].copy()
    tx = tx.loc[(tx["amount"] > 0) & tx["sender_id"].ne(tx["receiver_id"])].copy()
    if tx.empty:
        result = accounts[["account_id", "account_age_days", "initial_balance", "account_type"]].copy()
        for column in FEATURE_COLUMNS:
            if column not in result:
                result[column] = 0.0
        result["account_type_business"] = result["account_type"].eq("business").astype(int)
        return result[["account_id", *FEATURE_COLUMNS]].replace([np.inf, -np.inf], np.nan).fillna(0)

    origin = pd.to_datetime(cutoff, utc=True) if cutoff is not None else tx["timestamp"].max()
    account_ids = accounts["account_id"].astype(str)
    tx[["sender_id", "receiver_id"]] = tx[["sender_id", "receiver_id"]].astype(str)
    incoming = tx.groupby("receiver_id")["amount"].agg([("incoming_count", "size"), ("total_incoming", "sum"), ("average_incoming", "mean"), ("maximum_incoming", "max")])
    outgoing = tx.groupby("sender_id")["amount"].agg([("outgoing_count", "size"), ("total_outgoing", "sum"), ("average_outgoing", "mean"), ("maximum_outgoing", "max")])
    senders = tx.groupby("receiver_id")["sender_id"].nunique().rename("unique_senders")
    receivers = tx.groupby("sender_id")["receiver_id"].nunique().rename("unique_receivers")
    result = accounts[["account_id", "account_age_days", "initial_balance", "account_type"]].copy()
    result["account_id"] = result["account_id"].astype(str)
    for frame, key in ((incoming, "receiver_id"), (outgoing, "sender_id")):
        frame.index = frame.index.astype(str)
        result = result.merge(frame, left_on="account_id", right_index=True, how="left")
    for series in (senders, receivers):
        series.index = series.index.astype(str)
        result = result.merge(series, left_on="account_id", right_index=True, how="left")

    # Mean elapsed time from a receipt to the next outgoing transaction at that account.
    incoming_records = {account: group.sort_values("timestamp")[["timestamp", "amount"]].to_dict("records") for account, group in tx.groupby("receiver_id")}
    incoming_times = {account: [row["timestamp"] for row in rows] for account, rows in incoming_records.items()}
    outgoing_records = {account: group.sort_values("timestamp")[["timestamp", "amount"]].to_dict("records") for account, group in tx.groupby("sender_id")}
    outgoing_timestamp_map = {account: [row["timestamp"] for row in rows] for account, rows in outgoing_records.items()}
    gaps = {}
    for account in account_ids:
        ins = incoming_times.get(account, [])
        outs = outgoing_timestamp_map.get(account, [])
        matched = []
        j = 0
        for received in ins:
            while j < len(outs) and outs[j] < received:
                j += 1
            if j < len(outs):
                matched.append((outs[j] - received).total_seconds() / 60)
                j += 1
        gaps[account] = float(np.mean(matched)) if matched else np.nan
    result["average_intertransfer_minutes"] = result.account_id.map(gaps)

    # Match each receipt with at most one later outgoing amount in a 24h window.
    ratios = {}
    for account in account_ids:
        received_rows = incoming_records.get(account, [])
        outs = outgoing_records.get(account, [])
        times = outgoing_timestamp_map.get(account, [])
        used, matched_in, matched_out = 0, 0.0, 0.0
        for received in received_rows:
            start_index = max(used, bisect_left(times, received["timestamp"]))
            if start_index < len(outs) and times[start_index] - received["timestamp"] <= pd.Timedelta(hours=24):
                used = start_index + 1
                matched_in += float(received["amount"])
                matched_out += min(float(received["amount"]), float(outs[start_index]["amount"]))
        ratios[account] = matched_out / matched_in if matched_in else 0.0
    result["rapid_pass_through_ratio"] = result.account_id.map(ratios)

    for days in (1, 7, 30):
        recent = tx.loc[tx.timestamp >= origin - pd.Timedelta(days=days)]
        counts = pd.concat([recent.sender_id, recent.receiver_id]).value_counts()
        result[f"tx_count_{days}d"] = result.account_id.map(counts).fillna(0)

    # Short windows capture bursts while remaining strictly within the
    # observation period used for each account's prediction.
    for hours in (1, 6):
        recent = tx.loc[tx.timestamp >= origin - pd.Timedelta(hours=hours)]
        counts = pd.concat([recent.sender_id, recent.receiver_id]).value_counts()
        result[f"tx_count_{hours}h"] = result.account_id.map(counts).fillna(0)
        if hours == 1:
            recent_1h = recent

    # For an account at the edge of a fan pattern, its own transaction count
    # may be only one. These features describe the recent activity of the
    # counterparty it transacted with, without using planted labels or IDs.
    recent_out_degree = recent_1h.groupby("sender_id").receiver_id.nunique()
    recent_in_degree = recent_1h.groupby("receiver_id").sender_id.nunique()
    inbound_pairs = recent_1h[["receiver_id", "sender_id"]].rename(
        columns={"receiver_id": "account_id", "sender_id": "counterparty_id"}
    )
    inbound_pairs["counterparty_fan"] = inbound_pairs.counterparty_id.map(recent_out_degree)
    sender_fan = inbound_pairs.groupby("account_id").counterparty_fan.max()
    outbound_pairs = recent_1h[["sender_id", "receiver_id"]].rename(
        columns={"sender_id": "account_id", "receiver_id": "counterparty_id"}
    )
    outbound_pairs["counterparty_fan"] = outbound_pairs.counterparty_id.map(recent_in_degree)
    receiver_fan = outbound_pairs.groupby("account_id").counterparty_fan.max()
    result["max_sender_fan_out_1h"] = result.account_id.map(sender_fan).fillna(0)
    result["max_receiver_fan_in_1h"] = result.account_id.map(receiver_fan).fillna(0)
    # Compare recent directed relationships with the preceding 30 days,
    # excluding the current hour from the historical reference.
    history = tx.loc[(tx.timestamp >= origin - pd.Timedelta(days=30)) &
                     (tx.timestamp < origin - pd.Timedelta(hours=1)), ["sender_id", "receiver_id"]].drop_duplicates()
    known_pairs = set(history.itertuples(index=False, name=None))
    recent_pairs = recent_1h[["sender_id", "receiver_id"]].drop_duplicates().copy()
    recent_pairs["known"] = [pair in known_pairs for pair in recent_pairs[["sender_id", "receiver_id"]].itertuples(index=False, name=None)]
    for account_column, direction in (("receiver_id", "sender"), ("sender_id", "receiver")):
        known = recent_pairs.groupby(account_column).known.agg(["sum", "size"])
        result[f"recent_new_{direction}_count_1h"] = result.account_id.map(known["size"] - known["sum"]).fillna(0)
        result[f"recent_known_{direction}_fraction_1h"] = result.account_id.map(known["sum"] / known["size"]).fillna(0)
    prior = tx.loc[(tx.timestamp >= origin - pd.Timedelta(days=30)) &
                   (tx.timestamp < origin - pd.Timedelta(hours=1))]
    prior_counts = pd.concat([prior.sender_id, prior.receiver_id]).value_counts()
    # Compare the latest hour with the average hourly activity in the prior
    # 29 days and 23 hours. A smoothing count handles inactive accounts.
    baseline = result.account_id.map(prior_counts).fillna(0) / (30 * 24 - 1)
    result["activity_change_1h"] = (result.tx_count_1h + 1) / (baseline + 1)
    pair_counts = prior.groupby(["sender_id", "receiver_id"]).size().to_dict()
    recent_pairs["prior_count"] = [pair_counts.get(pair, 0) for pair in recent_pairs[["sender_id", "receiver_id"]].itertuples(index=False, name=None)]
    sender_counts = recent_pairs.groupby("sender_id").prior_count.sum()
    receiver_counts = recent_pairs.groupby("receiver_id").prior_count.sum()
    result["prior_pair_frequency_1h"] = result.account_id.map(sender_counts).fillna(0) + result.account_id.map(receiver_counts).fillna(0)
    recent_week = tx.loc[tx.timestamp >= origin - pd.Timedelta(days=7)]
    counterparties = {}
    for account, group in recent_week.groupby("sender_id"):
        counterparties.setdefault(str(account), set()).update(group.receiver_id.astype(str))
    for account, group in recent_week.groupby("receiver_id"):
        counterparties.setdefault(str(account), set()).update(group.sender_id.astype(str))
    result["unique_counterparties_7d"] = result.account_id.map(
        {account: len(others) for account, others in counterparties.items()}
    ).fillna(0)

    # Build graph-derived features from the already validated and cutoff-
    # filtered rows above. Using the original full transaction frame here
    # would leak future topology into a chronological experiment.
    graph = nx.MultiDiGraph()
    graph.add_nodes_from(account_ids)
    graph.add_edges_from(tx[["sender_id", "receiver_id"]].itertuples(index=False, name=None))
    # Avoid computing betweenness here: it is not an input feature and can be
    # substantially more expensive than these account-local graph metrics.
    graph_metrics = {"in_degree": dict(graph.in_degree()), "out_degree": dict(graph.out_degree()),
                     "degree_centrality": nx.degree_centrality(graph), "pagerank": nx.pagerank(graph)}
    for name, values in (("in_degree", graph_metrics["in_degree"]), ("out_degree", graph_metrics["out_degree"]),
                         ("degree_centrality", graph_metrics["degree_centrality"]), ("pagerank", graph_metrics["pagerank"])):
        result[name] = result.account_id.map(values)
    # These indicators are recalculated from unlabeled topology/timestamps.
    # Keep the large-graph calculations bounded instead of invoking exhaustive
    # rule finding during feature extraction.
    result["fan_in_indicator"] = (result.unique_senders >= 6).astype(int)
    result["fan_out_indicator"] = (result.unique_receivers >= 6).astype(int)
    result["pass_through_indicator"] = (result.rapid_pass_through_ratio >= 0.8).astype(int)
    outgoing_by_account = {
        account: group.sort_values("timestamp")[["receiver_id", "timestamp"]].to_dict("records")
        for account, group in tx.groupby("sender_id")
    }
    outgoing_times = {account: [row["timestamp"] for row in rows] for account, rows in outgoing_by_account.items()}
    rapid_accounts = set()
    for row in tx[["sender_id", "receiver_id", "timestamp"]].itertuples(index=False):
        second_account = row.receiver_id
        options = outgoing_by_account.get(second_account, [])
        times = outgoing_times.get(second_account, [])
        start_index = bisect_left(times, row.timestamp)
        for second in options[start_index:]:
            if second["timestamp"] - row.timestamp > pd.Timedelta(minutes=60):
                break
            third_options = outgoing_by_account.get(second["receiver_id"], [])
            third_times = outgoing_times.get(second["receiver_id"], [])
            third_index = bisect_left(third_times, second["timestamp"])
            if third_index < len(third_options) and third_options[third_index]["timestamp"] - row.timestamp <= pd.Timedelta(minutes=60):
                rapid_accounts.update((row.sender_id, second_account, second["receiver_id"], third_options[third_index]["receiver_id"]))
                break
    result["rapid_chain_indicator"] = result.account_id.isin(rapid_accounts).astype(int)
    # Only count members of small directed strongly-connected components as
    # a local circularity indicator; huge components are not useful evidence.
    small_cycle_accounts = {node for component in nx.strongly_connected_components(graph)
                            if 2 <= len(component) <= 6 for node in component}
    result["circular_indicator"] = result.account_id.isin(small_cycle_accounts).astype(int)
    result["account_type_business"] = result.account_type.astype(str).str.lower().eq("business").astype(int)
    return result[["account_id", *FEATURE_COLUMNS]].replace([np.inf, -np.inf], np.nan).fillna(0)
