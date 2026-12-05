from pathlib import Path
import networkx as nx
from simulator.validation import validate_files


EDGE_ATTRIBUTES = ["transaction_id", "amount", "timestamp", "is_suspicious", "pattern_type", "scenario_id"]
NODE_ATTRIBUTES = ["account_age_days", "account_type", "initial_balance"]


def load_graph_data(accounts_path: str | Path = "data/raw/accounts.csv", transactions_path: str | Path = "data/raw/transactions.csv"):
    return validate_files(accounts_path, transactions_path)


def build_graph(accounts, transactions) -> nx.MultiDiGraph:
    graph = nx.MultiDiGraph()
    for row in accounts.to_dict("records"):
        graph.add_node(row["account_id"], **{key: row[key] for key in NODE_ATTRIBUTES})
    for row in transactions.to_dict("records"):
        graph.add_edge(row["sender_id"], row["receiver_id"], key=row["transaction_id"], **{key: row[key] for key in EDGE_ATTRIBUTES})
    return graph
