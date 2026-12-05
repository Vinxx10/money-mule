from .builder import build_graph, load_graph_data
from .metrics import build_analysis_report


def main() -> None:
    accounts, transactions = load_graph_data()
    graph = build_graph(accounts, transactions)
    report = build_analysis_report(graph)
    print(f"Accounts: {report['total_nodes']}\nTransactions: {report['total_edges']}\nUnique directed pairs: {report['unique_directed_pairs']}\nDensity: {report['density']:.6f} (unique directed pairs / N(N-1))")
    print(f"Weak components: {report['weakly_connected_components']} (largest: {report['largest_weak_component_size']})\nStrong components: {report['strongly_connected_components']}")
    print(f"Betweenness: {'sampled approximation' if report['betweenness_approximate'] else 'exact'}")
    print(f"Communities: {report['community_count']} (sizes: {report['community_sizes']})")
    print("\nTop in-degree:", report["top_in_degree"])
    print("Top out-degree:", report["top_out_degree"])
    print("Top degree centrality:", report["top_degree_centrality"])
    print("Repeated account-pair transfers:", report["repeated_transactions"][:10])


if __name__ == "__main__":
    main()
