import argparse

from graph.builder import build_graph, load_graph_data
from .detector import detect_patterns
from .reports import terminal_summary, write_csv_report, write_json_report
from .rules import DetectionRules


def main() -> None:
    parser = argparse.ArgumentParser(description="Run synthetic transaction pattern checks")
    parser.add_argument("--accounts", default="data/raw/accounts.csv")
    parser.add_argument("--transactions", default="data/raw/transactions.csv")
    parser.add_argument("--json", default="outputs/detection_report.json")
    parser.add_argument("--csv", default="outputs/detection_findings.csv")
    args = parser.parse_args()
    accounts, transactions = load_graph_data(args.accounts, args.transactions)
    graph = build_graph(accounts, transactions)
    findings = detect_patterns(graph, DetectionRules())
    print(terminal_summary(findings))
    write_json_report(findings, args.json)
    write_csv_report(findings, args.csv)
    print(f"\nJSON: {args.json}\nCSV: {args.csv}")


if __name__ == "__main__":
    main()
