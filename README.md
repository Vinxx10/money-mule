# Money Mule Ring Detector

An investigation-support prototype for exploring graph-based financial fraud detection with synthetic banking data.

> Risk scores and suspicious flags are indicators for investigation, not proof of criminal activity.

## Project status

The project is being developed incrementally according to the roadmap in the project brief. Tasks 1–3 are implemented: the repository foundation, synthetic simulator, transaction processing, and NetworkX transaction graph are available.

## Generate data and inspect the graph

```bash
python -m simulator.generator
python -m graph
```

The simulator writes `data/raw/accounts.csv` and `data/raw/transactions.csv`. Accounts are nodes and individual transfers are directed edges. A `MultiDiGraph` preserves repeated transfers between the same accounts as separate edges. The graph summary reports degree, weak/strong connectivity, degree centrality, betweenness centrality, and PageRank. These are descriptive network metrics, not fraud decisions.

### Advanced graph analysis

Run `python -m graph` to produce the structural analysis report. BFS and DFS start from an account and follow outgoing transaction direction; reachable accounts and shortest paths use the same directed interpretation. A shortest path minimizes transfer count, not transferred value or elapsed time.

Density is the number of unique directed account pairs divided by `N × (N−1)`; multiple transfers between one pair count once in density but remain separate edges and count separately in transaction degrees. Weak components ignore direction for connectivity; strong components require paths in both directions. Degree centrality normalizes connection count, betweenness estimates how often a node lies on shortest paths, and PageRank reflects incoming link structure. These metrics describe structure and do not assign guilt or fraud risk.

Louvain community detection uses a separate undirected projection because the algorithm is defined for undirected graphs. Direction is discarded in that projection, while parallel transfer edges contribute their summed transaction count as weight. The original directed `MultiDiGraph` remains unchanged. Betweenness is exact by default for graphs up to 100 nodes; on larger graphs the report samples 100 source nodes and labels the result approximate. Exact betweenness can be expensive on large networks.

The report also groups repeated transactions by ordered sender/receiver pair and reports transfer count, total amount, and first/last timestamps without merging original edges.

## Generate a synthetic dataset

```python
from src.data.generator import GeneratorConfig, generate_dataset

config = GeneratorConfig(
    num_accounts=500,
    num_transactions=10_000,
    suspicious_frequency=0.10,
    seed=42,
)
dataset = generate_dataset(config)
dataset.save("data/generated/example")
```

This writes `accounts.csv`, `transactions.csv`, and `scenario_labels.csv`. Scenario labels are intentionally kept separate from transactions so later model evaluation can distinguish generated ground truth from input features.

## Process account and transaction CSVs

The feature pipeline accepts both simulator transaction endpoint names (`sender_id`/`receiver_id`) and the earlier `sender_account`/`receiver_account` names. It joins activity features to every account row, so accounts with no transfers remain present with zero activity.

```python
from src.features.processing import process_dataset, summarize_dataset

processed = process_dataset("data/raw/transactions.csv", "data/raw/accounts.csv")
print(processed.account_features.head())
print(summarize_dataset(processed))
```

The summary includes total, active, and inactive account counts; transaction and label counts; per-pattern counts; total value; time range; and validation issues.

## Planned architecture

```text
Synthetic data -> Processing/features -> Graph analytics
                                      -> Traditional ML
                                      -> GNNs
                                      -> Detection/evidence
                                      -> Neo4j -> FastAPI -> React dashboard
```

## Repository layout

```text
money-mule/
├── data/          # Generated datasets and experiment outputs (not committed)
├── docs/          # Architecture and project documentation
├── notebooks/     # Optional exploratory notebooks
├── src/           # Python application packages
│   ├── api/       # FastAPI application and routes
│   ├── data/      # Data generation and loading
│   ├── database/  # Neo4j integration
│   ├── detection/ # Rules, scoring, evidence, and ring detection
│   ├── features/  # Feature engineering
│   ├── graph/     # NetworkX construction and analytics
│   └── ml/        # Traditional ML and GNN pipelines
├── dashboard/     # React + TypeScript frontend
└── tests/         # Unit and integration tests
```

## Development setup

This foundation targets Python 3.11+ and Node.js 20+. Phase-specific dependencies will be added as each phase is implemented. A virtual environment is recommended:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
```

Install the currently declared Python dependencies with:

```bash
pip install -r requirements.txt
```

Run the test suite with:

```bash
pytest
```

The React dashboard will be initialized in a later phase.

## Principles

- Use synthetic data only.
- Keep generated data, credentials, and local configuration out of version control.
- Prefer small, typed, testable modules.
- Keep detection explanations and evidence alongside risk scores.
- Document limitations and avoid treating model output as a final decision.

## Roadmap

1. Project foundation (complete)
2. Synthetic transaction data generator (complete)
3. Data processing and feature engineering (complete)
4. NetworkX graph construction and analytics (complete)
5. Rule-based detection
6. Network and ring detection
7. Traditional machine learning
8. Graph neural networks
9. Neo4j integration
10. FastAPI backend
11. React dashboard
12. Integration and testing
13. Documentation and finalization
