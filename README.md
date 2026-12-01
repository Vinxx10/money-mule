# Money Mule Ring Detector

An investigation-support prototype for exploring graph-based financial fraud detection with synthetic banking data.

> Risk scores and suspicious flags are indicators for investigation, not proof of criminal activity.

## Project status

The project is being developed incrementally according to the roadmap in the project brief. Phase 1 establishes the structure and development conventions; later phases will add data generation, graph analytics, detection, machine learning, APIs, and the dashboard.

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

1. Project foundation (current)
2. Synthetic transaction data generator
3. Data processing and feature engineering
4. NetworkX graph construction and analytics
5. Rule-based detection
6. Network and ring detection
7. Traditional machine learning
8. Graph neural networks
9. Neo4j integration
10. FastAPI backend
11. React dashboard
12. Integration and testing
13. Documentation and finalization
