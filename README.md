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

## Rule based pattern review

The rule engine reads the existing `data/raw/accounts.csv` and `data/raw/transactions.csv`, builds the existing directed `MultiDiGraph`, and produces evidence-backed structural findings. A finding is an investigation lead; it is not a fraud verdict or proof of crime.

Supported patterns:

- **Fan-in:** an account receives transactions from at least the configured number of unique senders.
- **Fan-out:** an account sends transactions to at least the configured number of unique receivers.
- **Rapid chain:** time ordered transfers form a directed path with at least the configured hop count inside a bounded time window.
- **Circular transfer:** a directed simple cycle completes within the selected window and does not exceed the maximum cycle length. Enumeration is bounded by the maximum length; invalid timestamps are skipped.
- **Rapid pass-through:** each incoming transaction is paired with a later outgoing transfer at that account within the configured window. Each outgoing transaction can be used once, and the matched outgoing amount is capped at its incoming amount when computing the percentage. This limits accidental matching across unrelated receipts.

Thresholds live in `src/detection/rules.py` as `DetectionRules`. For example, construct `DetectionRules(fan_in_min_unique_senders=5, rapid_chain_window_minutes=30, pass_through_min_percentage=0.9)` and pass it to `detect_patterns(graph, rules)`. Defaults are intentionally modest prototype values and should be tuned and evaluated against the synthetic scenarios.

Run the default detector:

```bash
python -m src.detection
```

It prints a terminal summary and writes `outputs/detection_report.json` and `outputs/detection_findings.csv`. Input paths and output paths can be supplied using `--accounts`, `--transactions`, `--json`, and `--csv`. Each finding contains an ID, rule/pattern, involved accounts, transaction IDs, reason, time range, thresholds, and evidence.

These rules are simple heuristics. Ordinary business activity can resemble fan in/out or cycles; timestamps may be incomplete; the synthetic data is not representative of all financial behavior; and these checks do not assess customer context, intent, or legal meaning. Findings can therefore include false positives and miss patterns outside their thresholds. Treat outputs as structural measurements for learning and investigation support only.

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

## Traditional account ML experiment

The supervised pipeline in `src/ml/` extracts account features from account attributes, transaction amounts/times, and graph topology. It includes incoming/outgoing counts and values, unique counterparties, activity in trailing 1-hour, 6-hour, 1-day, 7-day, and 30-day windows, a 24-hour matched pass-through ratio, account age/type/balance, degrees, degree centrality, PageRank, and topology indicators recalculated from the graph. It also records the largest recent fan-out among senders who paid an account, and the largest recent fan-in among receivers an account paid; these help describe accounts that are one transfer away from a fan hub. Planted label columns (`is_suspicious`, `pattern_type`, and `scenario_id`) are excluded from model inputs. The default task is early detection: features and labels use only transactions observed by a fixed action time after the first planted suspicious transfer. `--task beforehand` retains the separate experiment that uses earlier activity to predict suspicious participation after a cutoff.

The pipeline compares Logistic Regression, a depth-limited Decision Tree, and a bounded Random Forest. Imputation and Logistic Regression scaling are fitted inside sklearn pipelines using training rows only. Models use class weights. Scenario-connected accounts stay together through stratified group splits. By default, validation selects the threshold for maximum recall under a 5% false-positive-rate ceiling; set `--target-fpr` to change the ceiling or `--threshold` to supply a fixed threshold. Test data is not used for threshold choice. `--repeats N` repeats grouped splits with deterministic seeds and reports mean test metrics. Reported metrics include precision, recall, F1, accuracy, confusion matrix, false-positive/negative rates, and average precision.

Run with `python -m src.ml`. Metrics and locally trained model pipelines are written under `outputs/ml/`. `predict_accounts` reuses the trained pipeline and exact feature schema. Saved joblib files are executable pickle artifacts; load only artifacts created and trusted locally. Tree importance and Logistic Regression coefficients are included in run results. Isolation Forest scoring is available separately as an anomaly score, not a probability.

**Dataset limitation:** the original `data/raw/` snapshot has 29 positive accounts linked through overlapping scenario IDs into one connected positive group. The generator assigns disjoint participant groups to scenarios when account capacity permits, gives normal and suspicious transfers overlapping amount ranges, and can plant unlabeled normal lookalike motifs as hard negatives. For early detection, suspicious scenarios share a start time and use configurable short intervals. The default 6-minute action delay observes the first three transfers of each planted scenario; the label includes only accounts involved by that time. To create a larger experiment without replacing the original raw data, run:

```bash
python -m simulator.generator --output-dir data/generated/ml_early \
  --accounts 3000 --normal-transactions 30000 --scenarios 120 \
  --normal-lookalikes 200 --seed 42 --scenario-start-day 25 \
  --suspicious-interval-minutes 3
python -m src.ml --accounts data/generated/ml_early/accounts.csv \
  --transactions data/generated/ml_early/transactions.csv \
  --output-dir outputs/ml_early --task early-detection \
  --detection-delay-minutes 6 --target-fpr 0.05 --repeats 3
```

The split keeps whole scenario groups together and reports independent group counts separately from account counts. For early detection, the action time is first suspicious event plus the configured delay. The feature extractor excludes all later transactions, and the target labels only accounts involved by the action time. Normal lookalike motifs keep broad fan/chain/cycle shapes and overlapping amounts, but spread transfers over 12-hour intervals. The beforehand task continues to use future scenario participation as its target and is not the current focus.

The FPR ceiling intentionally trades recall for fewer false alarms. Each run reports validation-selected thresholds and test metrics for several FPR ceilings, plus mean and standard deviation across repeat splits. `outputs/ml*/heldout_account_predictions.csv` gives row-level test predictions so false positives and missed suspicious accounts can be inspected. The JSON records both account counts and independent scenario-group counts in each split. These reports help diagnose performance; they do not make synthetic performance representative of real-world performance.

The previous future-participation experiment can still be run explicitly with `--task beforehand` and `--feature-fraction 0.7`. It asks a different question and should not be compared directly with early-detection results.

### AMLSim account-label experiment

The bundled AMLSim sample can be used for a separate account-classification experiment:

```bash
python -m src.ml.amlsim \
  --archive AMLSim/sample/20K_fanin200cycle200.tgz \
  --output-dir outputs/ml_amlsim --seed 42 --repeats 3 --target-fpr 0.05
```

This reads account targets from `nodes.csv` (`isFraud`) and derives account features from the sample transaction history. Since this archive has no scenario IDs, it uses account-stratified splits; accounts from a shared laundering pattern can appear in both train and test. Treat the scores as an exploratory transductive benchmark, not an independent scenario-held-out result. The archived integer transaction step is mapped to one day per step for time-window features because its exact duration is not provided. PageRank, fast-chain, cycle, pass-through, and hourly-window inputs are left constant in this large-graph run. The archive metadata says 1,803 fraud accounts, while `nodes.csv` labels 1,804; the report records and uses the CSV count.

Results, held-out predictions, and trained model files are written to `outputs/ml_amlsim/`. AMLSim scores should not be compared directly with the earlier custom-simulator early-detection scores: the labels, feature set, split design, and prediction task differ.

For a stronger generalization check, evaluate the saved models on the separate cycle-only and fan-in-only archives. This does not retrain models or retune thresholds; both remain those selected using the combined archive's validation split:

```bash
python -m src.ml.amlsim --output-dir outputs/ml_amlsim --evaluate-external
```

The cycle-only and fan-in-only archives are used as separate sample-level holdouts. They contain no scenario IDs, so this cannot guarantee isolation of every individual planted scenario. Results are saved in `outputs/ml_amlsim/metrics.json` under `external_archive_test`, with row-level predictions in `external_archive_predictions.csv`. This remains a synthetic account-classification exercise, not evidence of real-world fraud detection performance.

To create a larger, more scenario-diverse early-detection experiment without touching `data/raw/`:

```bash
python -m simulator.generator --output-dir data/generated/ml_early \
  --accounts 3000 --normal-transactions 30000 --scenarios 120 \
  --normal-lookalikes 200 --seed 42
python -m src.ml --accounts data/generated/ml_early/accounts.csv \
  --transactions data/generated/ml_early/transactions.csv \
  --output-dir outputs/ml_early --detection-delay-minutes 6 \
  --target-fpr 0.05 --repeats 3
```

To challenge the model with normal motifs that can also happen quickly, generate a separate hard-negative dataset. The example makes 40% of normal lookalikes rapid, places them near the suspicious-scenario start, and gives them up to six minutes of start-time variation. Existing `ml_early` files remain untouched:

```bash
python -m simulator.generator --output-dir data/generated/ml_early_hardneg \
  --accounts 3000 --normal-transactions 30000 --scenarios 120 \
  --normal-lookalikes 200 --normal-lookalike-fast-fraction 0.4 \
  --normal-lookalike-fast-interval-minutes 6 \
  --normal-lookalike-start-day 25 --normal-lookalike-start-jitter-minutes 6 \
  --seed 42
python -m src.ml --accounts data/generated/ml_early_hardneg/accounts.csv \
  --transactions data/generated/ml_early_hardneg/transactions.csv \
  --output-dir outputs/ml_early_hardneg --task early-detection \
  --detection-delay-minutes 6 --target-fpr 0.05 --repeats 3
```

These rapid normal motifs are intentionally difficult negative examples: speed and graph shape alone may not distinguish them from planted suspicious activity. A lower score after adding them can mean the evaluation is more challenging and less dependent on an easy timing difference, rather than that the model code regressed. Compare precision, recall, false-positive rate, false-negative rate, average precision, and scenario-level counts with the original run.

The feature extractor now also includes `max_sender_fan_out_1h` and `max_receiver_fan_in_1h`. They describe whether an account recently transacted with a counterparty that is itself connected to several accounts in the same direction. On the 6-minute hard-negative set, adding these features raised mean Random Forest recall from 70.8% to 99.0%; this gain is specific to that generator setup, where suspicious transfers are 3 minutes apart and rapid normal controls are 6 minutes apart.

To stress-test the model with normal motifs that match both suspicious timing and start time, repeat the generation and training with a 3-minute interval and zero start jitter:

```bash
python -m simulator.generator --output-dir data/generated/ml_early_ambiguous \
  --accounts 3000 --normal-transactions 30000 --scenarios 120 \
  --normal-lookalikes 200 --normal-lookalike-fast-fraction 0.4 \
  --normal-lookalike-fast-interval-minutes 3 \
  --normal-lookalike-start-day 25 --normal-lookalike-start-jitter-minutes 0 \
  --seed 42
python -m src.ml --accounts data/generated/ml_early_ambiguous/accounts.csv \
  --transactions data/generated/ml_early_ambiguous/transactions.csv \
  --output-dir outputs/ml_early_ambiguous --task early-detection \
  --detection-delay-minutes 6 --target-fpr 0.05 --repeats 3
```

In this exact-match stress test, the Random Forest's mean recall was 40.3%, precision 65.8%, and false-positive rate 4.0%. Rapid normal motifs had the same visible shapes, timing, and start as suspicious motifs, so the transactions alone often do not reveal the simulator's hidden label. This is an intentional ambiguity check: it prevents the easier 6-minute-control result from being mistaken for robust detection quality. The relevant result files are kept separately under `outputs/ml_early_hardneg`, `outputs/ml_early_hardneg_v2`, `outputs/ml_early_equaltempo`, and `outputs/ml_early_ambiguous`.

Threshold alternatives are compared using validation data only. The test metrics shown for those alternatives are diagnostic; use the chosen validation threshold for final test reporting. More lookalike scenarios improve hard-negative coverage, while feature changes can help detect activity bursts. Neither guarantees better accuracy or recall, and results should be judged using precision, recall, false-positive/negative rates, average precision, and scenario-level coverage rather than accuracy alone.

To see how class prevalence changes reported metrics without retraining, enumerate every held-out account as the single minority-class example:

```bash
python -m src.ml.imbalance \
  --predictions outputs/ml_early/heldout_account_predictions.csv \
  --output outputs/ml_early/imbalance_study.json
```

This reuses saved out-of-sample predictions and thresholds. It evaluates one suspicious account among all normal test accounts, then one normal account among all suspicious test accounts. It reports metric averages and ranges across singleton choices and repeated splits. Accuracy is the fraction classified correctly; precision is the share of positive alerts that are truly positive; recall is the share of positives detected; F1 is the harmonic mean of precision and recall; false-positive rate is the share of normal accounts incorrectly flagged; false-negative rate is the share of suspicious accounts missed; and average precision summarizes ranking quality across thresholds. With only one minority account, precision or error rates can change sharply based on that account, so the range is more informative than a single number.

Training stops with an explanation if the supplied data cannot support a three-way scenario-group split. Small datasets with only a few independent groups per pattern produce unstable measurements. Synthetic performance does not establish real-world accuracy, and false positives/negatives remain possible.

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

## Relationship history experiment

The optional generator adds ordinary historical payments between some motif counterparties. The default probabilities are 70% for normal edges and 25% for suspicious edges. Both classes can have established or new relationships. These probabilities are synthetic assumptions and can be changed with `--normal-relationship-probability` and `--suspicious-relationship-probability`.

The four relationship features count recent new senders and receivers and measure the fraction of known counterparties. A relationship is known if the same directed pair had a payment during the previous 30 days, excluding the latest hour. Only transactions available by the cutoff are used.

```bash
python -m simulator.generator --output-dir data/generated/ml_relationships \
  --accounts 3000 --normal-transactions 30000 --scenarios 120 \
  --normal-lookalikes 200 --normal-lookalike-fast-fraction 0.4 \
  --normal-lookalike-fast-interval-minutes 3 \
  --normal-lookalike-start-day 25 --normal-lookalike-start-jitter-minutes 0 \
  --relationship-history --seed 42
python -m src.ml --accounts data/generated/ml_relationships/accounts.csv \
  --transactions data/generated/ml_relationships/transactions.csv \
  --output-dir outputs/ml_relationships_baseline --without-relationship-features --repeats 3
python -m src.ml --accounts data/generated/ml_relationships/accounts.csv \
  --transactions data/generated/ml_relationships/transactions.csv \
  --output-dir outputs/ml_relationships --repeats 3
```

Across three scenario splits, Random Forest recall increased from 56.3% to 74.3%, precision from 66.0% to 71.8%, and the false-positive rate changed from 5.7% to 5.6%. Logistic Regression reached 74.7% recall with the features. Both runs use the same history records. These results depend on the simulator's relationship probabilities and require validation on independent data.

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
