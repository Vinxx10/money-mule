# GNN design preparation

## Goal

Phase 8 will explore node classification. Each account receives a score for synthetic class 0 (normal) or 1 (suspicious). A score supports review and does not establish wrongdoing. Future work could classify transaction edges or entire subgraphs, each requiring its own labels and evaluation.

Traditional ML summarizes each account into a row and fits a classifier. A graph neural network (GNN) also combines information from neighboring accounts. This could help when an account has few transactions but is connected to a busy sender or receiver. The benefit is an experiment to measure against Logistic Regression, not a guarantee.

## Message passing

In one layer, an account receives messages describing its neighbors, aggregates them, and updates its representation. A second layer can incorporate information from neighbors of neighbors. Keep incoming and outgoing messages distinguishable so a payment from A to B does not imply a payment from B to A.

```text
A ──payment──> B ──payment──> C
               ↑
        incoming message from A
```

## Inputs

Use the existing account and transaction schemas and the cutoff aware feature extractor in `src/ml/features.py`. Node candidates include the following.

| Feature | Purpose |
| --- | --- |
| Account age and type | Describe account context where available. |
| Incoming and outgoing counts and unique counterparties | Describe volume and diversity of relationships. |
| Incoming and outgoing totals and averages | Describe transfer size and direction. |
| Recent counts and activity change | Compare bursts with past activity. |
| Known counterparty fraction and prior pair frequency | Describe familiarity with recent payment partners. |
| Degree and other graph summaries | Describe local connectivity. Compute only from the observed graph. |

Start with a compact subset and measure each feature group's contribution. Avoid duplicating highly correlated counts or combining rule findings with identical underlying features without checking their value. Fit scaling and imputation on training data only. Treat missing history separately from evidence of unusual behavior.

Each directed transaction has an amount and timestamp. Use scaled amount and time since the observation cutoff as edge attributes. Future versions may add time gaps between observed payments or available transaction metadata. Compute gaps using past observations only. IDs, scenario IDs, pattern names, and synthetic labels are excluded from model inputs.

## PyTorch Geometric representation

The existing `graph.builder.build_graph` returns a NetworkX `MultiDiGraph`. Preserve each edge and its direction in a future conversion.

- Map each account ID to a stable integer index and retain the reverse mapping for reports.
- `x` has shape `[number of accounts, number of node features]`.
- `edge_index` has shape `[2, number of transactions]`, with sender indices in the first row and receiver indices in the second.
- `edge_attr` has shape `[number of transactions, number of edge features]`. Its row order must match the columns of `edge_index`.
- `y` has one target per account. Keep labels and split masks separate from `x` and `edge_attr`.
- Train, validation and test masks select accounts belonging to disjoint scenario groups.

For example, map A to 0, B to 1 and C to 2. Payments A to B twice and B to C once give `edge_index = [[0, 0, 1], [1, 1, 2]]`. Three rows of `edge_attr` retain the individual amounts and times. Do not coalesce these edges. Keep transaction IDs alongside the mapping for evidence.

This is a static snapshot of transactions observed by the cutoff. Time attributes do not make a static GNN a temporal GNN. A temporal model would require ordered event processing and its own evaluation design.

## Architecture choices

| Architecture | Aggregation | Benefits | Limits and cost |
| --- | --- | --- | --- |
| GCN | Normalized aggregation of neighbor representations | Small and simple baseline | Standard GCN layers do not consume arbitrary edge attributes and can blur distinct neighbors. Sparse aggregation is generally inexpensive. |
| GraphSAGE | Aggregates sampled or full neighbor representations | Supports learning from neighborhoods and sampling for larger graphs | Sampling can miss rare edges. Standard aggregators need an explicit extension for edge attributes. |
| GAT | Learns attention weights over neighbors | Can weight different neighbors differently | Attention adds memory and computation, especially with multiple heads. Attention alone does not establish why a prediction occurred. |

Start with two small CPU GCN layers, for example 32 hidden units, as a structural baseline. Add a separate edge feature aggregation branch or an edge aware message function for the main comparison. Verify that changing amounts or times changes that branch's inputs. A plain GCN ignores `edge_attr` unless the implementation explicitly uses it. Preserve directed edges and decide explicitly how each message function handles incoming and outgoing edges. Compare the structural baseline and edge aware model on the same splits. GraphSAGE with sampling is a later option if memory becomes limiting.

## Splits and leakage

Use the existing scenario grouping approach in `src/ml/pipeline.py` and keep all accounts in a scenario or connected scenario group in one split. Include normal lookalike groups in the split. Fit preprocessing on training accounts and select thresholds on validation accounts. Reserve test labels for final evaluation.

The current simulator synchronizes scenario starts. Build graph and features only from transactions at or before each observation cutoff. For comparisons across delays, fix the target cohort and split assignments, as in `src/ml/compare_delays.py`. Earlier snapshots then predict the later outcome. Exclude label fields, scenario identifiers, and future edges from inputs. Graph wide metrics can include unlabeled test topology in a shared snapshot, so record this as a transductive evaluation. For a stricter inductive test, construct separate graphs and define how cross split edges are handled. A later chronological holdout should use independently generated periods or scenarios.

## Evaluation

Report precision, recall, F1, confusion matrices, false positive and false negative rates, and per pattern results. Compare against Phase 5 rules and Phase 6 Logistic Regression on the same accounts, observation time and target. Tune a configurable threshold on validation data, then freeze it for testing. Examine legitimate rapid motifs for false alarms and subtle partial patterns for misses. Evaluate multiple windows and account baselines where history exists. Provide observed transaction IDs and supporting feature summaries for review. Avoid counting correlated signals as independent evidence.

Synthetic labels describe the simulator's planted behavior and cannot establish real financial crime. Normal and suspicious motifs can be observationally identical. Report limitations and uncertainty, including different prevalence, missing context and scenario overlap.

## Phase 8 plan

1. Add a deterministic graph adapter with node mapping, aligned edge attributes and split masks.
2. Check mapping, repeated edges, cutoff filtering and feature exclusion with small fixtures.
3. Implement the small CPU structural baseline and an edge aware comparison.
4. Train with early stopping on validation data and compare against Logistic Regression and rules.
5. Save configuration, mappings, thresholds and evaluation results with the model.

Start with small graphs, sparse tensors and two layers. Measure memory and runtime before increasing size. GPU support and sampling can remain optional. PyTorch and PyTorch Geometric are future dependencies for Phase 8.

## Current compatibility and limits

The simulator supplies account IDs, ages, types and balances, plus transaction IDs, directed endpoints, amounts, timestamps and synthetic labels. The NetworkX builder preserves parallel edges using transaction IDs as keys. It also stores label metadata, which the future adapter must explicitly exclude from inputs. Account targets currently come from observed suspicious transfers in the ML pipeline. The graph builder itself does not create tensors, masks or a GNN adapter. These are Phase 8 work.
