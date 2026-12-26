# CPU GNN experiment

Install the CPU version of PyTorch and the project dependencies in a virtual environment.

```bash
python -m pip install 'torch==2.9.1' --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements-gnn.txt
python -m src.gnn.train --epochs 100 --output-dir outputs/gnn_baseline
```

The default input is `data/generated/ml_relationships/`. Supply `--accounts` and `--transactions` to use another compatible synthetic dataset. The experiment observes transactions through minute 6 and predicts the account label defined by minute 12. Scenario groups stay together. The graph snapshot includes unlabeled test topology during message passing, so this is a transductive evaluation. Scaling uses training rows and training-to-training edges.

The structural GCN uses node features and directed edges. The edge aware model separately averages incoming and outgoing messages incorporating amount and age of each transaction. Parallel edges remain separate. Both use validation loss for early stopping and validation scores to choose a threshold with a 5% false positive target. Saved models, preprocessing information and metrics are in the output directory. The recorded epoch count includes early stopping checks.

The first run used seed 42 on CPU. Results are synthetic and cover one split. Compare with the fixed cohort Logistic Regression result on the same seed before drawing conclusions. Independent graph and time holdouts remain future work.
