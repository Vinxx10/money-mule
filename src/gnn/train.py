"""Train small directed graph classifiers on a fixed synthetic snapshot."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.preprocessing import StandardScaler
from torch import nn
from torch_geometric.data import Data
from torch_geometric.nn import GCNConv

from graph.builder import load_graph_data
from src.ml.features import FEATURE_COLUMNS, extract_account_features
from src.ml.pipeline import (_best_threshold, _metrics, grouped_split,
                             observed_account_labels, scenario_groups, select_detection_cutoff)


def prepare_graph(accounts, transactions, observation, target_cutoff, seed):
    features = extract_account_features(accounts, transactions, cutoff=observation)
    labels = observed_account_labels(accounts, transactions, target_cutoff)
    groups = scenario_groups(accounts, transactions)
    y = labels.set_index('account_id').target.reindex(features.account_id).to_numpy(dtype=np.int64)
    split = grouped_split(features, pd.Series(y), groups, seed=seed)
    ids = features.account_id.astype(str).tolist()
    mapping = {account: i for i, account in enumerate(ids)}
    tx = transactions.copy()
    tx['timestamp'] = pd.to_datetime(tx.timestamp, utc=True, format='ISO8601', errors='coerce')
    tx = tx.loc[tx.timestamp.le(observation)].copy()
    tx['amount'] = pd.to_numeric(tx.amount, errors='coerce')
    tx = tx.dropna(subset=['amount', 'sender_id', 'receiver_id'])
    tx = tx.loc[tx.amount.gt(0) & tx.sender_id.ne(tx.receiver_id)]
    source = tx.sender_id.astype(str).map(mapping)
    target = tx.receiver_id.astype(str).map(mapping)
    if source.isna().any() or target.isna().any():
        raise ValueError('transaction references an unknown account')
    edge_index = np.stack([source.to_numpy(dtype=np.int64), target.to_numpy(dtype=np.int64)])
    edge_values = np.column_stack([np.log1p(tx.amount.to_numpy()),
                                   (observation - tx.timestamp).dt.total_seconds().to_numpy() / 86400])
    node_scaler = StandardScaler().fit(features.iloc[split['train']][FEATURE_COLUMNS])
    x = node_scaler.transform(features[FEATURE_COLUMNS])
    train_edges = np.isin(edge_index[0], split['train']) & np.isin(edge_index[1], split['train'])
    if not train_edges.any():
        raise ValueError('no training-to-training edges for edge scaling')
    edge_scaler = StandardScaler().fit(edge_values[train_edges])
    edge_attr = edge_scaler.transform(edge_values)
    data = Data(x=torch.tensor(np.clip(x, -10, 10), dtype=torch.float32),
                edge_index=torch.tensor(edge_index, dtype=torch.long),
                edge_attr=torch.tensor(np.clip(edge_attr, -10, 10), dtype=torch.float32),
                y=torch.tensor(y, dtype=torch.long))
    for name, indices in split.items():
        mask = torch.zeros(len(ids), dtype=torch.bool)
        mask[indices] = True
        setattr(data, ('val' if name == 'validation' else name) + '_mask', mask)
    return data, ids, node_scaler, edge_scaler


class GCNBaseline(nn.Module):
    """Structural GCN baseline. Edge attributes are deliberately unused."""
    def __init__(self, width=32):
        super().__init__()
        self.first = GCNConv(len(FEATURE_COLUMNS), width)
        self.last = GCNConv(width, 2)

    def forward(self, data):
        hidden = self.first(data.x, data.edge_index).relu()
        hidden = nn.functional.dropout(hidden, p=0.2, training=self.training)
        return self.last(hidden, data.edge_index)


class EdgeLayer(nn.Module):
    """Aggregate separate incoming and outgoing transaction messages."""
    def __init__(self, inputs, width):
        super().__init__()
        self.message = nn.Linear(inputs + 2, width)
        self.update = nn.Linear(inputs + 2 * width, width)

    def forward(self, x, edges, attrs):
        source, target = edges
        incoming = self.message(torch.cat([x[source], attrs], dim=1)).relu()
        outgoing = self.message(torch.cat([x[target], attrs], dim=1)).relu()
        def average(messages, indices):
            total = x.new_zeros((len(x), messages.shape[1]))
            total.index_add_(0, indices, messages)
            count = x.new_zeros(len(x))
            count.index_add_(0, indices, torch.ones_like(indices, dtype=x.dtype))
            return total / count.clamp_min(1).unsqueeze(1)
        return self.update(torch.cat([x, average(incoming, target), average(outgoing, source)], dim=1)).relu()


class EdgeAwareGNN(nn.Module):
    def __init__(self, width=32):
        super().__init__()
        self.first = EdgeLayer(len(FEATURE_COLUMNS), width)
        self.second = EdgeLayer(width, width)
        self.output = nn.Linear(width, 2)

    def forward(self, data):
        x = self.first(data.x, data.edge_index, data.edge_attr)
        x = nn.functional.dropout(x, p=0.2, training=self.training)
        return self.output(self.second(x, data.edge_index, data.edge_attr))


def fit(model, data, epochs=100, patience=15):
    optimizer = torch.optim.Adam(model.parameters(), lr=0.003, weight_decay=0.0001)
    counts = torch.bincount(data.y[data.train_mask], minlength=2).float()
    loss_fn = nn.CrossEntropyLoss(weight=counts.sum() / (2 * counts.clamp_min(1)))
    best, state, stale = float('inf'), None, 0
    for epoch in range(1, epochs + 1):
        model.train()
        optimizer.zero_grad()
        loss = loss_fn(model(data)[data.train_mask], data.y[data.train_mask])
        loss.backward()
        optimizer.step()
        model.eval()
        with torch.no_grad():
            validation = float(loss_fn(model(data)[data.val_mask], data.y[data.val_mask]))
        if validation < best:
            best, state, stale = validation, {k: v.detach().clone() for k, v in model.state_dict().items()}, 0
        else:
            stale += 1
            if stale >= patience:
                break
    model.load_state_dict(state)
    model.eval()
    with torch.no_grad():
        scores = model(data).softmax(dim=1)[:, 1].numpy()
    threshold = _best_threshold(data.y[data.val_mask].numpy(), scores[data.val_mask.numpy()])
    return scores, threshold, epoch


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--accounts', default='data/generated/ml_relationships/accounts.csv')
    parser.add_argument('--transactions', default='data/generated/ml_relationships/transactions.csv')
    parser.add_argument('--output-dir', default='outputs/gnn')
    parser.add_argument('--epochs', type=int, default=100)
    parser.add_argument('--seed', type=int, default=42)
    args = parser.parse_args()
    if args.epochs < 1:
        parser.error('--epochs must be positive')
    torch.set_num_threads(2)
    accounts, transactions = load_graph_data(args.accounts, args.transactions)
    observation = select_detection_cutoff(transactions, delay_minutes=6)
    target = select_detection_cutoff(transactions, delay_minutes=12)
    data, ids, node_scaler, edge_scaler = prepare_graph(accounts, transactions, observation, target, args.seed)
    output = Path(args.output_dir)
    output.mkdir(parents=True, exist_ok=True)
    import joblib
    joblib.dump({'node_scaler': node_scaler, 'edge_scaler': edge_scaler, 'account_ids': ids,
                 'feature_columns': FEATURE_COLUMNS}, output / 'preprocessing.joblib')
    report = {'observation': observation.isoformat(), 'target_cutoff': target.isoformat(),
              'seed': args.seed, 'evaluation': 'scenario-held-out transductive snapshot', 'models': {}}
    for name, constructor in [('gcn', GCNBaseline), ('edge_aware', EdgeAwareGNN)]:
        torch.manual_seed(args.seed)
        model = constructor()
        scores, threshold, epoch = fit(model, data, args.epochs)
        test = data.test_mask.numpy()
        report['models'][name] = {'epochs': epoch, 'threshold': threshold,
                                  'test_metrics': _metrics(data.y.numpy()[test], scores[test], threshold)}
        torch.save(model.state_dict(), output / (name + '.pt'))
        print(name, json.dumps(report['models'][name]))
    (output / 'metrics.json').write_text(json.dumps(report, indent=2) + '\n')


if __name__ == '__main__':
    main()
