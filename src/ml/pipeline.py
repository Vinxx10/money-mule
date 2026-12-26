"""Grouped evaluation, model training, threshold selection, and scoring."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import json

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, average_precision_score, confusion_matrix,
                             f1_score, precision_score, recall_score, roc_curve)
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, IsolationForest

from .features import FEATURE_COLUMNS


MODEL_TYPES = {
    "logistic_regression": LogisticRegression(max_iter=1500, class_weight="balanced"),
    "decision_tree": DecisionTreeClassifier(max_depth=5, min_samples_leaf=2, class_weight="balanced"),
    "random_forest": RandomForestClassifier(n_estimators=150, max_depth=8, min_samples_leaf=2, class_weight="balanced_subsample", n_jobs=1),
}


def account_labels(accounts: pd.DataFrame, transactions: pd.DataFrame) -> pd.DataFrame:
    """Mark an account positive if it participates in any planted labeled scenario."""
    tx = transactions.copy()
    for old, new in (("sender_account", "sender_id"), ("receiver_account", "receiver_id")):
        if old in tx and new not in tx:
            tx = tx.rename(columns={old: new})
    if "is_suspicious" not in tx:
        raise ValueError("transactions require is_suspicious ground-truth labels")
    labels = set(tx.loc[pd.to_numeric(tx.is_suspicious, errors="coerce").eq(1), "sender_id"].astype(str))
    labels.update(tx.loc[pd.to_numeric(tx.is_suspicious, errors="coerce").eq(1), "receiver_id"].astype(str))
    return pd.DataFrame({"account_id": accounts.account_id.astype(str), "target": accounts.account_id.astype(str).isin(labels).astype(int)})


def select_temporal_cutoff(transactions: pd.DataFrame, *, train_fraction: float = 0.7) -> pd.Timestamp:
    """Choose a chronological observation boundary from transaction timestamps."""
    if not 0 < train_fraction < 1:
        raise ValueError("train_fraction must be between 0 and 1")
    timestamps = pd.to_datetime(transactions["timestamp"], errors="coerce", utc=True).dropna().sort_values()
    if len(timestamps) < 2:
        raise ValueError("at least two valid timestamps are required for temporal evaluation")
    index = min(len(timestamps) - 2, max(0, int(len(timestamps) * train_fraction) - 1))
    return timestamps.iloc[index]


def future_account_labels(accounts: pd.DataFrame, transactions: pd.DataFrame, cutoff: pd.Timestamp) -> pd.DataFrame:
    """Label accounts using suspicious events strictly after the feature cutoff."""
    tx = transactions.copy()
    for old, new in (("sender_account", "sender_id"), ("receiver_account", "receiver_id")):
        if old in tx and new not in tx:
            tx = tx.rename(columns={old: new})
    tx["timestamp"] = pd.to_datetime(tx["timestamp"], errors="coerce", utc=True, format="ISO8601")
    future = tx.loc[tx.timestamp.gt(cutoff) & pd.to_numeric(tx.is_suspicious, errors="coerce").eq(1)]
    positive = set(future.sender_id.astype(str)) | set(future.receiver_id.astype(str))
    return pd.DataFrame({"account_id": accounts.account_id.astype(str), "target": accounts.account_id.astype(str).isin(positive).astype(int)})


def observed_account_labels(accounts: pd.DataFrame, transactions: pd.DataFrame, cutoff: pd.Timestamp) -> pd.DataFrame:
    """Label accounts involved in suspicious transfers observed by the action time."""
    tx = transactions.copy()
    for old, new in (("sender_account", "sender_id"), ("receiver_account", "receiver_id")):
        if old in tx and new not in tx:
            tx = tx.rename(columns={old: new})
    if not {"timestamp", "is_suspicious", "sender_id", "receiver_id"}.issubset(tx.columns):
        raise ValueError("transactions require timestamp, is_suspicious, sender_id, and receiver_id")
    tx["timestamp"] = pd.to_datetime(tx["timestamp"], errors="coerce", utc=True, format="ISO8601")
    observed = tx.loc[tx.timestamp.le(pd.to_datetime(cutoff, utc=True)) & pd.to_numeric(tx.is_suspicious, errors="coerce").eq(1)]
    involved = set(observed.sender_id.astype(str)) | set(observed.receiver_id.astype(str))
    return pd.DataFrame({"account_id": accounts.account_id.astype(str), "target": accounts.account_id.astype(str).isin(involved).astype(int)})


def select_detection_cutoff(transactions: pd.DataFrame, *, delay_minutes: int = 6) -> pd.Timestamp:
    """Select an action time a fixed number of minutes after the first planted event."""
    if delay_minutes < 0:
        raise ValueError("detection delay must be non-negative")
    if "is_suspicious" not in transactions or "timestamp" not in transactions:
        raise ValueError("transactions require timestamp and is_suspicious columns")
    timestamps = pd.to_datetime(transactions.timestamp, errors="coerce", utc=True, format="ISO8601")
    suspicious = timestamps.loc[pd.to_numeric(transactions.is_suspicious, errors="coerce").eq(1)].dropna()
    if suspicious.empty:
        raise ValueError("no valid suspicious transaction timestamps are available")
    return suspicious.min() + pd.Timedelta(minutes=delay_minutes)


def scenario_groups(accounts: pd.DataFrame, transactions: pd.DataFrame, *, cutoff: pd.Timestamp | None = None) -> pd.Series:
    """Union accounts that occur in the same scenario, preventing cross-split scenario leakage."""
    ids = accounts.account_id.astype(str).tolist()
    parent = {account: account for account in ids}

    def find(node):
        while parent[node] != node:
            parent[node] = parent[parent[node]]
            node = parent[node]
        return node

    def union(left, right):
        a, b = find(left), find(right)
        if a != b:
            parent[b] = a

    tx = transactions.copy()
    for old, new in (("sender_account", "sender_id"), ("receiver_account", "receiver_id")):
        if old in tx and new not in tx:
            tx = tx.rename(columns={old: new})
    if {"scenario_id", "sender_id", "receiver_id"}.issubset(tx.columns):
        grouping_column = "behavior_group_id" if "behavior_group_id" in tx.columns else "scenario_id"
        group_values = tx[grouping_column].fillna("").astype(str)
        if grouping_column == "scenario_id":
            group_values = group_values.where(group_values.ne(""), "")
        for _, group in tx.loc[group_values.ne("")].assign(_scenario_group=group_values[group_values.ne("")]).groupby("_scenario_group"):
            members = [a for a in set(group.sender_id.astype(str)) | set(group.receiver_id.astype(str)) if a in parent]
            for account in members[1:]:
                union(members[0], account)
    account_groups = {account: find(account) for account in ids}
    series = pd.Series(account_groups, name="group")
    strata = {group_id: "normal" for group_id in set(account_groups.values())}
    if {"is_suspicious", "pattern_type"}.issubset(tx.columns):
        suspicious_rows = tx.loc[pd.to_numeric(tx.is_suspicious, errors="coerce").eq(1)]
        if cutoff is not None:
            event_times = pd.to_datetime(suspicious_rows.timestamp, errors="coerce", utc=True, format="ISO8601")
            suspicious_rows = suspicious_rows.loc[event_times.gt(cutoff)]
        for row in suspicious_rows.itertuples(index=False):
            for account in (str(row.sender_id), str(row.receiver_id)):
                if account in account_groups:
                    strata[account_groups[account]] = f"suspicious:{row.pattern_type}"
    series.attrs["strata_by_group"] = strata
    return series


def grouped_split(features: pd.DataFrame, labels: pd.Series, groups: pd.Series, *, seed: int = 42) -> dict[str, np.ndarray]:
    """Make train/validation/test indices by whole scenario-connected groups."""
    indices = np.arange(len(features))
    group_values = groups.reindex(features.account_id.astype(str)).to_numpy()
    positive_groups = len(set(group_values[labels.to_numpy() == 1]))
    negative_groups = len(set(group_values[labels.to_numpy() == 0]))
    folds = min(5, positive_groups, negative_groups)
    if folds < 3:
        raise ValueError(
            "scenario-grouped three-way evaluation needs at least three independent "
            f"groups in each class; found {positive_groups} positive and {negative_groups} negative groups"
        )
    strata_map = groups.attrs.get("strata_by_group", {})
    strata_values = np.asarray([strata_map.get(group, "normal" if label == 0 else "suspicious:unspecified") for group, label in zip(group_values, labels)])
    strata_counts = pd.Series({stratum: len(set(group_values[strata_values == stratum])) for stratum in set(strata_values)})
    folds = min(folds, int(strata_counts.min()))
    if folds < 3:
        raise ValueError(f"pattern-stratified temporal split needs at least three independent groups per pattern/class; found {strata_counts.to_dict()}")
    outer = StratifiedGroupKFold(n_splits=folds, shuffle=True, random_state=seed)
    partitions = list(outer.split(indices, strata_values, group_values))
    train_val, test = partitions[0]
    inner_y, inner_groups = labels.iloc[train_val].reset_index(drop=True), group_values[train_val]
    inner_strata = strata_values[train_val]
    inner_counts = pd.Series({stratum: len(set(inner_groups[inner_strata == stratum])) for stratum in set(inner_strata)})
    inner_folds = min(4, int(inner_counts.min()))
    if inner_folds < 2:
        raise ValueError("remaining scenario groups cannot form train and validation sets with both classes")
    inner = StratifiedGroupKFold(n_splits=inner_folds, shuffle=True, random_state=seed + 1)
    train_local, val_local = next(inner.split(np.arange(len(train_val)), inner_strata, inner_groups))
    train, validation = train_val[train_local], train_val[val_local]
    for name, subset in (("train", train), ("validation", validation), ("test", test)):
        if len(set(labels.iloc[subset])) < 2:
            raise ValueError(f"{name} split contains only one class; add more independent labeled scenarios")
    return {"train": train, "validation": validation, "test": test}


def _make_pipeline(estimator, *, scale: bool, feature_columns: list[str] | None = None) -> Pipeline:
    steps = [("imputer", SimpleImputer(strategy="median"))]
    if scale:
        steps.append(("scale", StandardScaler()))
    prep = ColumnTransformer([("numeric", Pipeline(steps), feature_columns or FEATURE_COLUMNS)], remainder="drop")
    return Pipeline([("preprocess", prep), ("model", estimator)])


def _metrics(y_true, probability, threshold: float) -> dict:
    predicted = probability >= threshold
    tn, fp, fn, tp = confusion_matrix(y_true, predicted, labels=[0, 1]).ravel()
    return {"accuracy": float(accuracy_score(y_true, predicted)),
            "precision": float(precision_score(y_true, predicted, zero_division=0)),
            "recall": float(recall_score(y_true, predicted, zero_division=0)),
            "f1": float(f1_score(y_true, predicted, zero_division=0)),
            "false_positive_rate": float(fp / (fp + tn)) if fp + tn else 0.0,
            "false_negative_rate": float(fn / (fn + tp)) if fn + tp else 0.0,
            "average_precision": float(average_precision_score(y_true, probability)),
            "confusion_matrix": [[int(tn), int(fp)], [int(fn), int(tp)]]}


def _best_threshold(y_true, probability, *, max_false_positive_rate: float = 0.05) -> float:
    y_values = np.asarray(y_true, dtype=int)
    scores = np.asarray(probability, dtype=float)
    if not 0 <= max_false_positive_rate <= 1:
        raise ValueError("maximum false-positive rate must be between 0 and 1")
    false_positive, true_positive, thresholds = roc_curve(y_values, scores, drop_intermediate=False)
    # roc_curve starts with +inf (predict nobody). Replace it with a finite
    # value just above the largest score so reports remain portable JSON.
    thresholds[0] = np.nextafter(float(np.max(scores)), np.inf)
    feasible = np.flatnonzero(false_positive <= max_false_positive_rate)
    # Choose the highest validation recall under the requested FPR ceiling;
    # for ties prefer the higher threshold and therefore fewer alerts.
    best = max(feasible, key=lambda index: (true_positive[index], thresholds[index]))
    return float(thresholds[best])


def train_and_evaluate(features: pd.DataFrame, labels: pd.DataFrame, groups: pd.Series, *, seed: int = 42, threshold: float | None = None, max_false_positive_rate: float = 0.05, fpr_targets: tuple[float, ...] = (0.01, 0.05, 0.10), feature_columns: list[str] | None = None) -> dict:
    """Train three classifiers and evaluate once on identical held-out test rows."""
    if "target" not in labels:
        raise ValueError("labels must contain target")
    data = features.merge(labels[["account_id", "target"]], on="account_id", validate="one_to_one")
    columns = feature_columns or FEATURE_COLUMNS
    X, y = data[columns], data.target.astype(int)
    if set(y.unique()) != {0, 1}:
        raise ValueError("training data must contain both account classes")
    split = grouped_split(data, y.reset_index(drop=True), groups, seed=seed)
    models, scores, test_predictions = {}, {}, {}
    for name, estimator in MODEL_TYPES.items():
        model = _make_pipeline(estimator.__class__(**estimator.get_params()), scale=name == "logistic_regression", feature_columns=columns)
        model.set_params(model__random_state=seed) if "random_state" in model.named_steps["model"].get_params() else None
        model.fit(X.iloc[split["train"]], y.iloc[split["train"]])
        valid_prob = model.predict_proba(X.iloc[split["validation"]])[:, 1]
        chosen = float(threshold) if threshold is not None else _best_threshold(y.iloc[split["validation"]], valid_prob, max_false_positive_rate=max_false_positive_rate)
        test_prob = model.predict_proba(X.iloc[split["test"]])[:, 1]
        validation_thresholds = {
            str(target): _best_threshold(y.iloc[split["validation"]], valid_prob, max_false_positive_rate=target)
            for target in fpr_targets
        }
        models[name] = model
        scores[name] = {"threshold": chosen, "threshold_selection": "fixed" if threshold is not None else "max validation recall under FPR ceiling", "target_validation_fpr": max_false_positive_rate,
                        "validation_metrics": _metrics(y.iloc[split["validation"]], valid_prob, chosen),
                        "test_metrics": _metrics(y.iloc[split["test"]], test_prob, chosen),
                        "validation_threshold_sweep": {
                            target: {"threshold": tuned, "validation_metrics": _metrics(y.iloc[split["validation"]], valid_prob, tuned),
                                     "test_metrics": _metrics(y.iloc[split["test"]], test_prob, tuned)}
                            for target, tuned in validation_thresholds.items()
                        }}
        test_predictions[name] = pd.DataFrame({
            "account_id": data.iloc[split["test"]].account_id.astype(str).to_numpy(),
            "true_target": y.iloc[split["test"]].to_numpy(),
            "score": test_prob,
            "predicted_suspicious": (test_prob >= chosen).astype(int),
            "threshold": chosen,
            "model": name,
            "seed": seed,
        })
    return {"models": models, "scores": scores, "test_predictions": test_predictions, "split": split, "features": features, "labels": labels, "data": data}


def predict_accounts(model: Pipeline, feature_rows: pd.DataFrame, *, threshold: float = 0.5) -> pd.DataFrame:
    missing = set(FEATURE_COLUMNS) - set(feature_rows.columns)
    if missing:
        raise ValueError(f"feature rows missing columns: {sorted(missing)}")
    probability = model.predict_proba(feature_rows[FEATURE_COLUMNS])[:, 1]
    return pd.DataFrame({"account_id": feature_rows.account_id, "score": probability, "predicted_suspicious": (probability >= threshold).astype(int)})


def save_model(model: Pipeline, path: str | Path) -> None:
    """Persist trusted local model artifacts; never load artifacts from untrusted sources."""
    target = Path(path); target.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, target)


def load_model(path: str | Path) -> Pipeline:
    """Load a locally produced, trusted artifact. Pickle/joblib is executable."""
    return joblib.load(path)


def model_explanations(model: Pipeline) -> dict:
    estimator = model.named_steps["model"]
    columns = model.named_steps["preprocess"].transformers[0][2]
    if hasattr(estimator, "feature_importances_"):
        return dict(sorted(zip(columns, estimator.feature_importances_), key=lambda pair: -pair[1]))
    if hasattr(estimator, "coef_"):
        return dict(zip(columns, estimator.coef_[0].tolist()))
    return {}


def isolation_forest_scores(features: pd.DataFrame, *, seed: int = 42) -> np.ndarray:
    """Return anomaly scores (not probabilities); labels are not used for fit."""
    model = Pipeline([("imputer", SimpleImputer(strategy="median")), ("model", IsolationForest(contamination="auto", random_state=seed, n_jobs=-1))])
    return -model.fit(features[FEATURE_COLUMNS]).decision_function(features[FEATURE_COLUMNS])


def compare_rule_findings(findings: list[dict], predictions: pd.DataFrame, labels: pd.DataFrame, test_ids: set[str]) -> dict:
    rule_ids = {str(account) for finding in findings for account in finding.get("accounts", [])} & test_ids
    ml_ids = set(predictions.loc[predictions.predicted_suspicious.eq(1), "account_id"].astype(str)) & test_ids
    true_ids = set(labels.loc[labels.target.eq(1), "account_id"].astype(str)) & test_ids
    return {"both": sorted(rule_ids & ml_ids), "rules_only": sorted(rule_ids - ml_ids), "ml_only": sorted(ml_ids - rule_ids),
            "rule_precision": len(rule_ids & true_ids) / len(rule_ids) if rule_ids else 0.0,
            "ml_precision": len(ml_ids & true_ids) / len(ml_ids) if ml_ids else 0.0}
