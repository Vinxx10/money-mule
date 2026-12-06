"""Run all configured structural checks and attach a common finding envelope."""

from __future__ import annotations

import hashlib
import json

import networkx as nx

from .patterns import (
    detect_circular_transfers,
    detect_fan_in,
    detect_fan_out,
    detect_rapid_chains,
    detect_rapid_pass_through,
)
from .rules import DetectionRules


def detect_patterns(graph: nx.MultiDiGraph, rules: DetectionRules | None = None) -> list[dict]:
    rules = rules or DetectionRules()
    raw_findings = []
    for detector in (detect_fan_in, detect_fan_out, detect_rapid_chains, detect_circular_transfers, detect_rapid_pass_through):
        raw_findings.extend(detector(graph, rules))
    findings = []
    for finding in raw_findings:
        identity = json.dumps([finding["pattern_name"], finding["accounts"], finding["transaction_ids"]], sort_keys=True, default=str)
        finding["finding_id"] = "F-" + hashlib.sha1(identity.encode("utf-8")).hexdigest()[:12].upper()
        finding["rule"] = finding["pattern_name"]
        finding["disclaimer"] = "Synthetic rule-based indicator for investigation; not proof of financial crime."
        findings.append(finding)
    return findings
