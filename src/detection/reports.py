"""Human-readable and machine-readable detection report writers."""

from __future__ import annotations

import csv
import json
from pathlib import Path


def terminal_summary(findings: list[dict]) -> str:
    counts: dict[str, int] = {}
    for finding in findings:
        counts[finding["pattern_name"]] = counts.get(finding["pattern_name"], 0) + 1
    lines = ["Rule-based pattern review", f"Findings: {len(findings)}"]
    lines.extend(f"  {name}: {count}" for name, count in sorted(counts.items()))
    lines.append("Indicators support investigation and are not proof of criminal activity.")
    return "\n".join(lines)


def write_json_report(findings: list[dict], path: str | Path) -> None:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps({"findings": findings, "disclaimer": "Synthetic indicators only; not proof of financial crime."}, indent=2, default=str) + "\n", encoding="utf-8")


def write_csv_report(findings: list[dict], path: str | Path) -> None:
    columns = ["finding_id", "pattern_name", "rule", "accounts", "transaction_ids", "reason", "timestamps", "thresholds"]
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns)
        writer.writeheader()
        for finding in findings:
            writer.writerow({key: json.dumps(finding.get(key), default=str) if key in {"accounts", "transaction_ids", "timestamps", "thresholds"} else finding.get(key, "") for key in columns})
