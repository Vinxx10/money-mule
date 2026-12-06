"""Configurable rule-based structural pattern checks."""

from .detector import detect_patterns
from .rules import DetectionRules

__all__ = ["DetectionRules", "detect_patterns"]
