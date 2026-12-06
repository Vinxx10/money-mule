"""Thresholds for explainable structural pattern checks."""

from dataclasses import dataclass


@dataclass(frozen=True)
class DetectionRules:
    fan_in_min_unique_senders: int = 6
    fan_out_min_unique_receivers: int = 6
    rapid_chain_min_hops: int = 3
    rapid_chain_window_minutes: int = 60
    circular_max_length: int = 6
    circular_window_minutes: int = 24 * 60
    pass_through_min_percentage: float = 0.8
    pass_through_window_minutes: int = 60

    def __post_init__(self) -> None:
        integer_limits = (
            self.fan_in_min_unique_senders,
            self.fan_out_min_unique_receivers,
            self.rapid_chain_min_hops,
            self.rapid_chain_window_minutes,
            self.circular_max_length,
            self.circular_window_minutes,
            self.pass_through_window_minutes,
        )
        if any(value < 1 for value in integer_limits):
            raise ValueError("count, cycle, and time-window thresholds must be positive")
        if not 0 < self.pass_through_min_percentage <= 1:
            raise ValueError("pass_through_min_percentage must be in (0, 1]")
