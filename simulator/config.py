from dataclasses import dataclass


@dataclass(frozen=True)
class GeneratorConfig:
    num_accounts: int = 50
    num_normal_transactions: int = 250
    num_suspicious_scenarios: int = 8
    seed: int = 42
    num_normal_lookalike_scenarios: int = 0
    scenario_start_day: int = 25
    suspicious_interval_minutes: int = 3

    def __post_init__(self) -> None:
        if self.num_accounts < 8:
            raise ValueError("num_accounts must be at least 8")
        if self.num_normal_transactions < 0 or self.num_suspicious_scenarios < 0 or self.num_normal_lookalike_scenarios < 0:
            raise ValueError("transaction and scenario counts cannot be negative")
        if not 0 <= self.scenario_start_day < 30:
            raise ValueError("scenario_start_day must be between 0 and 29")
        if self.suspicious_interval_minutes <= 0:
            raise ValueError("suspicious_interval_minutes must be positive")
