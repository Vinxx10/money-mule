from dataclasses import dataclass


@dataclass(frozen=True)
class GeneratorConfig:
    num_accounts: int = 50
    num_normal_transactions: int = 250
    num_suspicious_scenarios: int = 8
    seed: int = 42

    def __post_init__(self) -> None:
        if self.num_accounts < 8:
            raise ValueError("num_accounts must be at least 8")
        if self.num_normal_transactions < 0 or self.num_suspicious_scenarios < 0:
            raise ValueError("transaction and scenario counts cannot be negative")
