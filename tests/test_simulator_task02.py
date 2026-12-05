from simulator.config import GeneratorConfig
from simulator.generator import generate_dataset
from simulator.validation import validate_datasets


def test_task02_reproducibility_and_schema():
    a, t = generate_dataset(GeneratorConfig(20, 20, 4, 5))
    b, u = generate_dataset(GeneratorConfig(20, 20, 4, 5))
    assert a.equals(b) and t.equals(u)
    validate_datasets(a, t)
    assert set(t.pattern_type) >= {"normal", "rapid_chain", "fan_in", "fan_out", "circular"}
