from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from split_demo_data import split_records


def test_split_is_deterministic_and_disjoint():
    rows = [{"id": i} for i in range(20)]
    train_a, val_a, test_a = split_records(rows, seed=42, test_size=4, val_size=4)
    train_b, val_b, test_b = split_records(rows, seed=42, test_size=4, val_size=4)
    assert train_a == train_b and val_a == val_b and test_a == test_b
    ids = [row["id"] for row in train_a + val_a + test_a]
    assert sorted(ids) == list(range(20))
    assert len(test_a) == 4
    assert len(val_a) == 4