#!/usr/bin/env python3
import json
import random
from pathlib import Path


def split_records(rows: list, seed: int, test_size: int, val_size: int):
    if test_size + val_size >= len(rows):
        raise ValueError("test_size + val_size must be smaller than dataset size")
    items = list(rows)
    rng = random.Random(seed)
    rng.shuffle(items)
    test = items[:test_size]
    val = items[test_size : test_size + val_size]
    train = items[test_size + val_size :]
    return train, val, test


def _dump(path: Path, rows: list) -> None:
    path.write_text(json.dumps(rows, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def main() -> None:
    repo_root = Path(__file__).resolve().parents[2]
    src = repo_root / "data"
    dst = repo_root / "interview-align" / "data"
    dst.mkdir(parents=True, exist_ok=True)

    alpaca = json.loads((src / "alpaca_zh_demo.json").read_text(encoding="utf-8"))
    dpo = json.loads((src / "dpo_zh_demo.json").read_text(encoding="utf-8"))

    alpaca_test_size = min(80, max(50, len(alpaca) // 10))
    dpo_test_size = min(80, max(30, len(dpo) // 10))

    for name, rows, test_size in (
        ("alpaca_zh", alpaca, alpaca_test_size),
        ("dpo_zh", dpo, dpo_test_size),
    ):
        val_size = max(1, len(rows) // 10)
        train, val, test = split_records(rows, seed=42, test_size=test_size, val_size=val_size)
        _dump(dst / f"{name}_train.json", train)
        _dump(dst / f"{name}_val.json", val)
        _dump(dst / f"{name}_test.json", test)
        print(name, {"train": len(train), "val": len(val), "test": len(test)})


if __name__ == "__main__":
    main()