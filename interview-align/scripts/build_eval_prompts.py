#!/usr/bin/env python3
import json
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC = PROJECT_ROOT / "data/alpaca_zh_test.json"
OUT = PROJECT_ROOT / "eval/prompts.json"
MAX_ROWS = 80


def freeze_prompts(rows: list[dict], limit: int = MAX_ROWS) -> list[dict]:
    frozen: list[dict] = []
    for idx, row in enumerate(rows[:limit]):
        frozen.append(
            {
                "id": f"alpaca_zh_test_{idx:03d}",
                "instruction": row.get("instruction", ""),
                "input": row.get("input", ""),
                "reference": row.get("output", ""),
            }
        )
    return frozen


def main() -> None:
    rows = json.loads(SRC.read_text(encoding="utf-8"))
    if not isinstance(rows, list):
        raise ValueError(f"{SRC} 必须是 JSON 数组")
    prompts = freeze_prompts(rows, limit=min(MAX_ROWS, len(rows)))
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(prompts, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"wrote {OUT} ({len(prompts)} rows)")


if __name__ == "__main__":
    main()