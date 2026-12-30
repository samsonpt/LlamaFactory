#!/usr/bin/env python3
import json
from pathlib import Path


def _load_list(path: Path) -> list:
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, list):
        raise ValueError(f"{path} must be a JSON list")
    return data


def summarize_alpaca(path: Path) -> dict:
    rows = _load_list(path)
    missing_instruction = sum(1 for row in rows if not str(row.get("instruction", "")).strip())
    missing_output = sum(1 for row in rows if not str(row.get("output", "")).strip())
    return {
        "count": len(rows),
        "missing_instruction": missing_instruction,
        "missing_output": missing_output,
    }


def summarize_dpo(path: Path) -> dict:
    rows = _load_list(path)
    missing_chosen = 0
    missing_rejected = 0
    identical_pairs = 0
    for row in rows:
        chosen = row.get("chosen", {})
        rejected = row.get("rejected", {})
        chosen_text = chosen.get("value", "") if isinstance(chosen, dict) else str(chosen)
        rejected_text = rejected.get("value", "") if isinstance(rejected, dict) else str(rejected)
        if not str(chosen_text).strip():
            missing_chosen += 1
        if not str(rejected_text).strip():
            missing_rejected += 1
        if str(chosen_text).strip() and str(chosen_text).strip() == str(rejected_text).strip():
            identical_pairs += 1
    return {
        "count": len(rows),
        "missing_chosen": missing_chosen,
        "missing_rejected": missing_rejected,
        "identical_pairs": identical_pairs,
    }


def assert_dpo_registered(dataset_info_path: Path) -> None:
    info = json.loads(dataset_info_path.read_text(encoding="utf-8"))
    entry = info["dpo_zh_demo"]
    if entry.get("ranking") is not True:
        raise AssertionError("dpo_zh_demo must set ranking: true")


def main() -> None:
    data = Path(__file__).resolve().parents[2] / "data"
    print("alpaca_zh_demo", summarize_alpaca(data / "alpaca_zh_demo.json"))
    print("dpo_zh_demo", summarize_dpo(data / "dpo_zh_demo.json"))
    assert_dpo_registered(data / "dataset_info.json")
    identity = _load_list(data / "identity.json")
    print("identity", {"count": len(identity)})


if __name__ == "__main__":
    main()