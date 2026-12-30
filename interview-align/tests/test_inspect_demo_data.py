from pathlib import Path
import json
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from inspect_demo_data import assert_dpo_registered, summarize_alpaca, summarize_dpo

DATA = Path(__file__).resolve().parents[2] / "data"


def test_alpaca_zh_demo_has_required_fields():
    summary = summarize_alpaca(DATA / "alpaca_zh_demo.json")
    assert summary["count"] > 0
    assert summary["missing_instruction"] == 0
    assert summary["missing_output"] == 0


def test_dpo_zh_demo_has_preference_pairs():
    summary = summarize_dpo(DATA / "dpo_zh_demo.json")
    assert summary["count"] > 0
    assert summary["missing_chosen"] == 0
    assert summary["missing_rejected"] == 0
    assert summary["identical_pairs"] == 0


def test_dpo_zh_demo_is_registered_as_ranking():
    assert_dpo_registered(DATA / "dataset_info.json")
    info = json.loads((DATA / "dataset_info.json").read_text())
    assert info["dpo_zh_demo"]["ranking"] is True