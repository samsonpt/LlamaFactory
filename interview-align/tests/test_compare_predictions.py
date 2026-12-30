from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from compare_predictions import score_row


def test_exact_match_true_when_prediction_equals_reference():
    result = score_row("细胞是基本单位", "细胞是基本单位")
    assert result["exact_match"] is True


def test_exact_match_false_when_prediction_differs():
    result = score_row("不知道", "细胞是基本单位")
    assert result["exact_match"] is False