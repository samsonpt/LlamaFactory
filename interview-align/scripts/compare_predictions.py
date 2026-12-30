#!/usr/bin/env python3
import argparse
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
WORKSPACE_ROOT = PROJECT_ROOT.parent

DEFAULT_PREDICT_DIRS = {
    "baseline": WORKSPACE_ROOT / "saves/qwen3-0.6b/predict/baseline",
    "sft": WORKSPACE_ROOT / "saves/qwen3-0.6b/predict/sft",
    "dpo": WORKSPACE_ROOT / "saves/qwen3-0.6b/predict/dpo",
}


def score_row(pred: str, ref: str) -> dict:
    pred_norm = pred.strip()
    ref_norm = ref.strip()
    return {
        "exact_match": pred_norm == ref_norm,
        "pred_len": len(pred_norm),
        "ref_len": len(ref_norm),
    }


def _prediction_file(dir_path: Path) -> Path:
    return dir_path / "generated_predictions.jsonl"


def load_predictions(path: Path) -> list[str]:
    if not path.is_file():
        raise FileNotFoundError(path)
    preds: list[str] = []
    for line_no, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        if not line.strip():
            continue
        record = json.loads(line)
        if "predict" not in record:
            raise ValueError(f"{path}:{line_no} 缺少 predict 字段")
        preds.append(str(record["predict"]))
    return preds


def load_prompts(path: Path) -> list[dict]:
    rows = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(rows, list):
        raise ValueError(f"{path} 必须是 JSON 数组")
    return rows


def _escape_cell(text: str) -> str:
    return text.replace("|", "\\|").replace("\n", " ").strip()


def build_comparison_table(
    prompts: list[dict],
    baseline: list[str],
    sft: list[str],
    dpo: list[str],
) -> str:
    if not (len(prompts) == len(baseline) == len(sft) == len(dpo)):
        raise ValueError(
            "行数不一致: "
            f"prompts={len(prompts)}, baseline={len(baseline)}, "
            f"sft={len(sft)}, dpo={len(dpo)}"
        )
    lines = ["| id | baseline | sft | dpo | reference |", "| --- | --- | --- | --- | --- |"]
    for row, b, s, d in zip(prompts, baseline, sft, dpo):
        ref = str(row.get("reference", ""))
        lines.append(
            "| "
            + " | ".join(
                _escape_cell(str(part))
                for part in (row.get("id", ""), b, s, d, ref)
            )
            + " |"
        )
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="对比 baseline / SFT / DPO 在冻结提示集上的生成结果")
    parser.add_argument(
        "--prompts",
        type=Path,
        default=PROJECT_ROOT / "eval/prompts.json",
        help="冻结评估提示 JSON",
    )
    parser.add_argument("--baseline", type=Path, default=DEFAULT_PREDICT_DIRS["baseline"])
    parser.add_argument("--sft", type=Path, default=DEFAULT_PREDICT_DIRS["sft"])
    parser.add_argument("--dpo", type=Path, default=DEFAULT_PREDICT_DIRS["dpo"])
    parser.add_argument(
        "--output",
        type=Path,
        default=PROJECT_ROOT / "eval/alpaca_comparison.md",
        help="输出的 Markdown 对比表路径",
    )
    args = parser.parse_args(argv)

    predict_sources = (
        ("baseline", _prediction_file(args.baseline)),
        ("sft", _prediction_file(args.sft)),
        ("dpo", _prediction_file(args.dpo)),
    )
    for label, path in predict_sources:
        if not path.is_file():
            print(f"错误: 缺少 {label} 预测文件: {path}", file=sys.stderr)
            print("请先运行对应的 predict 配置生成 generated_predictions.jsonl。", file=sys.stderr)
            raise SystemExit(1)

    if not args.prompts.is_file():
        print(f"错误: 缺少评估提示文件: {args.prompts}", file=sys.stderr)
        print("请先运行 scripts/build_eval_prompts.py 生成 prompts.json。", file=sys.stderr)
        raise SystemExit(1)

    prompts = load_prompts(args.prompts)
    baseline_preds = load_predictions(predict_sources[0][1])
    sft_preds = load_predictions(predict_sources[1][1])
    dpo_preds = load_predictions(predict_sources[2][1])

    table = build_comparison_table(prompts, baseline_preds, sft_preds, dpo_preds)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(table, encoding="utf-8")
    print(f"wrote {args.output} ({len(prompts)} rows)")


if __name__ == "__main__":
    main()