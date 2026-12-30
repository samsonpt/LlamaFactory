#!/usr/bin/env python3
"""Inspect one SFT sample: chat template, prompt mask, label counts.

面试要点（SFT vs 预训练）
- 预训练：整段 next-token CE，每个位置都进 loss。
- SFT：同样是 causal LM + CrossEntropy，但 labels 在 prompt 上设为 IGNORE_INDEX=-100，
  于是 CE 的 ignore_index 把用户侧丢掉，只对 assistant 回答算平均 NLL。
- 本脚本只用本地 tokenizer 把这条 mask 做出来并打印数量；真正的标量 SFT loss
  还要一次 model forward（见 inspect_dpo_loss.py 里同样的 shift + gather）。
"""

from __future__ import annotations

import argparse
import sys

from transformers import AutoTokenizer

# LlamaFactory extras.constants.IGNORE_INDEX，也是 nn.CrossEntropyLoss 的默认 ignore_index。
IGNORE_INDEX = -100
DEFAULT_MODEL = "Qwen/Qwen3-0.6B"

# 固定中文样本：短、单轮，方便口头过一遍 token。
USER_CONTENT = "用一句话解释什么是监督学习。"
ASSISTANT_CONTENT = "监督学习是用带标签的数据训练模型，让它学会从输入预测正确输出。"


def die_missing_model(model_name: str, exc: BaseException) -> None:
    """无本地权重时禁止 from_pretrained 去下载：打印模型名并以非 0 退出。"""
    print(model_name)
    print(f"本地未找到模型，请先下载: {model_name}", file=sys.stderr)
    print(f"{type(exc).__name__}: {exc}", file=sys.stderr)
    sys.exit(1)


def load_tokenizer_local(model_name: str):
    try:
        return AutoTokenizer.from_pretrained(
            model_name,
            local_files_only=True,
            trust_remote_code=True,
        )
    except Exception as exc:
        die_missing_model(model_name, exc)


def apply_chat_ids(tokenizer, messages: list[dict[str, str]], *, add_generation_prompt: bool) -> list[int]:
    """Qwen3 默认会插入 thinking；面试对照里关掉，让 assistant 内容紧跟 generation prompt。"""
    kwargs = {
        "tokenize": True,
        "add_generation_prompt": add_generation_prompt,
        "enable_thinking": False,
    }
    try:
        ids = tokenizer.apply_chat_template(messages, **kwargs)
    except TypeError:
        kwargs.pop("enable_thinking")
        ids = tokenizer.apply_chat_template(messages, **kwargs)
    # 新版 transformers 在 tokenize=True 时返回 BatchEncoding，而不是 list[int]。
    if hasattr(ids, "keys") and "input_ids" in ids:
        ids = ids["input_ids"]
    if hasattr(ids, "tolist"):
        ids = ids.tolist()
    if ids and isinstance(ids[0], list):
        ids = ids[0]
    return list(ids)


def mask_prompt_labels(full_ids: list[int], prompt_ids: list[int]) -> list[int]:
    """复制 input_ids 为 labels，把 assistant 开始之前的位置设为 -100。

    做法：单独对「只含 user + generation prompt」再 apply 一次，得到 prompt 前缀长度。
    这就是 LlamaFactory SupervisedDatasetProcessor 里 source_label = [IGNORE_INDEX] * source_len。
    """
    labels = list(full_ids)
    prompt_len = len(prompt_ids)
    if full_ids[:prompt_len] != prompt_ids:
        raise RuntimeError(
            "prompt 前缀与完整序列不一致，无法安全 mask。"
            f" prompt_len={prompt_len} full_len={len(full_ids)}"
        )
    for i in range(prompt_len):
        labels[i] = IGNORE_INDEX
    return labels


def fragment(tokenizer, ids: list[int], limit: int = 12) -> str:
    head = ids[:limit]
    text = tokenizer.decode(head, skip_special_tokens=False)
    extra = "..." if len(ids) > limit else ""
    return f"{head}{extra} -> {text!r}{extra}"


def main() -> None:
    parser = argparse.ArgumentParser(description="Print SFT prompt-mask stats for one Chinese sample.")
    parser.add_argument("--model", default=DEFAULT_MODEL, help="本地 Hugging Face 模型名或路径")
    args = parser.parse_args()

    tokenizer = load_tokenizer_local(args.model)

    messages = [
        {"role": "user", "content": USER_CONTENT},
        {"role": "assistant", "content": ASSISTANT_CONTENT},
    ]
    # 完整样本 = 用户 + 已写好的助手回答（训练时看到的 input_ids）。
    full_ids = apply_chat_ids(tokenizer, messages, add_generation_prompt=False)
    # 只到 assistant 即将开始：这段对应「提问」，loss 必须 mask 掉。
    prompt_ids = apply_chat_ids(tokenizer, messages[:1], add_generation_prompt=True)
    labels = mask_prompt_labels(full_ids, prompt_ids)

    input_length = len(full_ids)
    masked_count = sum(1 for token in labels if token == IGNORE_INDEX)
    unmasked_count = input_length - masked_count

    # SFT loss（口头公式，本脚本不算 forward）:
    #   shift_logits = logits[:, :-1], shift_labels = labels[:, 1:]
    #   L = CrossEntropy(shift_logits, shift_labels, ignore_index=-100)
    # 因此 masked_count 越大，对 loss 有贡献的回答 token 越少。
    print(f"model: {args.model}")
    print(f"input length: {input_length}")
    print(f"masked count: {masked_count}")
    print(f"unmasked count: {unmasked_count}")
    print(f"prompt token fragment: {fragment(tokenizer, prompt_ids)}")
    answer_ids = full_ids[len(prompt_ids) :]
    print(f"answer token fragment: {fragment(tokenizer, answer_ids)}")
    print(
        "SFT loss: CrossEntropy on unmasked (labels != -100) answer tokens; "
        "prompt positions use IGNORE_INDEX=-100 and do not enter the mean NLL."
    )


if __name__ == "__main__":
    main()
