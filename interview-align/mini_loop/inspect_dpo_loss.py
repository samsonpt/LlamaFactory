#!/usr/bin/env python3
"""Inspect one DPO pair: answer-side mean logprobs and the Bradley-Terry loss.

面试要点（DPO vs SFT / RLHF）
- SFT：模仿一条「正确」回答，CE 只看 chosen。
- DPO：同一 prompt 上比较 chosen / rejected，用参考模型 π_ref 做 implicit reward：
      r̂(x,y) = β (log π(y|x) - log π_ref(y|x))
  再套 Bradley-Terry：
      L = -log σ( r̂_chosen - r̂_rejected )
    即
      L = -logsigmoid(β * ((π_c - ref_c) - (π_r - ref_r)))
- 本脚本对回答侧 token 取「平均」logprob（长度归一化）。LlamaFactory 默认 DPO
  用的是 logprob「求和」（IPO/SimPO 才除以长度）；面试时可以说清这个差别。
- 迷你循环里 policy 与 reference 先指向同一本地 checkpoint。此时 Δ=0，
  L = -logsigmoid(0) = log(2) ≈ 0.693。正式训练里 π_ref 冻结，只更新 policy。
"""

from __future__ import annotations

import argparse
import sys

import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

IGNORE_INDEX = -100
DEFAULT_MODEL = "Qwen/Qwen3-0.6B"
BETA = 0.1

PROMPT = "用一句话解释什么是监督学习。"
CHOSEN = "监督学习是用带标签的数据训练模型，让它学会从输入预测正确输出。"
REJECTED = "监督学习就是随便猜答案，不需要任何数据。"


def die_missing_model(model_name: str, exc: BaseException) -> None:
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


def load_model_local(model_name: str, device: torch.device) -> torch.nn.Module:
    try:
        model = AutoModelForCausalLM.from_pretrained(
            model_name,
            local_files_only=True,
            trust_remote_code=True,
            torch_dtype=torch.float32,
        )
    except Exception as exc:
        die_missing_model(model_name, exc)
    model.to(device)
    model.eval()
    return model


def apply_chat_ids(tokenizer, messages: list[dict[str, str]], *, add_generation_prompt: bool) -> list[int]:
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


def encode_pair(tokenizer, prompt: str, answer: str) -> tuple[torch.Tensor, torch.Tensor]:
    """返回 (input_ids, labels)；labels 在 assistant 之前为 -100。"""
    messages = [
        {"role": "user", "content": prompt},
        {"role": "assistant", "content": answer},
    ]
    full_ids = apply_chat_ids(tokenizer, messages, add_generation_prompt=False)
    prompt_ids = apply_chat_ids(tokenizer, messages[:1], add_generation_prompt=True)
    if full_ids[: len(prompt_ids)] != prompt_ids:
        raise RuntimeError("prompt 前缀与完整序列不一致，无法安全 mask。")
    labels = list(full_ids)
    for i in range(len(prompt_ids)):
        labels[i] = IGNORE_INDEX
    input_ids = torch.tensor(full_ids, dtype=torch.long).unsqueeze(0)
    labels_t = torch.tensor(labels, dtype=torch.long).unsqueeze(0)
    return input_ids, labels_t


def answer_mean_logprob(model: torch.nn.Module, input_ids: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
    """回答侧平均 log π(y|x)。

    Causal LM 的第 t 个 logit 预测的是第 t+1 个 token，所以要对齐：
      logits[:, :-1]  vs  labels[:, 1:]
    再在 vocab 维 log_softmax 后 gather 金标 token，只对 labels != -100 求平均。
    """
    input_ids = input_ids.to(next(model.parameters()).device)
    labels = labels.to(input_ids.device)
    with torch.inference_mode():
        logits = model(input_ids=input_ids).logits
    shift_logits = logits[:, :-1, :].float()
    shift_labels = labels[:, 1:]
    log_probs = F.log_softmax(shift_logits, dim=-1)
    safe_labels = shift_labels.clamp(min=0)
    token_logps = log_probs.gather(-1, safe_labels.unsqueeze(-1)).squeeze(-1)
    mask = shift_labels != IGNORE_INDEX
    valid = mask.sum()
    if int(valid.item()) == 0:
        raise RuntimeError("回答侧没有可计 logprob 的 token（labels 全为 -100）。")
    return (token_logps * mask).sum() / valid


def dpo_loss(
    pi_c: torch.Tensor,
    pi_r: torch.Tensor,
    ref_c: torch.Tensor,
    ref_r: torch.Tensor,
    beta: float,
) -> torch.Tensor:
    # implicit reward 差：β [(logπ_c - logπ_ref_c) - (logπ_r - logπ_ref_r)]
    logits = beta * ((pi_c - ref_c) - (pi_r - ref_r))
    return -F.logsigmoid(logits)


def main() -> None:
    parser = argparse.ArgumentParser(description="Print DPO answer-side logprobs and loss for one pair.")
    parser.add_argument("--model", default=DEFAULT_MODEL, help="本地 Hugging Face 模型名或路径（policy=reference）")
    parser.add_argument("--beta", type=float, default=BETA)
    args = parser.parse_args()

    device = torch.device("cpu")
    tokenizer = load_tokenizer_local(args.model)
    # 同一 checkpoint 既当 policy 也当 reference：演示公式；有 SFT 权重后可把 policy 换成 adapter。
    policy = load_model_local(args.model, device)
    reference = policy

    chosen_ids, chosen_labels = encode_pair(tokenizer, PROMPT, CHOSEN)
    rejected_ids, rejected_labels = encode_pair(tokenizer, PROMPT, REJECTED)

    pi_c = answer_mean_logprob(policy, chosen_ids, chosen_labels)
    pi_r = answer_mean_logprob(policy, rejected_ids, rejected_labels)
    ref_c = answer_mean_logprob(reference, chosen_ids, chosen_labels)
    ref_r = answer_mean_logprob(reference, rejected_ids, rejected_labels)
    loss = dpo_loss(pi_c, pi_r, ref_c, ref_r, args.beta)

    print(f"model: {args.model}")
    print(f"beta: {args.beta}")
    print(f"pi_chosen: {pi_c.item():.6f}")
    print(f"pi_rejected: {pi_r.item():.6f}")
    print(f"ref_chosen: {ref_c.item():.6f}")
    print(f"ref_rejected: {ref_r.item():.6f}")
    print(f"dpo_loss: {loss.item():.6f}")
    print(
        "note: policy is the same local checkpoint as reference in this mini-loop; "
        "loss should be log(2)≈0.693 when (pi-ref) gaps are zero."
    )


if __name__ == "__main__":
    main()
