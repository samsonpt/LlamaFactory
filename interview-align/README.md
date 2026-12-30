# interview-align：SFT / DPO 面试对齐学习项目

面向大模型算法岗面试的端到端学习仓库子项目，叠在 [LlamaFactory](https://github.com/hiyouga/LlamaFactory) 之上：**不改** `src/llamafactory` 核心代码，用本目录的配置、脚本、报告和笔记串起数据 → SFT → DPO → 评估 → 导出，并配一条手写小循环对照原理。

- **基座**：`Qwen/Qwen3-0.6B`，模板 `qwen3_nothink`
- **第一阶段数据**：仅使用仓库自带公开演示集（`alpaca_zh_demo`、`identity`、`dpo_zh_demo`），不额外下载业务数据集
- **算力目标**：本机 **2× NVIDIA A5000（24GB）** 上完成 LoRA SFT 与 LoRA DPO
- **当前云主机**：已安装 LlamaFactory，**无 GPU**。完整 3 epoch 训练仍以本机 A5000 为准；若要在无 GPU 主机上快速跑通流程，改用 CPU 短跑（见下方命令）

详细设计见项目文档：`llm-sft-dpo-interview-project-design.md`（Agent Store）。

## 学习顺序（建议 1 → 8）

1. 读懂 demo 数据和 `dataset_info.json`
2. 跑通基线 chat
3. SFT 并解释 loss 与 mask
4. 做 SFT 前后对比
5. 在 SFT adapter 上做 DPO
6. 做偏好对比和失败分析
7. 合并导出
8. 用手写循环把第 3 到第 5 步的内部量打印出来

（第二阶段可换自建「中文学习助手」数据，重复同一评估协议。）

## 目录说明

| 目录 | 用途 |
| --- | --- |
| `configs/` | SFT / DPO / predict / chat / export 的 YAML（`qwen3_0p6b_*`） |
| `data/` | 切分后的数据与自定义 `dataset_info.json` 注册（不改仓库 `data/` 原始 demo） |
| `scripts/` | 数据检查、切分、对比评估 |
| `mini_loop/` | 手写 SFT / DPO 对照脚本，打印 token、mask、loss |
| `tests/` | 项目级轻量测试（如有） |
| `eval/` | 评估提示集与结果 |
| `reports/` | 实验记录；新实验可复制 `reports/TEMPLATE.md` |
| `notes/` | 面试讲稿，见 `notes/interview.md` |

## 本机训练与推理命令

先把分支拉到本机，再在 **LlamaFactory 仓库根目录**执行。

```bash
git fetch origin cursor/interview-align-sft-dpo-64d3
git checkout cursor/interview-align-sft-dpo-64d3
pip install -e .
pip install -r requirements/metrics.txt

# 本机 2x A5000：完整 SFT -> DPO
bash interview-align/scripts/run_local_train.sh

# 或分步执行
CUDA_VISIBLE_DEVICES=0,1 llamafactory-cli train interview-align/configs/qwen3_0p6b_lora_sft.yaml
CUDA_VISIBLE_DEVICES=0,1 llamafactory-cli train interview-align/configs/qwen3_0p6b_lora_dpo.yaml
llamafactory-cli train interview-align/configs/qwen3_0p6b_baseline_predict.yaml
llamafactory-cli train interview-align/configs/qwen3_0p6b_sft_predict.yaml
llamafactory-cli train interview-align/configs/qwen3_0p6b_dpo_predict.yaml
python interview-align/scripts/compare_predictions.py
llamafactory-cli chat interview-align/configs/qwen3_0p6b_lora_dpo_infer.yaml
llamafactory-cli export interview-align/configs/qwen3_0p6b_lora_dpo_export.yaml

# 无 GPU 时的 CPU 短跑：先确认流程，不替代完整 3 epoch
llamafactory-cli train interview-align/configs/qwen3_0p6b_lora_sft.yaml bf16=false max_steps=20 max_samples=64 cutoff_len=512
llamafactory-cli train interview-align/configs/qwen3_0p6b_lora_dpo.yaml bf16=false max_steps=10 max_samples=32 cutoff_len=512
```

## 两条学习线

1. **工程线**：用 LlamaFactory YAML 跑通 SFT、DPO、predict、chat、export；双卡默认在可见 GPU 上做数据并行。
2. **原理线**：在 `mini_loop/` 用小模型写短循环，打印单条样本的 token、label mask、SFT loss、DPO loss；正式指标仍以 0.6B 的 LlamaFactory 实验为准。