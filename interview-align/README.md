# interview-align：SFT / DPO 面试对齐学习项目

面向大模型算法岗面试的端到端学习仓库子项目，叠在 [LlamaFactory](https://github.com/hiyouga/LlamaFactory) 之上：**不改** `src/llamafactory` 核心代码，用本目录的配置、脚本、报告和笔记串起数据 → SFT → DPO → 评估 → 导出，并配一条手写小循环对照原理。

- **基座**：`Qwen/Qwen3-4B-Instruct-2507`，模板 `qwen3_nothink`
- **第一阶段数据**：仅使用仓库自带公开演示集（`alpaca_zh_demo`、`identity`、`dpo_zh_demo`），不额外下载业务数据集
- **算力目标**：本机 **2× NVIDIA A5000（24GB）** 上完成 LoRA SFT 与 LoRA DPO
- **当前云主机**：已安装 LlamaFactory，**无 GPU**，只用于读代码、写配置与整理笔记，**不在这里训练**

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
| `configs/` | SFT / DPO / predict / chat / export 的 YAML（后续任务添加） |
| `data/` | 切分后的数据与自定义 `dataset_info.json` 注册（不改 `/workspace/data` 原始 demo） |
| `scripts/` | 数据检查、切分、对比评估 |
| `mini_loop/` | 手写 SFT / DPO 对照脚本，打印 token、mask、loss |
| `tests/` | 项目级轻量测试（如有） |
| `eval/` | 评估提示集与结果 |
| `reports/` | 实验记录；新实验可复制 `reports/TEMPLATE.md` |
| `notes/` | 面试讲稿，见 `notes/interview.md` |

## 本机训练与推理命令

在 **LlamaFactory 仓库根目录**（`/workspace`）执行。配置文件将在后续任务写入 `interview-align/configs/`。

```bash
CUDA_VISIBLE_DEVICES=0,1 llamafactory-cli train interview-align/configs/qwen3_4b_lora_sft.yaml
CUDA_VISIBLE_DEVICES=0,1 llamafactory-cli train interview-align/configs/qwen3_4b_lora_dpo.yaml
llamafactory-cli chat interview-align/configs/qwen3_4b_lora_dpo_infer.yaml
llamafactory-cli export interview-align/configs/qwen3_4b_lora_dpo_export.yaml
```

## 两条学习线

1. **工程线**：用 LlamaFactory YAML 跑通 SFT、DPO、predict、chat、export；双卡默认在可见 GPU 上做数据并行。
2. **原理线**：在 `mini_loop/` 用小模型写短循环，打印单条样本的 token、label mask、SFT loss、DPO loss；正式指标仍以 4B 的 LlamaFactory 实验为准。