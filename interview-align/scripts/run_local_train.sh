#!/usr/bin/env bash
# Copyright 2025 the LlamaFactory team.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

# 在本机 GPU 上跑完整 LoRA SFT，再接 LoRA DPO。
# 从 LlamaFactory 仓库根目录执行：bash interview-align/scripts/run_local_train.sh

set -euo pipefail

ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
cd "$ROOT"

if ! command -v nvidia-smi >/dev/null 2>&1 || ! nvidia-smi >/dev/null 2>&1; then
  echo "未检测到可用 GPU。请在本机 2x A5000 上运行此脚本。" >&2
  exit 1
fi

if ! command -v llamafactory-cli >/dev/null 2>&1; then
  echo "未找到 llamafactory-cli。请先在仓库根目录执行: pip install -e ." >&2
  exit 1
fi

export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0,1}"
export WANDB_DISABLED="${WANDB_DISABLED:-true}"

echo "repo: $ROOT"
echo "CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES"
nvidia-smi -L

echo "=== SFT ==="
llamafactory-cli train interview-align/configs/qwen3_0p6b_lora_sft.yaml

echo "=== DPO ==="
llamafactory-cli train interview-align/configs/qwen3_0p6b_lora_dpo.yaml

echo "训练完成。SFT: saves/qwen3-0.6b/lora/sft"
echo "训练完成。DPO: saves/qwen3-0.6b/lora/dpo"
