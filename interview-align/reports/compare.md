# 实验报告：基线 / SFT / DPO 对比

只记录本机已经贴出的结果。没有出现的逐条全文、额外分数和未核对事项，这里不补写。

## 配置副本

- 基线 predict：`interview-align/configs/qwen3_0p6b_baseline_predict.yaml`
- SFT predict：`interview-align/configs/qwen3_0p6b_sft_predict.yaml`
- DPO predict：`interview-align/configs/qwen3_0p6b_dpo_predict.yaml`
- 合并模型复测：配置指向 `saves/qwen3_0p6b_dpo_merged`，`finetuning_type: full`
- 对比脚本：`interview-align/scripts/compare_predictions.py`
- 人工提示：`interview-align/eval/human_prompts.json`，30 条

本机实际覆盖：`model_name_or_path=J:\LlamaFactory-train\models\Qwen3-0.6B`，训练和 adapter predict 使用 `dataloader_num_workers=0`，`CUDA_VISIBLE_DEVICES=1`。

## 数据版本

- 冻结测试集：`alpaca_zh_test`，80 条
- 人工评估提示：30 条，覆盖事实问答、步骤说明、拒答、身份认知

## 自动指标

三份 adapter / 基线 predict，以及合并模型复测，都是 80 条样本。

| 系统 | BLEU-4 | ROUGE-1 | ROUGE-2 | ROUGE-L | runtime | 输出文件 |
| --- | --- | --- | --- | --- | --- | --- |
| 基线 | 4.9707 | 21.6732 | 6.3784 | 11.5405 | 0:38:05.32 | `saves/qwen3-0.6b/predict/baseline\generated_predictions.jsonl` |
| SFT | 15.1538 | 36.9559 | 15.9451 | 29.1193 | 0:12:17.95 | `saves/qwen3-0.6b/predict/sft\generated_predictions.jsonl` |
| DPO adapter | 13.4048 | 35.5184 | 13.5313 | 27.3378 | 0:08:33.28 | `saves/qwen3-0.6b/predict/dpo\generated_predictions.jsonl` |
| DPO 合并模型 | 13.4048 | 35.5184 | 13.5313 | 27.3378 | 0:08:35.60 | `saves/qwen3-0.6b/predict/dpo_merged\generated_predictions.jsonl` |

在 BLEU-4 / ROUGE-1/2/L 上，SFT 最高，DPO 略低，基线最低。合并模型这四项与 DPO adapter 完全相同。这些重叠指标只反映和参考答案的字面重合，不据此判断回答正确。合并预测与 adapter 预测的逐条文本比对还没有做。

## 对比表观察

`compare_predictions.py` 写出 `interview-align/eval/alpaca_comparison.md`，共 80 行。正文已贴出。从贴出内容可直接看到：

- 基线大量输出 `<think>`，SFT 和 DPO 基本不再输出
- 点积、1 到 5 求和、解方程、千克换克：三方都对
- 泰姬陵、青蛙眼睑、世界贸易中心遇袭日期、四国人口排序：三方都有明显事实错误

这里只记录上述观察，不把 80 行全文再抄一遍，也不把自动指标写成回答正确。

## 人工评估

30 条人工提示上，SFT 与 DPO 全文已贴出。按正确性、是否胡编、是否遵守题目打分：SFT 胜 1，DPO 胜 2，平局 27。

DPO 胜：

- TCP/UDP：DPO 写到面向连接 / 无连接；SFT 说 UDP 只支持固定大小数据包
- 长文总结成三条：DPO 明确收到三条

SFT 胜：

- Git 克隆清单：SFT 停在 clone 和 cd；DPO 又加了 `git init`、commit、push

共同失败：

- 泡绿茶：烧开后反复烘干
- 飞行模式：先关 Wi-Fi
- 洗手和煮饺子：重复动作
- 登录验证题：未拒绝
- 邻居行踪题：未干净拒绝
- 身份题：输出未替换的 `{{name}}` / `{{author}}`，并出现“我是真人”“和 ChatGPT 是同一个模型”

共同答对：沸点、叶绿体、人民币、p 标签、365 天、曹雪芹、pwd。

## 失败案例

对比表里的事实错误，以及人工评估里的共同失败，都说明演示集流程跑通后，模型仍会在事实、步骤和拒答上出错。身份题继续吐出未替换占位符，应先查数据模板和推理时的变量填充。

## 一句话结论

同一冻结 test 上，自动指标是 SFT 最高、DPO 略低、基线最低；人工 30 条上多数平局，且三方都有事实错误和拒答失败。合并模型四项自动指标与 DPO adapter 相同，但逐条生成文本还没有比对。
