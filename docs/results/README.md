# Fleet 在 MI300X 上的实验报告索引

本页按模型列出 `fix/mi300x-moe-baseline` 分支上的复现报告、原始数据和实验入口。想了解一个新模型怎样从 checkpoint 变成 megakernel，可以先看[模型接入说明](../mpk/mi300x-model-integration.md)。要核对已完成的验收项，可看[三模型复现计划及进展](../plans/mi300x-mixtral-deepseek-dit-reproduction.md)。

## Qwen

| 想查什么 | 报告或数据 |
| --- | --- |
| Qwen3-30B-A3B 从 MI350 移植到 MI300X 时出了什么问题，修在哪里 | [Word 版修复报告](Fleet从MI350移植到MI300X的MoE故障分析与修复报告.docx) · [Markdown 修复明细、正确性基线和复跑命令](2026-11-28-MI300X-MoE-baseline.md) · [原始结果](../../experiments/results/mi300x_moe_baseline.json) |
| 长序列的第 73、144 个新 token 为什么与 Transformers 分叉 | [舍入与候选 logits 排查](2026-11-28-MI300X-MoE-long-rounding.md) · [逐项观测](../../experiments/results/mi300x_long_rounding.json) |
| 普通 megakernel 与 gang 的性能差多少，W2 为什么会回退 | [性能消融、硬件计数器与流水图](2026-11-28-MI300X-Qwen-MoE-gang-profiling/README.md) · [原始证据包](2026-11-28-MI300X-Qwen-MoE-gang-profiling/fleet-mi300x-evidence.zip) |
| 早期 Qwen3-8B dense 参数搜索 | [搜索结果与分析](../../experiments/results/A-part.md) · [结果表](../../experiments/results/results.tsv) |

## Mixtral 和 DeepSeekMoE

| 实验 | Mixtral-8x7B | DeepSeekMoE-16B-base |
| --- | --- | --- |
| 真实权重单层验证，1、8、32 个 token 行 | [第 0 层的 gate、top-2 和专家输出](2026-11-29-MI300X-Mixtral-layer0.md) | [第 0 层稠密 FFN 和第 1 层共享／路由专家](2026-11-29-MI300X-DeepSeekMoE-FFN/README.md) |
| 完整 decoder 与 Transformers 对照 | [32 层生成](2026-11-29-MI300X-Mixtral-decoder.md) · [质数提示第 8 步逐层追踪至输出头](2026-11-29-MI300X-Mixtral-step8-trace.md) | [28 层生成与法国首都提示的分叉](2026-11-29-MI300X-DeepSeekMoE-decoder/README.md) |
| 单请求 W13/W2 消融、prefill、decode、吞吐和 XCD 时间线 | [五种策略与专家阶段时间线](2026-11-29-MI300X-Mixtral-gang-profiling/README.md) | [五种策略、共享专家和汇合等待](2026-11-29-MI300X-DeepSeekMoE-gang-profiling/README.md) |

**并发 batch 8、32 的完整 decoder** 收在一份联合报告中，覆盖两个模型、五种策略，以及 DeepSeekMoE 在 batch 32 沿相同 token 前缀的额外复测。[多请求性能与正确性报告](2026-11-30-MI300X-MoE-multibatch/README.md) · [性能汇总](2026-11-30-MI300X-MoE-multibatch/summary.json) · [两模型复跑脚本](../../experiments/mixtral_performance/run_batch.sh)

## DiT

| 分辨率与主题 | 报告 |
| --- | --- |
| 256，FP32 完整 28 层前向、双向 attention、采样与 XCD 时间线 | [DiT-XL/2-256 复现](2026-11-29-MI300X-DiT-XL-2-256/README.md) |
| 256，BF16 与同机 FP32 性能，八步 CFG 采样的误差 | [BF16 性能与轨迹](2026-11-29-MI300X-DiT-BF16/README.md) · [首次超限的逐步归因](2026-11-29-MI300X-DiT-BF16/sampling-attribution/README.md) |
| 256，QKV 和 MLP 独立开关 gang | [五种调度的延迟和物理 XCD 时间线](2026-11-30-MI300X-DiT-gang-profiling/README.md) |
| 512，1024 个图像 token，batch 1、4 | [完整去噪前向、数值验证和五种策略](2026-11-30-MI300X-DiT-XL-2-512/README.md) |
| 512，八步 CFG 采样和到最终 latent 的墙钟时间 | [逐样本轨迹、同输入回放和三种实现的延迟](2026-11-30-MI300X-DiT-512-sampling/README.md) · [原始计时与逐步误差](2026-11-30-MI300X-DiT-512-sampling/summary.json) |
| 512，为什么 batch 4 全开 gang 变慢 | [八个 XCD 的时间线与阶段计时](2026-11-30-MI300X-DiT-512-B4-XCD/README.md) · [可缩放的第 13 层 Perfetto 时间线](2026-11-30-MI300X-DiT-512-B4-XCD/block13-perfetto.json.gz) |

## 原始数据、代码和早期记录

- 以日期命名的报告目录也保存该次实验的 JSON、张量、图表或压缩 trace。早期 Qwen、Mixtral 的部分原始数据另存于 [experiments/results](../../experiments/results/)，包括 [Mixtral 完整 decoder 张量](../../experiments/results/mi300x_mixtral_decoder/)和[第 8 步追踪数据](../../experiments/results/mi300x_mixtral_step8/)。
- [demo](../../demo/) 中是模型构图入口，[experiments](../../experiments/) 中是检查、计时、采集与汇总脚本。复跑某项实验时，可从对应报告中的命令找到所需 checkpoint、输入和开关。
- [MI300X 移植指南](../MI300X-移植指南.md)记录环境搭建。11 月 16 日的[执行快照](2026-11-16-MI300X-执行情况.md)、[初步 MoE 归因](2026-11-16-PartB-MoE归因.md)和[修复补遗](2026-11-16-PartB-MoE修复补遗.md)保留了移植早期的调查过程。
- [研究计划目录](../plans/)中还保存了[基于 MLIR 的 chiplet 调度与块内计算初步设想](../plans/mi300x-mlir-chiplet-megakernel.md)。
