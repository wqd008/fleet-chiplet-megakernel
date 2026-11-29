# Mixtral-8x7B-v0.1 完整 decoder 的 MI300X 验证

32 层 Fleet decoder 已在 MI300X 上端到端生成。普通和 gang W2 的全词表 logits 逐位相同，两条 prompt 合计 16 个 greedy 决策均与 Transformers 一致。每种 W2 有 15/16 步通过预设 logits 门限。质数 prompt 第 8 步的相对 L2 为 3.206%，超过 3% 上限。[逐步结果](../../experiments/results/mi300x_mixtral_decoder/results.json)

后续逐算子追踪定位了第 0 层 QKV、第 2 层 attention 和一处可修复的专家 SiLU 舍入偏差。修复后，同一步的相对 L2 为 3.1617%，两种 W2 的生成结果仍一致。[第 8 步溯源与复跑](2026-11-29-MI300X-Mixtral-step8-trace.md)

## 模型与执行范围

单张 MI300X VF（gfx942，304 CU），296 个 worker、8 个 scheduler，ROCm 7.14.1，PyTorch 2.12.0+rocm7.14.0，Transformers 4.57.1。载入 `mistralai/Mixtral-8x7B-v0.1` 的快照 `fc7ac94680e38d7348cfa806e51218e6273104b0`。全部 19 个 safetensors 分片的 SHA-256 已逐一与官方 LFS 对象核对。[权重哈希](../../experiments/results/mi300x_mixtral_decoder/weights.json) · [官方固定快照](https://huggingface.co/mistralai/Mixtral-8x7B-v0.1/tree/fc7ac94680e38d7348cfa806e51218e6273104b0)

Fleet 的一次 kernel 调用执行一张完整的 persistent task graph，从词嵌入开始，依次经过 32 层 attention、router 和专家 FFN，最后执行 RMSNorm、32,000 列 lm_head 和两级 argmax。宿主端使用 `online_notoken` 接口，设置输入 token 和页表长度，分块执行 prompt 的 prefill，再逐个回送 Fleet 自己生成的 ID。默认每块最多 8 个 token，本次图按最长 prompt 配置了 7 行，分别一次处理两条 prompt 的 6、7 个 token，decode 每次有 1 个有效行。两条 prompt 顺序复用同一个编译好的图，从位置 0 重新写入有效 KV 区间。验证采用单请求、每页 8 个 token，两条生成均跨越页边界。[构图与生成循环](../../demo/mixtral/decoder.py)

## 接入的模型语义

- Mixtral 使用 32 个 Q head、8 个 KV head、head dimension 128。每个 KV 组打包对应的 4 个 Q head 和 1 组 K/V。使用 checkpoint 的 RoPE 和 RMSNorm epsilon（`1e-5`）。支持分页 attention 省略 Q/K norm 的权重依赖，生成任务向 device 函数传空指针并关闭该计算。
- 各层从官方分片直接读每个专家的 w1、w3、w2，写入 GPU 上 Fleet 的 W13、W2 布局。8 列 gate 对真实专家做 top-2。单次只测一种策略，固定普通 W13 和普通 dense linear，只切换 W2 的任务组织。PyTorch 分配器记录的 Fleet 峰值约 87.07 GiB。
- Mixtral 的 MI300X JIT 启用 BF16 中间结果舍入，在普通 RMSNorm 的缩放前、SiLU 与 up 相乘前、attention 输出投影加残差前、RoPE 的两个乘积及 attention 分数缩放处保留 BF16 边界。MoE 合并先将权重、专家贡献及两路求和舍入为 BF16，再加残差。该选项由图实例配置，既有 Qwen 构图沿用默认融合算术。attention 在 P×V 前将已按整行归一化的概率转为 BF16。序列跨 32 列 KV tile 时，先求全局归一化分母，再重读 KV 计算输出。用乱序物理页表单独测试，长度 1、31、32、33、64、65 的注意力输出最大绝对误差均为 0，新写入的 K/V 逐位一致。[attention 边界检查](../../experiments/check_mi300x_mixtral_attention.py) · [Transformers 对照实现](https://github.com/huggingface/transformers/blob/v4.57.1/src/transformers/models/mixtral/modeling_mixtral.py)

## 如何判断对齐

使用 base 模型的原生 tokenizer，直接编码英文文本。参考由原版 `MixtralForCausalLM.generate` 在同一张 GPU 上执行，设置 BF16 权重、eager attention、KV cache 和 greedy 解码。比较每次决策前的全部 32,000 个原始 logits，含 prefill 的末位置。每步同时要求全词表相对 L2 ≤ 3%、最大绝对误差除以参考绝对峰值 ≤ 6%，并要求生成 ID 逐步完全相等。相对 L2 定义为 `||Fleet − HF||₂ / ||HF||₂`。门限固定于首轮数值对照之前。[判定脚本](../../experiments/check_mi300x_mixtral_generation.py)

## 两条 prompt 的结果

每行同时适用于普通和 gang W2。每步都比对完整词表。生成图的 W13 都是 114688 个普通专家任务。普通 W2 为 16384 个任务，gang W2 为 256 个任务。原有 Qwen 单层 BS=32 合成回归也在同机复跑，全普通与全 gang 都通过，分别覆盖 116 个活跃专家。[任务数与诊断数据](../../experiments/results/mi300x_mixtral_decoder/diagnostics.json)

| Prompt | 两种 W2 与 Transformers 的续写 | Greedy ID 匹配 | Logits 步数通过 | 最大逐步相对 L2 | 最大绝对误差 |
| --- | --- | ---: | ---: | ---: | ---: |
| `The capital of France is` | `a city that is known for its beauty` | 8/8 | 8/8 | 0.9445% | 0.5 |
| `The first five prime numbers are` | `2, 3, 5` | 8/8 | 7/8 | 3.2056% | 1.0 |

**质数 prompt 第 8 步。** Fleet 与 Transformers 的首选均为 token 28782（`5`），分数分别为 30.125 和 30.0，与第二名相差 7.25 和 7.375。此步的最大绝对误差除以参考绝对峰值为 3.3333%，通过 6% 门限。唯一失败项是全词表相对 L2。

**误差从哪里放大。** 用相同权重、相同 token 前缀逐层记录路由。在逐 token prefill 的 Fleet 诊断运行中，质数 prompt 第 8 步最早在第 21 层（从 0 编号）换了第二专家。Transformers 选 `[1, 0]`，Fleet 选 `[1, 4]`。第 20 层末的 hidden 相对 L2 为 1.51%，第 21 层末增至 6.25%。把 Fleet 在第 21 层实际使用的 MoE 输入单独送给原版 PyTorch，全部 8 个 gate logits 精确相同，PyTorch 也选 `[1, 4]`。同一激活上的 W2 相对 L2 为 0.00438%，同一输入及残差上的 FFN 合并相对 L2 为 0.00127%。该层专家选择的差异来自传入 gate 的激活。前 21 层的累计差异仍无法唯一归因于某一个算子。[同输入重放及各层路由](../../experiments/results/mi300x_mixtral_decoder/diagnostics.json)

**prefill 的对照。** 保持原版 Transformers 模型、eager attention 和 token 前缀一致，仅将整段 prefill 换为逐 token 带缓存前向，质数 prompt 第 8 步的 Transformers 对 Transformers 相对 L2 已达 4.5949%。Fleet 的逐 token 与整段 prefill 两次运行得到相同的逐步 logits 误差。该对照说明此位置对浮点执行形状敏感。正式判定始终使用原版 `generate()` 和原定的 3% 上限。

## 复跑

在已构建的 Fleet MI300X 容器中运行。编译过旧版 Fleet 的容器需要先重新安装可编辑包，以更新 C++ 任务注册。完整权重和三个运行目录位于持久挂载。每个后端使用独立进程与工作目录，两个 prompt 在同一后端内共享权重与已编译图。[环境重建](2026-11-28-MI300X-MoE-baseline.md)

```bash
set -eu
source /shared-docker/fleet-runs/env
cd "$MIRAGE_HOME"
pip install -e . --no-build-isolation --no-deps
export CKPT=/shared-docker/mixtral/fc7ac94680e38d7348cfa806e51218e6273104b0
python - <<'PY'
import os
from pathlib import Path
from huggingface_hub import snapshot_download
p = Path(os.environ["CKPT"])
snapshot_download("mistralai/Mixtral-8x7B-v0.1", revision=p.name, local_dir=p,
                  allow_patterns=["*.json", "model-*.safetensors"])
PY
run=/shared-docker/fleet-runs/mixtral-full
for mode in transformers ordinary gang; do
  mkdir -p "$run/$mode"
  (cd "$run/$mode" && python "$MIRAGE_HOME/demo/mixtral/generate.py" \
    --checkpoint "$CKPT" --backend "$mode" --max-new-tokens 8 --page-size 8 --output .)
done
python "$MIRAGE_HOME/experiments/check_mi300x_mixtral_generation.py" "$run" \
  --output "$run/results.json"
```

生成入口接受可重复的 `--prompt` 参数。每个后端保存输入与输出 ID、解码文本及逐步完整 logits。原始输入、32 步对照的前两名分数和误差、普通与 gang 输出的哈希均随本次提交保存。结论适用于表中的两条固定 prompt、单请求和八步生成。

归档保留 Transformers 原始 FP32 logits 和 Fleet BF16 logits。两种 W2 的张量哈希一致，共用一份无损压缩文件。[参考 logits](../../experiments/results/mi300x_mixtral_decoder/transformers.safetensors.xz) · [Fleet logits](../../experiments/results/mi300x_mixtral_decoder/fleet.safetensors.xz)

在装有 PyTorch 和 safetensors 的机器上，可在 CPU 上直接核验归档。命令会核验三个后端的张量哈希，重算逐步误差并写出报告。本次归档预期退出码为 1，对应质数 prompt 第 8 步。

```bash
python experiments/check_mi300x_mixtral_generation.py experiments/results/mi300x_mixtral_decoder --archived --output /tmp/mixtral-reviewed.json
```
