# Mixtral 质数 prompt 第 8 步的 logits 误差溯源

在 MI300X 上用真实权重追踪到两条证据。第 8 步最早在第 0 层 QKV 投影出现舍入差异，第 2 层 attention 的加权求和首次把当前 token 的算子输出相对 L2 放大到 1% 以上。只把这一个 attention 输出替换进 Transformers，就足以让第 21 层改选 Fleet 的第二专家。另有一处可以用相同输入稳定复现的实现偏差，位于专家 SiLU。修复后，质数第 8 步从 **3.2056% 降至 3.1617%**，仍超过预设的 3%。[原始端到端报告](2026-11-29-MI300X-Mixtral-decoder.md) · [修复后的逐步判定](../../experiments/results/mi300x_mixtral_step8/results.json)

## 从第 21 层 gate 回溯

层号从 0 开始，生成步从 1 开始。第 8 步在位置 13 读入空格，预测 token 28782（`5`）。捕获包含 7 个 prefill 位置和之后 7 个 decode 位置。两端都执行原有 32 层模型，记录第 0 到 21 层。逐步核验全部 32,000 个 logits，带探针与无探针结果逐位相同。对每个算子还做了一次局部重算，将该后端实际收到的输入、历史 KV 或已选择的专家交给 PyTorch。这个方法把上游传来的差异和算子自身的误差区分开。用 Transformers 自己的观测作为输入，全部 22 层、14 个位置的 11 个浮点边界和路由 ID 都精确复现。[逐算子重放](../../experiments/mixtral_trace/replay.py)

下表给出修复后，第 8 步当前 token 对 Transformers 的相对 L2。分母是对应位置的 Transformers 张量范数。1% 仅用来标记首次明显放大，端到端判定始终使用 3%。

| 第 8 步的观测位置 | 相对 L2 | 对照结果 |
| --- | ---: | --- |
| 第 0 层输入、attention 前 RMSNorm | 0 | 送入 QKV 投影的 4,096 个数完全相同 |
| 第 0 层 QKV 投影 | 0.001976% | 6,144 个输出中只有 2 个不同，各相差 1 个相邻 BF16 间距 |
| 第 0、1 层末 hidden | 0.0680%、0.1776% | 第 1 层 attention 输出已经达到 0.3619%，加回残差后缩小 |
| 第 2 层 QKV → attention 输出 | 0.2706% → **1.1510%** | 用 Fleet 的 Q/K/V 及完整历史重算，得到与该层 Fleet attention 逐位一致的输出 |
| 第 12 层末 hidden | 1.0466% | 首个层末 hidden 超过 1% 的位置 |
| 第 20 层末 → 第 21 层 gate 输入 → 第 21 层末 | 1.4869% → 3.3559% → **6.2197%** | 第二专家发生替换。把 Fleet 的输入送入 PyTorch gate 后，8 个 logits 与 Fleet 逐位相同 |

**第一处非零差异。** 对第 0 层不同的两个输出，用原始 BF16 权重和激活在 FP64 下重算整行点积。Q 通道 3457 得到 0.368164070794，两个候选 BF16 的中点是 0.3681640625。V 通道 662 得到 −0.003776550716，中点是 −0.003776550293。两者距中点分别只有相邻 BF16 间距的 0.00000425 和 0.00002770。两个坐标上，最接近 FP64 点积的 BF16 值均是 Fleet 的结果。不同矩阵乘累加路径在 BF16 边界两侧取值，足以解释这里的偏差。[逐坐标点积和舍入中点](../../experiments/results/mi300x_mixtral_step8/probes-after.json)

**第 2 层内部。** 用各自捕获的 Q/K/V 和 14 个位置重算 attention，先得到旋转后当前 Q 的差异 0.2840%，缩放后的 QK 分数为 0.4500%，softmax 概率为 0.2458%，最后的概率与 V 加权求和为 **1.1510%**。两端的重算均逐位复现各自的真实 attention 输出。保持 Transformers 的其余输入，只换成 Fleet 的当前 Q，attention 输出就变动 1.0616%；仅替换过往 K/V 则变动 0.4519%。这些替换有交互作用，各项不能相加。[Q/K/V 替换实验](../../experiments/mixtral_trace/witness.py)

**第 21 层为何换专家。** 第 8 步，Transformers 的 gate 对专家 0 和 4 分别打出 0.490234375 和 0.458984375，选中 `[1, 0]`。Fleet 对两者分别打出 0.453125 和 0.474609375，选中 `[1, 4]`。两边内部的第二名都有严格分差。在原生 Transformers 中固定相同 token 前缀，仅把第 8 步第 2 层的 attention 输出换成 Fleet 实测值，第 21 层就自行选中 `[1, 4]`。此时最终 logits 相对原生 Transformers 变动 3.4461%；与修复后 Fleet 的距离从 3.1787% 缩到 1.0589%（这两个距离统一以 Fleet 范数作分母）。只在第 21 层强制交换专家身份、保留 Transformers 自己的两个权重，最终 logits 相对原参考变动 4.3009%。这验证了早期 attention 扰动足以翻转后续路由，也量出了第二专家对最终输出的影响。[因果干预代码](../../experiments/mixtral_trace/intervene.py) · [对照和干预结果](../../experiments/results/mi300x_mixtral_step8/probes-after.json)

**历史 token 和并列。** 在追踪的 22 层内，整条前缀最早的专家集合分歧发生在第 6 步第 7 层，Transformers 为 `[3, 1]`，Fleet 为 `[3, 5]`。只向 Transformers 注入这一次路由，第 8 步 logits 变动 0.6348%，第 21 层仍选 `[1, 0]`。另外，第 7 步第 18 层在相同 Fleet 输入上有一处槽位顺序不同，专家 1 和 5 同为 1.984375，权重均为 0.5，专家集合相同。修复后，在全部被追踪位置用相同输入重算，gate logits 完全一致，两侧都选到相同的专家集合。[修复后逐层、逐步、逐位置的误差](../../experiments/results/mi300x_mixtral_step8/operators-after.json.xz)

## 修复专家 SiLU

原 MI300X 实现在 BF16 中间结果兼容模式中也使用 `x * rcp(1 + __expf(-x))` 计算 SiLU。第 18 层专家槽位 0 的通道 550，在 prefill 末位置和第 8 步都收到 `x = 5.9375`。SiLU 的 FP64 值 5.921874435774 略低于 BF16 中点 5.921875，PyTorch 输出 5.90625，旧 Fleet 输出 5.9375。第 8 步再乘以相同的 up 分量 3.46875，结果分别是 **20.5 和 20.625**。这处差异在完全相同的输入上复现，已修正兼容路径，按 PyTorch 的 FP32 除法和指数计算 SiLU，再舍入至 BF16 并乘以 up。[Fleet 修改](../../include/mirage/persistent_kernel/tasks/mi300/silu_mul_mi300.cuh) · [运行时对应的 PyTorch SiLU 实现](https://github.com/pytorch/pytorch/blob/13eab2b3ef4e03999247f063bc2dde01c94e9eaa/aten/src/ATen/native/cuda/ActivationSiluKernel.cu)

将 up 固定为 1，对 MI300X 上的 Fleet MoE SiLU 任务穷举 **65,280 个有限 BF16 位模式**，包含正负零。旧实现有 4 个不同，输入为 5.9375、−87.5、−88、−88.5。修复后全部与 PyTorch 逐位一致。在真实模型的 22 层、14 个输入位置上，同输入的 SiLU×up 也全部精确复现。W2 的同输入局部相对 L2 最大为 0.02410%。[穷举测试](../../experiments/mixtral_trace/check_silu.py) · [修复前数据](../../experiments/results/mi300x_mixtral_step8/probes-before.json) · [修复后数据](../../experiments/results/mi300x_mixtral_step8/probes-after.json)

## 修复后的端到端复跑

单张 AMD Instinct MI300X VF，`gfx942`，完整 Mixtral-8x7B-v0.1 官方权重快照 `fc7ac94680e38d7348cfa806e51218e6273104b0`。三个后端独立加载模型，各自自由 greedy 生成 8 步。表中每行同时适用于普通 W2 和 gang W2。两种策略生成的完整 logits 在两条 prompt 上分别逐位相同。

| Prompt | 续写 | Greedy ID 匹配 | Logits 门限通过 | 最差一步相对 L2，修复前 → 后 |
| --- | --- | ---: | ---: | ---: |
| `The capital of France is` | `a city that is known for its beauty` | 8/8 | 8/8 | 0.9445% → 0.9247% |
| `The first five prime numbers are` | `2, 3, 5` | 8/8 | 7/8 | 3.2056% → **3.1617%** |

质数第 8 步仍有一个指标超限。该步最大绝对误差为 1.0625，占参考绝对峰值的 3.5417%，通过原定 6% 上限；greedy 首选均为 `5`，与第二名的分差分别为 Fleet 7.25、Transformers 7.375。研究基线应保留这一步的失败记录。现有实验支持“早期投影舍入经 attention 和离散路由放大”的解释。第 22–31 层仅有端到端覆盖，本次没有逐算子排除这些层的所有误差来源。[逐步判定和张量哈希](../../experiments/results/mi300x_mixtral_step8/results.json)

## 复核和重跑

归档包含修复前后的逐算子数据、替换实验、点积、SiLU 穷举结果，以及修复后的完整 logits。逐算子文件解压后，`layers[layer][step-1]` 给出当前计算块各有效行的结果。数值三元组依次为相对 L2、最大绝对差、不同元素数。`propagated` 比较两个模型真实观测，`fleet_same_input` 和 `hf_same_input` 分别在该后端输入上重算。第一个块有 7 行，其余各有 1 行。[修复前逐算子数据](../../experiments/results/mi300x_mixtral_step8/operators-before.json.xz) · [修复后逐算子数据](../../experiments/results/mi300x_mixtral_step8/operators-after.json.xz)

在仓库根目录，可在 CPU 上直接重算归档的全词表误差。此次预期退出码为 1，对应保留的第 8 步超限。

```bash
python experiments/check_mi300x_mixtral_generation.py experiments/results/mi300x_mixtral_step8 \
  --archived --output /tmp/mixtral-step8-rechecked.json
```

在与首轮相同的 MI300X 容器中，以下命令以同一份 checkpoint 重建正式运行和探针。每个 Fleet 构图在各自的工作目录编译。复核修复前的数值时，可用相同的探针代码，在独立 checkout 中将 SiLU 头文件恢复为 `6e117f5` 的版本，再重新 JIT 编译和执行。

```bash
set -eu
source /shared-docker/fleet-runs/env
ckpt=/shared-docker/mixtral/fc7ac94680e38d7348cfa806e51218e6273104b0
run=$(mktemp -d /shared-docker/fleet-runs/mixtral-step8.XXXXXX)
src="$MIRAGE_HOME/experiments/mixtral_trace"
for mode in transformers ordinary gang; do
  mkdir -p "$run/verified/$mode"
  (cd "$run/verified/$mode" && python "$MIRAGE_HOME/demo/mixtral/generate.py" \
    --checkpoint "$ckpt" --backend "$mode" --max-new-tokens 8 --page-size 8 --output .)
done
python "$src/reference.py" "$ckpt" "$run/hf"
(cd "$run" && python "$src/fleet.py" "$ckpt" "$run/fleet")
python "$src/replay.py" "$ckpt" "$run" --reference-runs "$run/verified"
python "$src/witness.py" "$ckpt" "$run"
python "$src/intervene.py" "$ckpt" "$run" --reference-runs "$run/verified"
mkdir "$run/silu"
(cd "$run/silu" && python "$src/check_silu.py" --json "$run/silu.json")
python "$MIRAGE_HOME/experiments/check_mi300x_mixtral_generation.py" "$run/verified" \
  --output "$run/verified/results.json"
```
