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

质数第 8 步仍有一个指标超限。该步最大绝对误差为 1.0625，占参考绝对峰值的 3.5417%，通过原定 6% 上限；greedy 首选均为 `5`，与第二名的分差分别为 Fleet 7.25、Transformers 7.375。研究基线应保留这一步的失败记录。现有实验支持“早期投影舍入经 attention 和离散路由放大”的解释。后续补测将逐算子追踪延伸到第 31 层和输出头，结果见下节。[逐步判定和张量哈希](../../experiments/results/mi300x_mixtral_step8/results.json)

## 第 22–31 层、最终 RMSNorm 和 lm_head

在同一张 MI300X 上重新运行质数 prompt 的 Transformers、普通 W2 和 gang W2，采集全部 32 层及输出头。两种 W2 每步各记录 387 个张量，8 步合计对比 54,508,800 个元素，位模式全部一致。三个后端逐步生成的全词表 logits 分别与各自无探针的归档逐位相同。前 22 层重新计算的逐位置误差和专家 ID 与上次发布的数据完全一致。下面列出的同输入结果适用于两种 W2。[两种 W2 的逐步核验](../../experiments/results/mi300x_mixtral_step8/tail/w2_trace.json) · [32 层完整重放数据](../../experiments/results/mi300x_mixtral_step8/tail/operators-full.json.xz)

### 第 8 步的误差怎样传到词表

表中“层末 hidden”按各自执行路径比较归一化前的 decoder 输出。“同输入最大误差”取该层 11 个浮点算子边界的最大相对 L2，参考为 PyTorch 对 Fleet 实际输入的重算。参考会使用完整历史 Q/K/V 以及该层真实选中的专家。两列都是百分数。

| 层号 | 层末 hidden | 同输入最大误差 | Transformers top-2 | Fleet top-2 |
| ---: | ---: | ---: | --- | --- |
| 21（起点） | 6.2197% | 见前节 | 1, 0 | 1, 4 |
| 22 | 9.3018% | 0.004393% | 5, 2 | 5, 1 |
| 23 | 10.7073% | 0.004182% | 7, 3 | 7, 4 |
| 24 | 11.9741% | 0.004471% | 4, 0 | 4, 7 |
| 25 | 11.6423% | 0.001450% | 5, 4 | 4, 5 |
| 26 | 12.0737% | 0.004545% | 7, 2 | 7, 3 |
| 27 | 11.9117% | 0.002823% | 7, 5 | 7, 5 |
| 28 | 12.1951% | 0.006681% | 3, 0 | 3, 0 |
| 29 | 11.3752% | 0.004535% | 1, 3 | 1, 3 |
| 30 | 9.6809% | **0.011916%** | 5, 3 | 5, 3 |
| 31 | 5.5512% | 0.001678% | 7, 2 | 7, 2 |

第 22、23、24、26 层更换了第二专家，第 25 层的两名专家只交换顺序。在各自真实的 gate 输入上重算，这十层、14 个输入位置的 gate 分数和有序 top-2 均与 PyTorch 一致。单看第 8 步，这十层的两个 RMSNorm、attention、输出投影加残差、专家 SiLU×up 和专家加权合并也都在相同输入上精确复现。层末 hidden 的差异在第 28 层达到 12.1951%，随后降到第 31 层的 5.5512%。

同输入最大局部差异来自第 30 层 QKV 的第 5399 列。6,144 列中只有该列不同，Fleet 为 3.203125，PyTorch 为 3.21875，中点是 3.2109375，FP64 点积为 3.210937408823。对十层 QKV、W13、W2 的全部 195 个不同坐标逐一用 FP64 重算，188 对是相邻 BF16 值，其余 7 对的点积绝对值均小于 0.000043，对应乘积绝对值之和为 31.05–41.33，正负项明显抵消。两种实现间最大的绝对差小于 0.00000048。归档中每个坐标均附 FP64 点积和乘积绝对值之和。[点积重算代码](../../experiments/mixtral_trace/replay.py) · [逐坐标结果](../../experiments/results/mi300x_mixtral_step8/tail/operators-full.json.xz)

| 输出边界 | 第 8 步两条原生执行路径的相对 L2 | 同一 Fleet 输入交给 PyTorch 后的相对 L2 |
| --- | ---: | ---: |
| 最终 RMSNorm | 5.1847% | **0**，4,096 个元素完全一致 |
| lm_head 全词表 | **3.1617%** | **0.004065%**，32,000 列中 4 列不同，最大绝对差 0.03125 |

lm_head 的这 4 对输出均为相邻 BF16 值。完整前缀的 14 个位置上，最终 RMSNorm 的同输入差异也全部为零；原生 Transformers 做 prefill 时只将末位置送入 lm_head，因此词表比较覆盖全部 8 次真实生成决策。[原始逐步 logits 判定](../../experiments/results/mi300x_mixtral_step8/results.json)

### 把第 21 层边界对齐，后十层还相差多少

在原生 Transformers 中替换第 21 层输出，后十层连同 KV cache、路由、RMSNorm 和 lm_head 都由 Transformers 自行计算。三个条件使用相同的 token 前缀；控制组重现原生 `generate()` 的全部原始 logits。为使三组距离可直接比较，此表的分母统一用 **Fleet** 第 8 步 logits 范数；正式门限仍使用 Transformers 范数。

| 交给 Transformers 第 22 层的输入 | 第 8 步后十层中，与 Fleet 专家集合不同的层数 | 最终 logits 到 Fleet 的相对距离 |
| --- | ---: | ---: |
| Transformers 自己的全部位置 | 4 | 3.1787% |
| 只替换第 8 步当前位置，保留原历史 | 0 | 0.5135% |
| 替换全部 14 个位置，由此重建后十层的 KV 历史 | 0 | **0.3766%** |

仅对齐当前输入就足以消除四处后续专家集合分歧。对齐完整历史后仍有 0.3766% 的后缀累计差异，三个条件的未强制 argmax 均为 28782（`5`）。这给出了在同一第 21 层输出上运行两套后十层实现的实际距离，各层的局部误差不能线性相加。[干预代码](../../experiments/mixtral_trace/suffix.py) · [逐层路由和原始干预结果](../../experiments/results/mi300x_mixtral_step8/tail/suffix.json)

### prefill 的两处 RMSNorm 差异

把检查扩展到整个前缀，十层内最大的同输入误差是 **0.066227%**，发生在 prefill 第 2 行（从 0 编号）第 31 层 attention 前 RMSNorm，4,096 个输出中有 43 个不同。另一次是第 28 层 FFN 前 RMSNorm 的 prefill 第 3 行，有 24 个不同。按实际内核的 256 线程、每次每线程 8 个元素、64 lane 波前顺序重算平方和，两次都逐位复现 Fleet 的整行输出。两套归约得到的倒数平方根都只差 1 个 FP32 间距。用 FP64 复核，第 28 层的比例因子更接近 PyTorch，第 31 层的更接近 Fleet。这两处由 FP32 加法顺序和随后的 BF16 舍入即可解释。[归约验证代码](../../experiments/mixtral_trace/norm_witness.py) · [两组 FP32 和 FP64 数值](../../experiments/results/mi300x_mixtral_step8/tail/norm_witnesses.json)

在这条 prompt 和 checkpoint 上，未发现需要修改的后十层或输出头实现。此次提交增加了观测和重放；正式记录仍保留质数第 8 步超过 3% 的判定。两条 prompt 的上一轮普通和 gang W2 验证继续保存在同一份端到端归档中。

### 复跑完整后缀追踪

沿用下节的容器环境、`ckpt`、`src` 和无探针的 `verified` 三个后端目录，用如下命令创建独立的完整捕获。归档中的 `operators-full.json.xz` 是 `operator_rows.json` 的无损压缩，`layers` 以层号索引，`head` 以生成步减 1 索引，`last_step_linear_witnesses` 以层号索引。

```bash
baseline="$run/verified"
tail_run=$(mktemp -d /shared-docker/fleet-runs/mixtral-tail.XXXXXX)
python "$src/reference.py" "$ckpt" "$tail_run/hf" --last-layer 31
(cd "$tail_run" && python "$src/fleet.py" "$ckpt" "$tail_run/fleet" --last-layer 31)
mkdir "$tail_run/gang-build"
(cd "$tail_run/gang-build" && python "$src/fleet.py" "$ckpt" "$tail_run/gang" --last-layer 31 --gang-w2)
python "$src/replay.py" "$ckpt" "$tail_run" --reference-runs "$baseline" --last-layer 31 --linear-witness-from 22
python "$src/norm_witness.py" "$ckpt" "$tail_run"
python "$src/suffix.py" "$ckpt" "$tail_run" --reference-runs "$baseline"
python "$src/compare_w2.py" "$tail_run" --reference-runs "$baseline"
```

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
