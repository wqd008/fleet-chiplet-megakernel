# DeepSeekMoE-16B-base 在 MI300X 上的完整 decoder 性能基线

单请求、短 prompt、连续生成 32 个新 token 时，五组中最快的是**未编入 gang 的全普通 Fleet**，prefill 为 **13.42 ms**，decode 为 **12.65 ms/token**，端到端吞吐为 **78.44 个新 token/s**。在同样编入 gang 的四组内，全开最快，相对编入但不开启的对照，decode 延迟下降 **8.72%**。全开相对未编入 gang 的全普通仍慢 **46.2%**。这两个比较分别回答是否值得采用该二进制，以及在已采用它时该如何调度路由专家。[七轮原始样本](timing.json) · [指标、图哈希与代码对象元数据](summary.json)

## 五组端到端结果

| 路由 W13 | 路由 W2 | 编入 gang | Prefill GPU ms | Decode GPU ms/token | 七轮 decode 范围 | 端到端新 token/s |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| 普通 | 普通 | 否 | **13.419** | **12.649** | 12.644–12.657 | **78.436** |
| 普通 | 普通 | 是 | 21.306 | 20.259 | 20.249–20.272 | 49.099 |
| gang | 普通 | 是 | 19.378 | 18.678 | 18.671–18.688 | 53.260 |
| 普通 | gang | 是 | 21.119 | 20.038 | 20.029–20.049 | 49.624 |
| gang | gang | 是 | 19.212 | 18.492 | 18.486–18.498 | 53.786 |

单张 AMD Instinct MI300X VF（gfx942，304 CU），296 个 worker，8 个 scheduler。用官方 BF16 快照 `521d2bc4fb69a3f3ae565310fcc3b65f97af2580` 的全部权重。第 0 层为稠密 FFN。第 1–27 层各有 64 个路由专家，每个 token 选 6 个，同时执行合并为一个宽 FFN 的两个共享专家。开关只改变 27 层的路由投影。PyTorch 2.12.0+rocm7.14.0，HIP 7.14，Transformers 4.57.1。[decoder 构图](../../../demo/deepseek/decoder.py) · [专家分支](../../../demo/deepseek/ffn.py)

沿用 Mixtral 的两条提示 `The capital of France is` 和 `The first five prime numbers are`，含 BOS 分别为 6 和 7 个 token。batch 为一个请求，静态图 7 行，页大小 8，容量 39。每条提示一次 prefill 产生首个预测，随后做 31 次 decode。每个策略独立加载、JIT 编译，每条提示预热两次，再做七轮，轮间交替两条提示的顺序。每轮先求两次 prefill 的均值及 62 次 decode 的均值，表中取七轮中位数。GPU event 包围完整图调用。吞吐按 64 个新 token 除以两条请求的墙钟时间计算，包括输入准备、逐步调度及 greedy ID 回读。计时期间关闭全词表回传，编译、权重加载和性能探针均在计时以外。五组顺序固定为 W13、全普通、全开、编入不开、W2，表中范围表示单次实验的轮间变化。[共享计时程序](../../../experiments/mixtral_performance/benchmark.py) · [Mixtral 对照设置](../2026-11-29-MI300X-Mixtral-gang-profiling/README.md)

### 模型输出

五组在两条 prompt 共 64 次预测的 **102,400 维 BF16 logits 全部逐位一致**，greedy ID 也一样。前 8 步均逐位复现先前发布的 Fleet 自由生成结果。在同卡用 Transformers 独立生成 32 步，法国首都提示首次在第 6 步分叉（Fleet 8814，参考 4345），质数提示首次在第 22 步分叉（Fleet 4047，参考 4484）。比较到各自首次分叉步为止，完整 logits 的最大相对 L2 分别为 1.595% 和 2.591%。分叉后的两边采用各自的历史 token。五种调度策略共享同样的数值行为。[分步参考与前缀比较](reference.json) · [Fleet logits](fleet-logits.safetensors.xz) · [Transformers logits](transformers-logits.safetensors.xz) · [此前第 6 步的逐层诊断](../2026-11-29-MI300X-DeepSeekMoE-decoder/README.md)

## 编入 gang 的代价与两个投影的收益

普通图和编入 gang 但不启用的图各有 31,367 个描述符，序列化任务图 SHA-256 完全相同。仅开 W13、仅开 W2 和全开的描述符数分别为 19,703、24,671 和 13,007。普通图每层 W13 有 440 个描述符，W2 有 256 个；gang 版各用 8 个，每个 XCD 一个。XCD 内的 worker 分担该描述符的 tile，多个 worker 可执行同一个描述符。[图计数](timing.json) · [gang 的构图方式](../../../python/mirage/mpk/persistent_kernel.py)

为定位全普通到编入不开之间的 7.610 ms/token 差距，另做两组无探针的交叉编译对照。四组使用同一份普通任务图，32 步完整 logits 逐位相同。保留 **worker 侧** gang 实现、关闭 scheduler 侧后，decode 达到 **19.834 ms/token**，较全普通增加 **7.185 ms/token**；只保留 **scheduler 侧**时为 **13.151 ms/token**，增加 **0.502 ms/token**。在 worker 已支持 gang 时再打开 scheduler，增加 0.425 ms/token。因此在本模型及此 JIT 版本上，编译退化主要来自 worker 侧。按两侧分别编译与两侧一起编译得到的开销存在小幅交互。[交叉编译的全部时延、吞吐和 worker ISA 对比](compile-controls.json) · [对照构建方法](../../../experiments/deepseek_performance/compile_control.py)

反汇编也给出配对证据。只编 scheduler 时的 worker 指令与全普通一致；只编 worker 时的 worker 指令与编入不开一致（忽略 PC 相对地址重定位）。即使图中没有 gang 描述符，启用 worker 支持后仍会改变任务类型判断和两级事件计数路径；代码对象的静态 LDS 从 2,016 增至 2,024 B，VGPR 数从 284 增至 288。两组交叉对照把差距定位到了 worker 编译路径；对类型判断、同步和编译器寄存器分配各自的耗时，本次测量没有单独定量。

另在 scheduler 的辅助 wave 上观察完成计数及八个 XCD 的分发时间。五组的 worker 指令序列（允许 PC 相对地址重定位）和资源元数据均与对应无探针版本一致。质数提示第 8 步，采样图与同策略主测该步之差均小于 0.09 ms。下表中 W13 计时从 router 完成事件到 W13 完成，W2 从专家激活完成事件到 W2 完成，分别跨 27 层相加。[调度器原始时间戳、逐层计数及 ISA 校验](dispatch.json)

| 策略 | 该步无探针 ms | 计数扫描窗口 ms | 入队窗口 ms | W13 事件间隔 ms | W2 事件间隔 ms |
| --- | ---: | ---: | ---: | ---: | ---: |
| 全普通 | 12.439 | 2.500 | 6.054 | 2.687 | 2.343 |
| 编入不开 | 20.168 | 2.931 | 6.578 | 4.593 | 4.708 |
| 只开 W13 | 18.542 | 1.772 | 4.968 | 4.050 | 4.684 |
| 只开 W2 | 19.915 | 2.209 | 6.087 | 4.606 | 5.003 |
| 全开 | 18.408 | 1.289 | 4.468 | 4.061 | 5.007 |

在同一编译条件下，W13 gang 同时缩短描述符扫描和 W13 完成时间。W2 gang 在 7 行图中要遍历专家、token 行和输出 tile，再检查当前 token 是否路由到该专家；其 W2 事件间隔比编入不开增加 0.295 ms，但扫描缩短 0.722 ms。这样便能解释为什么只开 W2 虽然投影本身更慢，整图仍小幅获益。入队和 worker 执行可重叠，表中各列不能相加作为总延迟。[scheduler 的两遍分发](../../../include/mirage/persistent_kernel/persistent_kernel.cuh) · [路由 W2 的 tile 遍历](../../../include/mirage/persistent_kernel/tasks/mi300/gang_moe_linear_mi300.cuh)

## 共享专家、路由专家与汇合

质数提示的 prefill 和第 8 次预测各独立采样三次。下面是第 8 次预测的数据，前五项时间跨 27 个 MoE 层求和，再取三次采样的中位数。共享分支从共享 W13 首个 worker 启动量到共享 W2 最后一个 worker 完成，路由分支从 gate 启动量到路由 W2 最后一个 worker 完成。图中 gate 的输入来自归一化后的 hidden，当前任务图要求 gate 等共享 W2 的完成事件。所有层的 worker 时间戳也满足这个顺序。[全部层和物理 XCD 的时间窗口](xcd-windows.json.xz)

| 策略 | 共享分支 ms | 路由分支 ms | 其中 W13 ms | 其中 W2 ms | 共享完成至首个合并启动 ms | 依赖就绪至合并启动 µs¹ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 全普通 | 0.905 | 6.174 | 2.613 | 2.134 | 6.273 | 3.40 |
| 编入不开 | 2.099 | 11.017 | 4.547 | 4.516 | 11.113 | 3.20 |
| 只开 W13 | 2.087 | 10.439 | 3.981 | 4.533 | 10.535 | 3.18 |
| 只开 W2 | 2.084 | 11.439 | 4.556 | 4.957 | 11.581 | 2.54 |
| 全开 | 2.080 | 10.918 | 4.002 | 4.985 | 11.058 | 2.56 |

¹ 对每个合并任务，按任务图的 `dependent_event` 找到路由 W2 中触发同一事件的生产者，取这些 worker 的最晚结束及共享结果的完成时刻，两者较晚者作为依赖就绪代理。普通 W2 产生 8 个分片事件，gang W2 产生 1 个事件。该数值含事件发布、worker 等待及取得任务等时间；先取一层各合并任务的中位数，再取层间及三次采样的中位数。每层各分片的 P95 及起止时刻也已保存。[分析程序](../../../experiments/deepseek_performance/analyze.py) · [图描述符及原始时间戳](worker-traces.tar.gz)

共享分支早完成后，GPU 继续运行 gate、router、路由 W13、激活和 W2。这解释了共享结果为何累计等 6.27–11.58 ms 才被合并消费。对比真正的数据依赖，各层典型合并任务在就绪后约 2.5–3.4 µs 启动。以两个编入 gang 的端点为例，打开两个投影让 W13 执行窗口从 4.547 降至 4.002 ms，W2 却从 4.516 增至 4.985 ms。完整图的 TPOT 同时包括调度扫描、分发和其余模型算子。图内时间来自带探针的独立运行，不能直接与主计时相减做逐项归因。

![质数提示第 8 次预测，第 21 层，五种配置的物理 XCD 时间线](layer21-step8.png)

**七行静态图的实际工作量。** 质数提示 prefill 的 7 行都有效，每层合计激活 24–32 名路由专家。第 8 步 decode 时只有一行有效，27 层每层都为该 token 选 6 名专家；按全部物理行统计，各层实际激活 21–28 名。探针遍历全部 64 名专家的 routing slots，分别对有效行和物理行计数。全开时，8 个 XCD 上路由 W13 的 worker 执行时长之和在 104.1–132.6 worker-ms 之间，W2 为 91.2–125.5 worker-ms。图中横轴表示经过时间，每个 XCD 内的细线代表实际 worker 执行区间。[Prefill 时间线](layer21-step1.png) · [可在 Perfetto 打开的第 21 层时间线](layer21-decode-perfetto.json.gz)

**单行图复核。** 另为编入不开和全开各构建一张单行图，用同一前缀采集第 8 步。此时每层有效和物理专家数均为 6，两条提示前 8 步的 logits 与主基线逐位一致。gang 按激活专家列表的位置轮转分配给 XCD；全开时 XCD 0–5 的 W13 累计各为 23.8–24.2 worker-ms，XCD 6–7 各约 4.7；W2 分别约 12.0–12.1 和 2.9 worker-ms。后两个 XCD 仍会执行任务检查和空 tile 路径。普通 W13 在八个 XCD 上为 18.8–19.1 worker-ms。主表保留可一次 prefill 的 7 行图，单行图用于观察 top-6 在八个物理 XCD 上的分布。[单行图第 8 步时间线](layer21-row1-step8.png) · [逐 worker 记录](layer21-workers.json.xz) · [gang 专家与 tile 映射](../../../include/mirage/persistent_kernel/tasks/mi300/gang_moe_linear_mi300.cuh)

## 复跑

在已配置 Fleet 的 ROCm 环境中，按顺序执行以下命令。第一条脚本生成主计时、参考输出和 worker 时间线，另外两条分别采样调度器、拆分编译支持。

```bash
source /shared-docker/fleet-runs/env
ckpt=/shared-docker/deepseek/521d2bc4fb69a3f3ae565310fcc3b65f97af2580
run=$(mktemp -d /shared-docker/fleet-runs/deepseek-perf.XXXXXX)
src="$MIRAGE_HOME/experiments/deepseek_performance"
bash "$src/run.sh" "$ckpt" "$run"
bash "$src/dispatch.sh" "$ckpt" "$run"
bash "$src/compile_control.sh" "$ckpt" "$run"
```

常规生成入口中，`--backend ordinary --no-gang-support` 选择全普通；只给 `--backend ordinary` 即编入但不开启。将 backend 换为 `gang` 会打开路由 W2，额外传 `--gang-w13` 会打开路由 W13。[生成入口](../../../demo/deepseek/generate.py)

可用 SHA-256 核对下载的计时、时间线、图和 logits 文件。[原始输出校验清单](SHA256SUMS)
