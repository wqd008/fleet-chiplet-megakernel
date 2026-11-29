# Mixtral-8x7B 在 MI300X 上的 W13 / W2 gang 性能基线

在两条单请求、32 输出 token 的负载上，五种策略中**只开 W13 gang 最快**。与编入相同 gang 支持、实际执行零个 gang 任务的普通图相比，prefill 延迟下降 9.13%，decode 每 token 延迟下降 4.20%，端到端吞吐提高 4.54%。仅给 W2 开 gang 使 decode 每 token 延迟增加 26.06%；在 W13 已开时再开 W2，增加 26.85%。

| W13 | W2 | 编入 gang | Prefill GPU ms | Decode GPU ms/token | 端到端新 token/s |
| --- | --- | --- | ---: | ---: | ---: |
| 普通 | 普通 | 否 | 77.20 | 78.41 | 12.75 |
| 普通 | 普通 | 是 | 79.13 | 80.35 | 12.44 |
| **gang** | **普通** | **是** | **71.91** | **76.98** | **13.00** |
| 普通 | gang | 是 | 89.38 | 101.29 | 9.90 |
| gang | gang | 是 | 81.53 | 97.65 | 10.29 |

若把 Fleet 当成后续框架的 baseline，同时保留默认全普通与最快配置。相对于未编入 gang 的默认全普通，仅 W13 的 prefill 降低 6.86%、TPOT 降低 1.82%、吞吐提高 2.01%。

两种全普通配置的任务图文件 SHA-256 完全相同。单独打开编译宏后，worker 的静态 LDS 从 2,008 B 增至 2,024 B，decode 延迟上升 2.48%。四种编入 gang 的配置静态 LDS 都是 2,024 B。实际代码对象的寄存器分配仍随策略变化；本实验没有单独隔离 16 B LDS 或寄存器分配的影响。默认普通版对外部框架比较有意义，编译条件匹配的普通版则用于评估 W13、W2 开关的影响。[各轮统计、代码对象元数据和任务数](summary.json)

## 测量范围

单张 AMD Instinct MI300X VF（gfx942，304 CU，8 个 XCD），296 个 worker、8 个 scheduler。模型为完整 32 层 Mixtral-8x7B-v0.1，BF16，权重快照 `fc7ac94680e38d7348cfa806e51218e6273104b0`。每个请求从词嵌入、GQA 和 MoE 专家一直执行到最终 RMSNorm、lm_head 和 argmax。QKV/O 始终使用普通任务。

沿用正确性复现的两条提示，`The capital of France is` 和 `The first five prime numbers are`，含 BOS 分别为 6 和 7 个 token。每次只有一个请求，各生成固定 32 个新 token。主实验使用同一张 7 行静态图，页大小 8，prompt 一次 prefill，随后 31 次单 token decode。首个输出由 prefill 产生。这里的 TPOT 表示该短上下文中的平均 decode 步耗时。[正确性基线和已知数值误差](../2026-11-29-MI300X-Mixtral-step8-trace.md)

每种策略均在独立进程中加载权重、编译、检查 logits，并对每条提示额外预热两次。之后进行 7 轮测量，每轮交替两条提示的先后顺序。每次请求从位置 0 重写 KV。GPU event 包围各次完整图调用，prefill 和 TPOT 不含输入准备；吞吐由宿主时钟测量，包含输入准备、图调用、传回 greedy ID 和逐步调度。计时期间关闭全词表 CPU 拷贝。汇总表中每轮先对两条提示计算平均 prefill 和 62 个 decode 步的平均时间，吞吐用两条请求合计的 64 个新 token 除以总墙钟时间，再取 7 轮中位数。[计时入口](../../../experiments/mixtral_performance/benchmark.py) · [逐请求原始样本](timing.json)

**数值对照。** 五组在两条提示、共 64 次预测的 32,000 列 logits 上逐位相同，各自的前 8 步也逐位复现之前发布的 Fleet 归档。用 Transformers 在同卡重新自由生成 32 步，质数提示的 32 个 greedy ID 均一致；按原门限，第 8、19、30 步 logits 超限，第 30 步的相对 L2 最大，为 7.236%。法国首都提示的前 10 个 ID 一致，第 11 步 Transformers 给 token 3340 和 5679 同为 27.375，greedy 取 3340；Fleet 给 5679 打 27.5，取 5679。该步之后两端前缀已经不同。上述差异在五组 Fleet 策略中相同，性能比较使用相同的 Fleet 工作负载。[Fleet 完整 logits](fleet-logits.safetensors.xz) · [Transformers 完整 logits](transformers-logits.safetensors.xz) · [参考生成 ID](reference-generation.json)

## XCD 时间线的读法

在独立的 JIT include 目录中给实际 worker 加探针。每条记录含任务 ID、worker ID、硬件寄存器读出的物理 XCD，以及输入依赖满足后到本任务计算结束的全局时钟起止值。按各次采样校准到微秒。每种策略采集质数提示的整段 prefill 和第 8 次预测，各 3 次、覆盖全部 32 层。在额外的物理单行对照中只采第 8 次预测。带探针的运行另外核验 logits。主性能表使用无探针结果。

图中每条横带对应一个物理 XCD。颜色表示一个时间格内 37 个本地 worker 执行 W13、W2 或其他任务的时间占比；白色表示该格没有记录到所绘任务的执行。它既可能来自依赖等待或调度，也可能是该 XCD 上没有这个阶段的工作。下方阶段时间按每层最早 worker 开始至最晚 worker 完成求跨度，随后对 32 层求和。worker 时间是各 worker 实际执行区间之和，两种统计量的单位和含义不同。[采样代码](../../../experiments/mixtral_performance/prepare_trace.py) · [全层逐 XCD 起止时间与 worker 时间](xcd-windows.json.xz) · [第 21 层原始 worker 区间](layer21-workers.json.xz)

**单请求图的有效行。** 质数 prompt 的 prefill 有 7 个有效 token。第 8 次预测时只有 1 个有效 token，它在每层选 2 名专家。常规图的 router 按静态 7 行处理，所以实际工作还包含填充行。记录 32 个 router 的有效行和全行专家掩码后，实测第 8 步全图每层调度 **3–8 名专家**。以普通编译匹配对照的第 21 层为例，有效 token 选择专家 1 和 4，整图选中 1、2、4、5、7。主图时间线反映的是这份 Fleet 生成入口的实际行为。[router 源码](../../../include/mirage/persistent_kernel/tasks/mi300/moe_topk_softmax_mi300.cuh)

### W13 节省了哪一段时间

对同一个质数 prompt，另在 scheduler 观察每层 router、W13、SiLU 和 W2 的完成计数器。下表是三次观测的中位数。W13 列按每层 router 完成至 W13 完成累计，W2 列按每层 SiLU 完成至 W2 完成累计，均含依赖交接。整图列来自同一步的无探针计时。这里单独看一个 prompt 和一个 decode 步，所以与上方两条 prompt、全部 decode 步的汇总略有不同。

| 配置 | Prefill 整图 ms | 32 层 W13 ms | 32 层 W2 ms | 第 8 步整图 ms | 32 层 W13 ms | 32 层 W2 ms |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 全普通，未编入 gang | 77.29 | 21.34 | 36.20 | 79.38 | 17.80 | 42.31 |
| 全普通，编入 gang | 79.22 | 21.56 | 36.33 | 81.47 | 17.92 | 42.32 |
| 仅 W13 gang | 72.14 | 24.63 | 36.19 | 77.66 | 24.61 | 42.30 |
| 仅 W2 gang | 89.14 | 21.17 | 47.45 | 100.09 | 17.76 | 62.26 |
| W13、W2 全 gang | 81.67 | 24.42 | 47.45 | 95.86 | 24.26 | 61.96 |

仅开 W13 后，第 8 步整图节省 3.81 ms，但 32 层的 W13 阶段本身延长 6.69 ms，W2 基本持平。只从 worker 开始计算的位置看，会漏掉 scheduler 派发第一批工作之前的开销。W13 从每层 3,584 个普通描述符切换到每个 XCD 一个 gang 描述符，完整图少了 114,432 个描述符。每次完整图调用中，scheduler 先扫描任务，为每个 XCD 统计事件触发数，再写入本地 worker 队列。[两遍派发的实现](../../../include/mirage/persistent_kernel/persistent_kernel.cuh)

在 8 个 scheduler 上直接记录两次扫描的边界，可看到这笔时间怎样变化。第 8 步，编译匹配的普通版在第一遍计数上用 **12.99 ms**，仅 W13 gang 用 **2.42 ms**，减少 **10.57 ms**；prefill 对应为 **13.10 → 2.71 ms**。时长取最早开始至最后结束的跨 XCD 区间，采集 3 次取中位数。第 8 步的第二遍入队跨度，普通版为 31.33 ms，仅 W13 gang 为 6.81 ms。worker 在入队过程中已经开始运行，所以第二遍的节省不能与第一遍直接相加。第一遍节省的 10.57 ms 与 W13 阶段多用的 6.69 ms 相抵，差约 3.88 ms，与无探针整图的 3.81 ms 收益接近。这些数字支持调度开销下降是这组 W13 端到端加速的主要来源。

单独观察阶段完成时，五种策略在两个采样步上的整图耗时与同一步的无探针中位数相差均小于 0.25 ms。加入调度分段后，另外两个构建的差值均小于 0.32 ms。逐个比较干净构建和观测构建的 worker，LDS、VGPR/SGPR 用量、溢出数和指令条数均一致。二进制中可见的指令差异只涉及取程序计数器后地址相加的立即数；保留所有原始哈希。计时边界、三轮逐层事件和逐 XCD 扫描时刻均已归档。[scheduler 原始记录和代码对象核验](barriers.json) · [采集入口](../../../experiments/mixtral_performance/barriers.py)

### 为什么 W2 回退

第 21 层、第 8 步是一个具体例子。普通 W2 的 worker 执行时间几乎均分于 8 个 XCD，每个约 12.5%。两种投影都开 gang 后，约 **99.6%** 的 W2 worker 时间集中在前 5 个 XCD，其中 XCD 2 单独占 **35.5%**。最快完成的 XCD 无法代替最忙的 XCD 处理其专家，后续合并要等全部输出。这个样本中，W2 最早开始到最晚完成的跨度从 **0.992 ms** 增至 **1.813 ms**。全模型 32 层的 worker 时间线也给出相同方向，仅开启 W2 后 W2 阶段的跨度之和从 42.06 ms 增至 62.08 ms。

这与构图和 tile 分配一致。普通 W2 每层发出 512 个描述符；gang W2 发出 8 个，每个 XCD 负责压缩活跃专家列表中的一个位置。本例每个专家有 64 个输出列 tile，静态 7 行图的候选工作是 `8 × 7 × 64 = 3584` 个位置。每行 top-2 使其中 896 个位置对应有效的物理行–专家配对。内核逐项检查行的槽位；某个活跃专家被越多行选中，它所在的 XCD 就要执行越多实际矩阵乘。描述符数量的减少没有消除这份工作量差异。[gang W2 的专家和行分配](../../../include/mirage/persistent_kernel/tasks/mi300/gang_moe_linear_mi300.cuh) · [普通 W2](../../../include/mirage/persistent_kernel/tasks/mi300/moe_linear_mi300.cuh)

![质数提示第 8 步，第 21 层的五种策略和八个物理 XCD](xcd-decode.png)

![同一层的整段 prefill 时间线](xcd-prefill.png)

**物理单行的对照。** 另将静态图专门化为 1 行，顺序处理 prompt，仍在第 8 次预测取样。两种端点策略的原归档前 8 步 logits 均逐位相同。此时 32 层每层确实只有 2 个活跃专家。第 21 层的全 gang W2 中，XCD 0 和 1 占约 **98.9%** 的 worker 时间；普通 W2 仍分布在全部 8 个 XCD。该层 W2 的实测区间分别约 0.402 和 0.212 ms。这里仅比较物理单行的插桩数据，主性能表始终使用原 7 行图。

![物理单行图上的第 8 步，第 21 层](xcd-one-row.png)

[可在 Perfetto 中打开的第 21 层 decode worker 时间线](layer21-decode-perfetto.json.gz)

## 重跑

在可运行 Mixtral 的 Fleet MI300X 容器中执行。脚本依次编译并测量五种策略、单独构建带时间戳的 worker、校验 Transformers 参考、运行物理单行对照，在 scheduler 上单独观察阶段完成和两遍派发，最后归档数据并绘图。运行目录中保留全部 `task_graph.json`、JIT 代码对象、全词表张量和逐 worker 的原始 `.npz`。图表由已归档的数据即可重画。[构图入口](../../../demo/mixtral/decoder.py) · [整套命令](../../../experiments/mixtral_performance/run.sh)

```bash
source /shared-docker/fleet-runs/env
ckpt=/shared-docker/mixtral/fc7ac94680e38d7348cfa806e51218e6273104b0
run=$(mktemp -d /shared-docker/fleet-runs/mixtral-perf.XXXXXX)
bash "$MIRAGE_HOME/experiments/mixtral_performance/run.sh" "$ckpt" "$run"
```

常规生成入口 `demo/mixtral/generate.py` 中，`--backend gang` 选择 gang W2，`--gang-w13` 独立选择 gang W13。两者一起使用即两个专家投影都开。`--backend ordinary` 对应编入 gang 支持、实际执行零个 gang 任务的对照；再加 `--no-gang-support` 即普通编译版。
