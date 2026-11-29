# DiT-XL/2-256 在 MI300X 上的 BF16 chiplet 调度对照

完整 28 层使用官方权重、BF16 激活和 FP32 累加。两个开关分别控制全部 28 层的 QKV 投影和全部 28 层的 MLP 投影（fc1、fc2）。两种 batch 的五种配置在测试输入上给出了逐位相同的去噪输出。五种配置中，QKV 与 MLP 全开时的去噪延迟最低，batch 1 为 42.03 ms，batch 4 为 137.35 ms。[原始汇总](comparison.json) · [BF16 数值基线](../2026-11-29-MI300X-DiT-BF16/README.md)

## 去噪前向延迟

同一张 AMD Instinct MI300X VF（gfx942，304 CU，296 个 worker，8 个 scheduler）。每种配置在独立进程中构建 JIT，分别预置相同输入，再用 GPU event 包围一次完整 `model.mpk()`。九次测量丢弃头两次，表中为后七次中位数及范围，单位 ms。每次同步后检查输出，比较在 event 区间之外。计时覆盖完整去噪网络，不含加载、JIT、CFG、扩散更新和 VAE。探针运行单独进行。

| 配置 | batch 1，ms（范围） | 相对普通加速比 | batch 4，ms（范围） | 相对普通加速比 |
| --- | ---: | ---: | ---: | ---: |
| 普通 | 45.25（44.48–47.03） | 1.000× | 152.18（150.69–152.67） | 1.000× |
| 编入 gang，均关闭 | 49.90（49.49–50.13） | 0.907× | 169.86（167.71–171.35） | 0.896× |
| 仅 QKV | 46.29（45.89–46.74） | 0.978× | 150.71（148.50–151.56） | 1.010× |
| 仅 MLP | 45.59（45.11–45.69） | 0.993× | 152.24（149.64–154.00） | 1.000× |
| QKV + MLP | 42.03（41.76–42.27） | 1.077× | 137.35（135.88–138.16） | 1.108× |

编入 gang 但关闭两个开关时，运行时保留 gang 分派逻辑，投影仍提交普通 tile 描述符。相对这项对照，两种 batch 的全开延迟分别降低 15.8% 和 19.1%；相对未编入 gang 的普通基线分别降低 7.1% 和 9.7%。最终源码独立重编后，B1 全开复测为 41.69 ms，固定输入再次匹配普通版。[重编复测](final-check/b1-both/result.json) [普通 B1](b1-plain/result.json) · [全开 B1](b1-both/result.json) · [普通 B4](b4-plain/result.json) · [全开 B4](b4-both/result.json)

## 分派和依赖如何变化

构图接口接受 `gang_qkv`、`gang_mlp` 两个布尔参数。例如在 `USE_GANG=1` 的进程中，`FleetDiT(state, batch=4, layers=28, dtype=torch.bfloat16, gang_qkv=True, gang_mlp=False)` 生成仅 QKV 开启的版本。

- 普通版每个 worker 领取一个 M×64 输出 tile。gang 版将每幅图的 256 个 token 切成八个连续的 32-token 分片，分片 i 交给物理 XCD i。每个投影生成八个描述符，XCD 内的 worker 按本地编号循环领取 tile。两种策略使用同一组权重和同一个包含 bias 与 BF16 写回的点积 tile。attention、输出投影、GELU、条件调制和门控残差均由普通 worker 执行。[构图与开关](../../../demo/dit/denoiser.py) · [投影 tile 实现](../../../include/mirage/persistent_kernel/tasks/mi300/dit_mi300.cuh)
- B1 的 QKV、fc1、fc2 每层分别有 864、1152、288 个算术 tile。gang 版每个 XCD 分别执行 108、144、36 个。这里每个 XCD 有 37 个 worker，所以 fc2 的一个广播最多用到 36 个 worker。B4 三种投影每个 XCD 分别有 432、288、144 个 tile；fc1 沿用普通 B4 路径的 M=32，其余使用 M=16。
- Fleet 预先将整张图放入各 worker 队列。新增的图生成逻辑保留投影的八个连续描述符；两次调度扫描分别计算事件完成门限和入队，均由物理 XCD 领取自身分片。普通描述符沿用原 worker 编号的分派顺序。队列容量覆盖普通预入队量，并为每次广播预留一个队列位置，避免长图覆盖尚未消费的项。[图生成](../../../src/kernel/runtime.cc) · [调度器](../../../include/mirage/persistent_kernel/persistent_kernel.cuh)

## 输出一致性

使用 [BF16 基线](../2026-11-29-MI300X-DiT-BF16/README.md)归档的固定 latent、timestep 和类别，并复用官方采样第 1 步的 latent 作为下一组独立输入（t=856）。B1 另做条件与无条件两次前向，B4 在一次前向中检查两对样本。对每种策略保存完整的 8 通道 BF16 输出；将每个元素的 16 位存储逐位与本轮普通版比较，固定输入另与此前普通版归档比较。B1 全部三组、B4 全部两组通过，带探针版本也通过。这一检查确认调度变更在所测输入上的等价性。此前 BF16 与 PyTorch 在八步自由采样上的数值差异另有归因。[验证与计时程序](../../../experiments/benchmark_mi300x_dit_gang.py) · [逐位比较](../../../experiments/summarize_mi300x_dit_gang.py) · [采样归因](../2026-11-29-MI300X-DiT-BF16/sampling-attribution/README.md)

## batch 1 的物理 XCD 时间线

探针为每个 worker 记录其实际物理 XCD ID、描述符编号和硬件起止时戳，校验全部描述符覆盖、普通描述符只执行一次、gang 分片只在对应 XCD 执行且本地参与 worker 数正确。下图使用相同的横轴尺度，分别对齐block 13（从 0 编号） 的首个 worker 区间。每个物理 XCD 内的细行代表不同 worker。各算子的区间可以重叠。

![五种调度在 block 13 的物理 XCD 时间线](xcd-block13.png)

| 配置 | 计算描述符 / worker 区间 | 整图观测跨度，ms | QKV / fc1 / fc2 累计 worker-ms | QKV / fc1 / fc2 单层跨度中位数，µs |
| --- | ---: | ---: | ---: | ---: |
| 普通 | 141515 / 141515 | 33.53 | 524 / 668 / 709 | 77.7 / 183.5 / 124.9 |
| 编入 gang，均关闭 | 141515 / 141515 | 34.47 | 529 / 676 / 723 | 82.0 / 290.9 / 142.8 |
| 仅 QKV | 117547 / 125611 | 33.35 | 534 / 667 / 718 | 74.8 / 282.7 / 137.6 |
| 仅 MLP | 101643 / 117547 | 33.41 | 524 / 684 / 718 | 78.6 / 300.0 / 105.0 |
| QKV + MLP | 77675 / 101643 | 32.56 | 534 / 679 / 719 | 71.5 / 243.9 / 102.3 |

累计 worker-ms 是所有参与 worker 的执行区间之和；单层跨度从该投影的第一个 worker 开始至最后一个 worker 结束，取 28 层中位数。带探针时间线用于定位差异，性能表使用无探针测量。

**条带的位置和完成时间。** 普通版和编入但关闭版中，每个 32-token 分片的 QKV、fc1、fc2 都由八个 XCD 共同处理。全开后，全部 28 层的每个分片都只由指定的一个物理 XCD 处理。以编入但关闭为对照，QKV 单层跨度从 82.0 降至 71.5 µs，fc2 从 142.8 降至 102.3 µs。fc2 在八个 XCD 的最晚完成时刻之差（28 层中位数）从 11.2 降至 0.22 µs。两种配置的三个投影累计 worker 时间相近，但全开时工作区间更集中。整图计算描述符减少 45.1%，实际 worker 区间减少 28.2%。

**MLP 的收益与代价。** 全开时 fc1 的单层跨度比编入但关闭短（290.9 → 243.9 µs），仍长于普通版的 183.5 µs。普通版 GELU 的首个 worker 在 fc1 最后一个 worker 结束前 37.2 µs 就能开始，全开时这个重叠窗口缩至 7.7 µs（28 层中位数）。因此，较粗的分片压缩了分派量，也减少了一部分算子间流水。B1 仅开 QKV 或仅开 MLP，相对编入但关闭分别节省 3.61 和 4.31 ms；编入但关闭本身比普通版慢 4.65 ms。两个开关一起节省 7.87 ms，才让整网明显快过普通版。B4 单开 MLP 与普通版只差 0.06 ms，七次样本的范围重叠。

**调度器在哪一段节省时间。** 另做三轮独立的 scheduler-only 测量，关闭 worker 探针。在每个物理 XCD 记录计数扫描开始、入队开始、入队结束三个硬件时间戳。下表前两列先取每轮最慢 XCD 的时间，再取三轮中位数；完整窗口从所有 XCD 中最早的扫描开始到最晚的入队结束。入队与 worker 执行并发，这些时间不能直接加到去噪延迟上。

| 配置 | 依赖计数扫描，ms | 入队，ms | 八个 XCD 完整分派窗口，ms |
| --- | ---: | ---: | ---: |
| 普通 | 10.73 | 19.06 | 29.32 |
| 编入 gang，均关闭 | 13.39 | 28.08 | 41.27 |
| QKV + MLP | 7.65 | 17.81 | 25.87 |

编入但关闭时，调度器要在全部普通描述符上执行支持 gang 的扫描和入队路径。全开把投影的许多独立描述符合并为八个广播描述符，最慢 XCD 的计数扫描由 13.39 降至 7.65 ms，入队由 28.08 降至 17.81 ms。结合 worker 时间线，这两项实测都支持分派工作减少、部分投影更早完成。三个投影的累计 worker 时间没有同比下降。[普通调度时戳](dispatch-plain/result.json) · [编入但关闭](dispatch-compiled/result.json) · [全开](dispatch-both/result.json)

上述物理时间线和调度器探针均针对 batch 1。batch 4 的结论来自完整去噪前向计时与输出验证。实验没有采集 L2 命中率或 HBM 流量，时间线可用于说明分片归属、入队量和任务重叠的变化。

逐策略目录还包含 `trace-0-1.npz` 的原始区间、`trace-nodes.npz` 的描述符映射、`xcd.csv.gz` 的逐算子/逐 XCD 汇总和编译产物寄存器元数据。[普通时间线](trace-plain/xcd.csv.gz) · [仅 QKV](trace-qkv/xcd.csv.gz) · [仅 MLP](trace-mlp/xcd.csv.gz) · [全开](trace-both/xcd.csv.gz) · [编入但关闭](trace-compiled/xcd.csv.gz)

## 复跑

在已配置的 Fleet ROCm 容器中运行下列命令，提供官方 checkpoint 与一个新输出目录。脚本顺序执行十组无探针计时、五组独立的 B1 worker 时间线和三组 B1 调度器探针，之后检查所有输出并生成汇总与图。[运行脚本](../../../experiments/run_mi300x_dit_gang.sh)

```bash
source /shared-docker/fleet-runs/env
cd "$MIRAGE_HOME"
python setup.py build_ext --inplace --force
bash experiments/run_mi300x_dit_gang.sh /shared-docker/dit/DiT-XL-2-256x256.pt /shared-docker/fleet-runs/dit-gang-repeat
```
