# DiT-XL/2-512 在 MI300X 上的 BF16 去噪与 gang 调度

同一张 MI300X 上，512 版 batch 1 的最快策略是 QKV 与 MLP 全开，294.68 ms。batch 4 的最快策略是普通调度，1081.24 ms。此前 256 版两个 batch 均由全开取得最低延迟。两个分辨率各自的策略排名来自同一实例内的对比，两次实验使用不同实例。[512 版逐策略汇总](comparison.json) · [256 版实测](../2026-11-30-MI300X-DiT-gang-profiling/README.md)

八步采样实验沿用这份权重和归档输入，给出从初始 latent 到最终 latent 的墙钟延迟，并跟踪每个条件样本与 PyTorch 的差异。[DiT-512 八步采样与端到端计时](../2026-11-30-MI300X-DiT-512-sampling/README.md)

## 完整去噪延迟

| 配置 | batch 1 中位数（范围），ms | batch 4 中位数（范围），ms |
|---|---:|---:|
| 全普通，未编入 gang | 307.14（305.15–307.89） | 1081.24（1074.77–1087.31） |
| 编入 gang，两个开关都关闭 | 325.64（324.23–326.40） | 1123.11（1117.52–1131.24） |
| 仅 QKV | 307.34（306.58–309.92） | 1110.13（1100.72–1114.27） |
| 仅 MLP | 310.60（309.57–310.97） | 1102.96（1099.71–1114.75） |
| QKV 与 MLP 全开 | 294.68（293.80–296.40） | 1142.08（1136.65–1148.87） |

batch 1 全开比普通版少 12.46 ms（−4.06%），比编入但关闭少 30.96 ms（−9.51%）。batch 4 全开比普通版多 60.84 ms（+5.63%），比编入但关闭多 18.97 ms（+1.69%）。只考虑编入 gang 的四种构建，batch 4 的最低中位数出现在仅 MLP 配置。仅 MLP 和仅 QKV 的样本范围重叠。[普通 B1](b1-plain/result.json) · [全开 B1](b1-both/result.json) · [普通 B4](b4-plain/result.json) · [全开 B4](b4-both/result.json)

全开将 B1 的整图任务描述符数量从 492,253 降至 299,389，B4 从 1,009,774 降至 784,654。B4 的延迟仍然上升。后续的 B4 时间线将主要回退定位在 QKV 全部完成至 attention 全部完成的区间，28 层合计增加 63.49 ms。[各配置任务数](task-counts.json) · [B4 物理 XCD 时间线与阶段计时](../2026-11-30-MI300X-DiT-512-B4-XCD/README.md)

五种策略在固定输入与扰动输入上均和当轮普通版逐元素 BF16 位相同，每次计时结束也检查了固定输出。两种 batch 各自的 `ref-b*/forward.safetensors` 保存了输入与普通 Fleet、官方 PyTorch 输出。逐策略的 `outputs.safetensors` 保存了两个测试输入的输出。[逐组核对记录](comparison.json)

## 比较口径

一次调用从 `[B, 4, 64, 64]` latent、timestep 和类别出发，经过 patch 嵌入、28 个 block、最终投影和 unpatchify，输出 `[B, 8, 64, 64]`。每幅图有 1024 个图像 token。权重与激活为 BF16，矩阵乘用 FP32 累加。QKV 开关控制各层的 QKV 投影，MLP 开关同时控制 fc1 和 fc2。普通配置用不含 gang 的 worker 编译，编入关闭配置保留 gang 支持并实际执行普通任务。[构图](../../../demo/dit/denoiser.py) · [256 版基线](../2026-11-30-MI300X-DiT-gang-profiling/README.md)

平台是单张 AMD Instinct MI300X VF，gfx942，304 CU，296 个 worker 和 8 个 scheduler。PyTorch 2.12.0+rocm7.14.0，HIP 7.14.60850，timm 0.9.16。使用官方 512 版 checkpoint，SHA-256 为 `21eb44f14a72d7476b0e29a1c1cb78ec0f311c98740351952b0a0ba681513510`。每个 batch 的每种策略都在独立进程和 JIT 目录运行。输入预置在 GPU 缓冲区，用 GPU event 包围 `model.mpk()`，同步后检查输出。沿用 256 版的运行顺序，9 次计时舍弃前 2 次，报告后 7 次的中位数与最小–最大范围。计时边界是单次去噪前向。权重加载、JIT、CFG、扩散更新和 VAE 均位于计时区间外。[官方权重](https://dl.fbaipublicfiles.com/DiT/models/DiT-XL-2-512x512.pt) · [官方参考实现](https://github.com/facebookresearch/DiT/blob/ed81ce2229091fd4ecc9a223645f95cf379d582b/models.py) · [计时程序](../../../experiments/benchmark_mi300x_dit_gang.py)

## 与 PyTorch 的数值对照

在相同 latent、timestep 和类别上运行同精度官方模型。下表先对每张图分别计算相对 L2，再报告每个 batch 中的最大值。固定种子为 314。第二组输入只把最后一个 2×2 patch 的四个通道加 1，重复整网检查。两组输入的首层 attention、block 0/13/27、噪声预测和学习方差均通过逐样本 5% 门限。[B1 检查](ref-b1/result.json) · [B4 检查](ref-b4/result.json) · [B1 输出张量](ref-b1/forward.safetensors) · [B4 输出张量](ref-b4/forward.safetensors)

| 输入与 batch | 首层 attention | Block 0 | Block 13 | Block 27 | 噪声通道 | 方差通道 |
|---|---:|---:|---:|---:|---:|---:|
| 固定，1 | 0.0502% | 0.0254% | 0.2906% | 0.4163% | 0.2565% | 1.1968% |
| 扰动，1 | 0.0530% | 0.0571% | 0.2990% | 0.4120% | 0.2606% | 1.3063% |
| 固定，4 | 0.0576% | 0.0458% | 0.5268% | 1.1259% | 0.7878% | 1.9926% |
| 扰动，4 | 0.0585% | 0.0404% | 0.6054% | 1.1681% | 0.8231% | 2.0832% |

最后一个 patch 的扰动使首个 query 的 attention 输出发生变化。B1 的变化量范数为 Fleet 0.09875、PyTorch 0.09903，B4 分别为 0.14580 和 0.14565。5% 门限施加于各完整中间张量和去噪输出。BF16 扰动差向量沿用 256 的非零响应判定，其相对 L2 在 B1 为 4.18%，B4 的最大单图值为 19.12%。[验证程序](../../../experiments/check_mi300x_dit.py)

## 1024 个 token 的实现

- 构图从 checkpoint 的位置嵌入读取 token 数，PyTorch 对照入口用 `--image-size 512` 检查该尺寸。patch 和 unpatch 的设备端索引采用真实 latent 边长 64。
- 每个 attention 任务仍由 256 个线程执行。每个 query 遍历四组 256 个 key，在组间保留 softmax 最大值、分母和加权 value 的累加量。B1、B4 的每个任务分别处理同一头的 4、16 个 query。普通线性投影按形状增加每个任务的行数，使每个算子的网格不超过 Fleet 的 4096 个线程块。[设备端实现](../../../include/mirage/persistent_kernel/tasks/mi300/dit_mi300.cuh)
- gang 投影将每幅图划分为 8 个连续的 128-token 分片，按物理 XCD 指定归属。每个分片的 tile 数和跨 batch 的图像步长都随 token 数变化。普通与 gang 投影共用带 bias 的 MFMA 计算和 BF16 写回。[tile 数生成](../../../src/kernel/graph.cc) · [JIT 特化参数](../../../src/kernel/task_register.cc)
- 在 512 输入上单独回放 patch 投影，官方 BF16 Conv2d 在 B1 更接近“点积舍入后加 bias”，B4 更接近“点积截断后加 bias”。对同一输入，两种 batch 采用相应规则重建官方输出，整张张量的相对 L2 均低于 10⁻⁶。[回放程序](check_patch_rounding.py) · [结果](patch-check.json)

## 256 版回归

用同一份改动和旧版归档输入在新实例重新编译 256 版全开策略。B1 固定输入、条件及无条件输入共三组，B4 固定输入和采样输入共两组，八通道 BF16 输出均与之前发布的 256 版对应张量逐位相同。[256 回归记录](regression256.json)

## 复跑

仓库采用 `fix/mi300x-moe-baseline` 分支。按已有的 [MI300X 容器构建说明](../2026-11-28-MI300X-MoE-baseline.md) 准备 gfx942 环境，安装 timm 0.9.16，重新编译改过的 C++ 扩展，然后运行下列命令。运行脚本会创建新的输出目录并顺序执行两组官方对照和十组策略计时。[运行脚本](../../../experiments/run_mi300x_dit512.sh)

```bash
source /shared-docker/fleet-runs/env
cd "$MIRAGE_HOME"
cmake --build build -j8
python setup.py build_ext --inplace --force
git clone https://github.com/facebookresearch/DiT.git /shared-docker/official-dit
git -C /shared-docker/official-dit checkout ed81ce2229091fd4ecc9a223645f95cf379d582b
curl -fL https://dl.fbaipublicfiles.com/DiT/models/DiT-XL-2-512x512.pt -o /shared-docker/DiT-XL-2-512x512.pt
bash experiments/run_mi300x_dit512.sh /shared-docker/DiT-XL-2-512x512.pt /shared-docker/official-dit /shared-docker/dit512-repeat
```
