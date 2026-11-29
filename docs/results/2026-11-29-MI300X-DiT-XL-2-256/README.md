# Fleet 在 MI300X 上的 DiT-XL/2-256 去噪 megakernel

Fleet 将一次完整的 `model(x_t, t, y)` 编成一张持久化任务图，包括输入嵌入、28 个 DiT block、最终调制与投影，以及 unpatchify。用官方 FP32 权重在一张 MI300X VF 上复现，batch 1 和 4 都通过了与官方 PyTorch 的数值对照。这个基线采用普通 worker 分发和 FP32 MFMA，供后续 chiplet 调度实验复用。[Fleet 构图](../../../demo/dit/denoiser.py) · [设备端算子](../../../include/mirage/persistent_kernel/tasks/mi300/dit_mi300.cuh) · [官方模型](https://github.com/facebookresearch/DiT/blob/ed81ce2229091fd4ecc9a223645f95cf379d582b/models.py)

同一张 MI300X 上的 BF16 权重、BF16 激活与 FP32 累加版本另有完整对照，包括 batch 1、4 的前向耗时和 8 步采样误差。[BF16 性能与采样对照](../2026-11-29-MI300X-DiT-BF16/README.md)

## 实现与移植

- 去噪器输入是 `[B,4,32,32]` 的 latent、逐图 timestep 和 ImageNet 类别 ID。2×2 patch 生成 256 个 token。任务图包含 timestep 正弦嵌入、两层条件 MLP、类别查表、学习到的 AdaLN 参数、LayerNorm（ε=10⁻⁶）、带 bias 的线性层、tanh 近似 GELU 和两条门控残差。位置嵌入和各层参数直接从原 checkpoint 加载。末端按官方顺序重排成 `[B,8,32,32]`，前四通道预测噪声，后四通道供采样器计算方差。
- 每个 attention 头有 72 个通道，共 16 头。每个 attention 任务处理同一图像、同一头的四个 query，每个 query 访问全部 256 个 key/value。线性层直接调用 gfx942 的 `16×16×4` FP32 MFMA。batch 4 时，大投影将一个任务的行数由 16 增至 32，满足 Fleet 每个算子 4096 个 thread block 的上限。
- batch 4 的整图有 501,548 个计算任务。普通 AMD 调度会预先按 worker 轮转入队，原来每个 worker 固定 1024 项的环形队列无法容纳本图一次完整预分发。普通 AMD 编译路径现在按任务数与 worker 数计算容量下限，并留出控制项。本例每个 worker 分配 1697 项。[描述符与任务注册](../../../src/kernel/task_register.cc) · [持久化 runtime](../../../include/mirage/persistent_kernel/persistent_kernel.cuh)
- 去噪网络中的运算全部由 Fleet worker 执行。该 ROCm runtime 分别启动 scheduler 和 worker 内核。每步的输入检查、向固定缓冲区复制输入、CFG 合成以及扩散采样更新在图外。生成入口会复用输出缓冲区，保存多次输出时应调用 `.clone()`。

## 与官方模型的对照

平台为 AMD Instinct MI300X VF（gfx942，304 CU），296 个 worker 和 8 个 scheduler。PyTorch 2.12.0+rocm7.14.0，HIP 7.14.60850，timm 0.9.16。两端均用 FP32，参考端关闭 TF32。官方代码版本为 `ed81ce2229091fd4ecc9a223645f95cf379d582b`，原始权重 SHA-256 为 `9ec1876e4c03471bca126663a30e2d1b20610b6d2f87850a39a36f25cc685521`。[官方下载入口](https://github.com/facebookresearch/DiT/blob/ed81ce2229091fd4ecc9a223645f95cf379d582b/download.py)

表中为固定输入下整个张量的相对 L2。前向验收对每张图单独计算误差，以最大值小于 10⁻⁴ 为通过标准，同时测试了修改最后一个 patch 的第二组输入。batch 1 使用 timestep 724、类别 207，batch 4 使用 timestep `[724,415,103,999]`、类别 `[207,360,1000,1000]`，其中 1000 是无条件标签。

| 实际 batch | Block 0 | Block 13 | Block 27 | 噪声通道 | 方差通道 | 去噪前向中位数 |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 4.23×10⁻⁷ | 3.81×10⁻⁷ | 1.15×10⁻⁶ | 7.85×10⁻⁷ | 2.67×10⁻⁶ | 55.81 ms |
| 4 | 5.56×10⁻⁷ | 5.88×10⁻⁷ | 1.50×10⁻⁶ | 8.97×10⁻⁷ | 1.41×10⁻⁶ | 206.36 ms |

计时在已加载权重、已编译、已准备输入之后进行，GPU event 包围整图调用，预热后取七次样本的中位数。batch 1 的范围为 53.16–57.19 ms，batch 4 为 201.73–210.00 ms。固定 latent、timestep、类别和两端完整输出均已保存。[batch 1 数据](batch1.json) · [batch 4 数据](batch4.json) · [batch 1 张量](batch1.safetensors) · [batch 4 张量](batch4.safetensors)

**双向 attention。** 对最后一个 2×2 patch 的四个 latent 通道加 1，直接比较第一个 query 在输出投影前的 attention 向量。batch 1 的变化量范数为 Fleet 0.13814732、官方 0.13814719，两端变化量的相对 L2 为 2.05×10⁻⁵。首个 query 确实读取到了后方 patch。[首个 block 单独构图实测](block0.json)

**八步采样。** 使用官方 `create_diffusion("8")` 和祖先采样循环，固定起始 latent，逐步随机数种子为 79。CFG 为 4.0，两张条件图与其无条件副本组成实际网络 batch 4，沿用官方仅对前三个通道施加 guidance 的约定。八步全通过逐样本相对 L2 小于 10⁻³ 的轨迹门限。最终 latent 整批相对 L2 为 1.83×10⁻⁶，八步中最差的单样本误差为 9.28×10⁻⁵。一次预热后的采样循环含随机噪声、CFG、八次 Fleet 前向和同步，墙钟时间为 1.643 s，终点为 latent。[逐步误差](batch4.json) · [官方采样器](https://github.com/facebookresearch/DiT/tree/ed81ce2229091fd4ecc9a223645f95cf379d582b/diffusion)

## batch 1 的 XCD 时间线

独立运行用硬件时钟记录每个 worker 的起止时间与物理 XCD ID，覆盖 141,515 个 DiT 任务及全部八个 XCD，并检查开启记录后输出逐位一致。28 个 block 中，MLP 两次投影各占累计 worker 执行时间的约 24.8%，attention 本身占 19.4%，QKV 投影占 19.3%。各 XCD 分担约 1211–1217 worker-ms。这里按并行 worker 累加时间，等待入队、依赖及图启动时间均不计入该分母。[逐算子/XCD 时间窗口](xcd.csv.gz) · [原始时间戳](trace-0-1.npz) · [任务编号到算子的映射](trace-nodes.npz) · [采集结果](trace.json)

![第 13 层 worker 时间线与全模型八个 XCD 的工作量](xcd.png)

## 复跑

在已配置 Fleet 的 ROCm 容器执行。以下命令使用新的 JIT 目录，检查输出保存为当前目录的 `result.json`，完整前向另存 `forward.safetensors`。验证脚本依赖官方模型和 timm；Fleet 去噪器只需原 checkpoint 的 state dict。[验证程序](../../../experiments/check_mi300x_dit.py)

```bash
source /shared-docker/fleet-runs/env
cd "$MIRAGE_HOME"
python setup.py build_ext --inplace --force
pip install --no-deps timm==0.9.16
run=$(mktemp -d)
git clone https://github.com/facebookresearch/DiT.git "$run/official"
git -C "$run/official" checkout ed81ce2229091fd4ecc9a223645f95cf379d582b
curl -fL https://dl.fbaipublicfiles.com/DiT/models/DiT-XL-2-256x256.pt -o "$run/dit.pt"
check="$MIRAGE_HOME/experiments/check_mi300x_dit.py"
args=(--official "$run/official" --checkpoint "$run/dit.pt")
mkdir -p "$run"/{block,b1,b4,trace}
(cd "$run/block" && python "$check" "${args[@]}" --layers 1)
(cd "$run/b1" && python "$check" "${args[@]}")
(cd "$run/b4" && python "$check" "${args[@]}" --batch 4 --sample-steps 8)
python "$MIRAGE_HOME/experiments/mixtral_performance/prepare_trace.py" "$MIRAGE_HOME" "$run/trace-jit"
(cd "$run/trace" && MIRAGE_ROOT="$run/trace-jit" python "$check" "${args[@]}" --trace)
python "$MIRAGE_HOME/experiments/plot_mi300x_dit.py" "$run/trace"
```
