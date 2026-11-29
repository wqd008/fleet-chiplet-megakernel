# DiT-XL/2-256 在 MI300X 上的 BF16 性能与采样对照

完整 28 层去噪网络采用 BF16 权重与激活、FP32 累加。在实际网络 batch 1 和 4 下，固定输入的噪声预测与学习方差均通过同精度 PyTorch 对照。按下文逐样本 5% 的标准，八步自由采样在 B1 和 B4 下均有超限样本。两种精度都使用 Fleet 的普通 worker 调度。加速比比较两种精度的整图实现。[同机对比与逐样本结果](comparison.json) · [FP32 原始报告](../2026-11-29-MI300X-DiT-XL-2-256/README.md)

QKV 和 MLP 投影的物理 XCD 调度已有单独的五组对照，含逐位验证与 worker 时间线。[BF16 chiplet 调度对照](../2026-11-30-MI300X-DiT-gang-profiling/README.md)

## 去噪前向性能

| 实际网络 batch | 本轮 FP32 中位数（七次范围），ms | BF16 中位数（七次范围），ms | FP32 / BF16 | FP32 → BF16 图像/秒 |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 54.81（53.91–56.05） | 44.93（44.45–45.05） | 1.22× | 18.2 → 22.3 |
| 4 | 201.08（197.96–204.25） | 151.06（150.02–151.82） | 1.33× | 19.9 → 26.5 |

GPU event 包围一次已编译的 `fleet.mpk()`。固定输入预先放入缓冲区，九次测量丢弃最初两次，表中吞吐按实际网络 batch 除以前向中位数计算。图像/秒表示一次网络调用处理的 latent 数。JIT 编译、搬入输入、CFG、扩散调度和 VAE 均在此前向计时范围之外。历史 FP32 中位数分别为 55.81 和 206.36 ms；加速比采用上表同轮 FP32 实测。四组七次原始样本随结果存档。[B1 BF16](b1-bf16/result.json) · [B1 FP32](b1-fp32/result.json) · [B4 BF16](b4-bf16/result.json) · [B4 FP32](b4-fp32/result.json)

## 28 层同精度对照

检查点为官方 DiT-XL/2-256，原始 FP32 文件 SHA-256 为 `9ec1876e4c03471bca126663a30e2d1b20610b6d2f87850a39a36f25cc685521`。两端从同一 checkpoint 转为目标 dtype。网络输入 latent、嵌入、隐状态、投影输出均以 BF16 存储；timestep 正弦函数、归约和乘加按 FP32 计算，类别 ID 使用整数。PyTorch 第一层 timestep MLP 之前显式将正弦特征转为 BF16，并关闭 GEMM 中允许使用 BF16 归约部分和的选项。采样器的状态和随机噪声沿用官方 FP32 实现。实测 GPU 为 AMD Instinct MI300X VF，304 CU，296 个 worker、8 个 scheduler，PyTorch 2.12.0+rocm7.14.0、HIP 7.14.60850、timm 0.9.16。[环境](environment.json) · [构图](../../../demo/dit/denoiser.py) · [HIP 实现](../../../include/mirage/persistent_kernel/tasks/mi300/dit_mi300.cuh) · [官方模型](https://github.com/facebookresearch/DiT/blob/ed81ce2229091fd4ecc9a223645f95cf379d582b/models.py)

下表为固定输入、同精度 PyTorch 参考下的**最大单样本相对 L2**，即每张图先算 `||Fleet − PyTorch||₂ / ||PyTorch||₂`，再取最大值。预先选用 5% 作为本次 BF16 前向和采样的工程验收门限。FP32 沿用前向 0.01%、轨迹 0.1% 门限。固定 latent 种子为 314，B1 的 timestep / 类别为 724 / 207，B4 的 timestep 为 [724,415,103,999]、类别为 [207,360,1000,1000]。另将最后一个 2×2 patch 加 1，复查全图并检查第一个 query 的 attention 响应。该 BF16 扰动检查要求两端首个 query 的响应非零，变化量之间的误差另行记录。

| BF16 实际 batch | block 0 | block 13 | block 27 | 噪声 ε | 学习方差通道 |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 0.007% | 0.216% | 0.312% | 0.229% | 0.783% |
| 4 | 0.029% | 0.383% | 1.102% | 0.620% | 1.112% |

## 八步 CFG 自由采样

使用官方 `create_diffusion("8")` 祖先采样器，CFG=4.0，按官方实现对前三个噪声通道做 guidance。两端初始 latent、逐步随机数种子 79、类别与时间表相同，各自将上一步生成的 latent 输入下一步。B1 为同一张条件图先后做条件与无条件去噪，每步实际调用网络两次。B4 一次前向包含两张条件图及两个无条件副本。下表报告每步最差单样本误差，其中条件样本对应最终取出的图像 latent。完整轨迹中的样本顺序与类别随原始张量保存。[B1 轨迹](b1-bf16/trajectory.safetensors) · [B4 轨迹](b4-bf16/trajectory.safetensors) · [官方采样器](https://github.com/facebookresearch/DiT/tree/ed81ce2229091fd4ecc9a223645f95cf379d582b/diffusion)

| 步 | 原模型 timestep | B1 BF16 | B4 BF16 | B1 FP32 | B4 FP32 |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 999 | 3.18% | 3.20% | 0.0012% | 0.0012% |
| 2 | 856 | 5.51% | 5.60% | 0.0010% | 0.0011% |
| 3 | 714 | 4.85% | 4.97% | 0.0008% | 0.0009% |
| 4 | 571 | 4.06% | 4.33% | 0.0007% | 0.0007% |
| 5 | 428 | 4.47% | 4.06% | 0.0016% | 0.0019% |
| 6 | 285 | 8.56% | 6.56% | 0.0045% | 0.0050% |
| 7 | 143 | 19.13% | 9.53% | 0.0089% | 0.0093% |
| 8 | 0 | 19.14% | 9.53% | 0.0089% | 0.0093% |

B1 有 4/8 步、B4 有 4/8 步满足 5% 门限。最后一步各样本误差分别为 B1 **19.14% / 0.49%**，B4 **9.53% / 5.27% / 0.46% / 0.39%**。各 batch 的前半部分为条件样本。若先合并全部样本再算相对 L2，终点只得到 B1 0.54%、B4 0.43%，会掩盖条件样本上的偏差。以 B1 为例，官方终点的条件 latent 范数为 46.65，无条件副本则为 3842.10，后者主导了整批分母。两组 FP32 均通过八步对照。单次完整采样循环的同步墙钟计时，B1 为 FP32 899.42 ms、BF16 726.93 ms；B4 为 FP32 1623.69 ms、BF16 1219.74 ms。墙钟含 CFG、随机噪声、扩散更新和输入准备，仅作参考。

后续同输入回放确认，两种 batch 均在第 2 步（t=856）首次超限。把该步入口重置为官方 latent 后，三个条件样本的单步更新误差为 2.53%–2.75%；让 PyTorch 接手 Fleet 的第 1 步输出，三个条件样本仍全部越线。[前两步的 CFG 与采样更新归因](sampling-attribution/README.md)

## 差异定位

对第 0 层录下 Fleet 的操作数，用同一张量调用 PyTorch 单算子，避免把前序误差算在后续算子上。以下为 B1、t=724、类别 207 的相对 L2。另两个条件（t=999，类别 207 / 1000）的逐算子数据也已归档。[初版回放](diagnostics/initial-replay.json) · [修正舍入后的回放](diagnostics/rounding-fix-replay.json) · [最终回放](diagnostics/final-replay.json)

| 同输入比较 | 初版 | 最终 | 实现变化 |
| --- | ---: | ---: | --- |
| patch 投影 vs 官方 Conv2d | 0.2876% | 0.0000% | B1 的 2×2 卷积点积按最近值写回 BF16，再加 bias |
| 第一处 AdaLN 调制 | 0.2968% | 0.0017% | 分别保留归一化、1+scale 和乘法结果的 BF16 舍入 |
| 第一条门控残差 | 0.2752% | 0.0000% | 先将门控乘积舍入到 BF16，再加回残差 |
| 双向 attention vs 默认 SDPA | 0.1332% | 0.0018% | 每 64 个 key 维护在线最大值与归一化分母，P×V 的指数输入舍入为 BF16，累加保持 FP32 |

PyTorch profiler 记录了 `aten::_scaled_dot_product_flash_attention`。在相同 Q、K、V 上测试 16、32、64、128 个 key 的在线分块；64 的结果在三个测试条件下均最接近默认后端，因此 Fleet BF16 attention 采用 64-key tile。线性投影的 gfx942 设备码包含 `v_mfma_f32_16x16x16_bf16`，FP32 对照使用 `v_mfma_f32_16x16x4_f32`。每组设备二进制 SHA-256 与指令静态计数一同归档。[BF16 指令](b1-bf16/isa.txt) · [FP32 指令](b1-fp32/isa.txt)

B4 还有一个独立的 patch 投影问题。PyTorch 调用 MIOpen 的 NHWC BF16 IGEMM。在固定 B4 输入上，用最近值舍入点积后再加 bias，输出与官方卷积的相对 L2 为 0.413%；改为保留 FP32 点积的高 16 位再加 bias 后，独立 PyTorch 重建将此误差降到 0.000071%。B1 上最近值舍入匹配，截断则带来 0.411% 误差。Fleet 只在测得该行为的 B4 patch 投影上启用截断，其他线性层继续用 FP32 累加并在写回时舍入。这项特化对应本报告的形状和 ROCm 后端，换库版本或卷积算法时应重新回放 patch 投影。[卷积内核名与候选对照](diagnostics/patch-conv.json) · [B4 修正前完整输出检查](diagnostics/b4-before-patch-fix-result.json)

对整张图再做同输入回放，覆盖 320 个算子输出，含全部 28 个 block、最终调制、投影与 unpatchify。B1 三组条件的最大算子相对 L2 为 **0.0484%**；B4 两组条件的最大值为 **0.0165%**。这里逐算子以整张输出张量计算，patch 投影使用官方 Conv2d 作参考。逐步采样仍能积累误差；这些回放只覆盖列出的输入。B1 最终重编前后的固定输出和完整轨迹逐位相同。[B1 全图回放](diagnostics/full-b1-replay.json) · [B4 全图回放](diagnostics/full-b4-replay.json) · [B1 重复性检查](diagnostics/b1-repeat.txt)

另外做了两组数值对照。

- **固定每步输入。** 将官方轨迹的 latent 和 timestep 同时喂给两端，排除前几步自由采样的误差反馈。八步中 CFG 后噪声预测的最大单样本误差分别为 B1 6.20%、B4 6.22%。同样比较学习方差分别为 1.53%、1.49%。[B1 逐步同输入误差](b1-bf16/result.json) · [B4 逐步同输入误差](b4-bf16/result.json)
- **仅切换 PyTorch 的 attention 后端。** 同一个 BF16 模型、同一 seed，将默认 Flash SDPA 切换为 PyTorch math SDPA，其余计算不变。八步终点的最差单样本误差达到 B1 26.94%、B4 35.57%。这表明该短步数 CFG 测例会放大低精度算子之间的数值差异。此对照量化了敏感性，单独使用它无法将 Fleet 的每一处剩余偏差都归因于舍入。[B1 对照](b1-control/control.json) · [B4 对照](b4-control/control.json)

## 复跑

在[原 FP32 实验环境](../2026-11-29-MI300X-DiT-XL-2-256/README.md)中，固定官方代码至 `ed81ce2229091fd4ecc9a223645f95cf379d582b`，并将 `OFFICIAL` 和 `CKPT` 指向该 checkout 和 checkpoint 的绝对路径。在 Fleet 仓库重新构建原生 task 注册后，每个组合使用独立的 JIT 目录。脚本先写结果和张量，再按验收结果返回退出码。下方循环保留每组结果，以便检查未通过项。

```bash
source /shared-docker/fleet-runs/env
(cd "$MIRAGE_HOME" && python setup.py build_ext --inplace --force)
run=$(mktemp -d)
common=(--official "$OFFICIAL" --checkpoint "$CKPT")
for b in 1 4; do
  for pair in bf16:bfloat16 fp32:float32; do
    dir="$run/b$b-${pair%:*}"
    mkdir -p "$dir"
    (cd "$dir" && python "$MIRAGE_HOME/experiments/check_mi300x_dit.py" \
      "${common[@]}" --dtype "${pair#*:}" --batch "$b" --sample-steps 8) || echo "Inspect $dir/result.json"
  done
  dir="$run/b$b-control"
  mkdir -p "$dir"
  (cd "$dir" && python "$MIRAGE_HOME/experiments/control_mi300x_dit_attention.py" \
    "${common[@]}" --inputs "$run/b$b-bf16/forward.safetensors")
done
for b in 1 4; do
  mkdir -p "$run/replay$b"
  (cd "$run/replay$b" && python "$MIRAGE_HOME/experiments/replay_mi300x_dit.py" \
    "${common[@]}" --batch "$b" --layers 28 --inputs "$run/b$b-bf16/forward.safetensors")
done
python "$MIRAGE_HOME/experiments/summarize_mi300x_dit_precision.py" "$run" > "$run/comparison.json"
```
