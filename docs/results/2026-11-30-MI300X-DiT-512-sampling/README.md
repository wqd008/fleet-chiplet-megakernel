# DiT-XL/2-512 在 MI300X 上的八步采样与端到端延迟

在单张 MI300X 上，28 层 DiT-XL/2-512 的 BF16 去噪器接入官方八步采样循环后，普通调度和 QKV、MLP 全开 gang 在每一步都生成逐位相同的 latent。相对同精度 PyTorch，三个条件样本都在第 2 步首次超过预设的 5% 相对 L2 门限。调度等价性通过，跨实现的自由采样轨迹未通过该门限。[逐步误差与调度对照](summary.json)

## 从初始 latent 到最终 latent 的耗时

| 网络 batch | 每轮生成的条件 latent 数 | 实现 | 八步中位数（s） | 七次范围（s） | 条件 latent/s |
| ---: | ---: | --- | ---: | ---: | ---: |
| 1 | 1 | Fleet 全普通 | 4.894 | 4.874–4.898 | 0.204 |
| 1 | 1 | Fleet QKV + MLP 全开 | 4.742 | 4.734–4.750 | 0.211 |
| 1 | 1 | 官方 PyTorch | 0.177 | 0.176–0.183 | 5.663 |
| 4 | 2 | Fleet 全普通 | 8.690 | 8.680–8.694 | 0.230 |
| 4 | 2 | Fleet QKV + MLP 全开 | 9.145 | 9.128–9.156 | 0.219 |
| 4 | 2 | 官方 PyTorch | 0.187 | 0.187–0.189 | 10.681 |

全开 gang 相对普通调度，B1 延迟降低 **3.10%**，B4 增加 **5.24%**。这与此前单次去噪前向的排名一致。单次前向的 B1 从 307.14 降至 294.68 ms，B4 从 1081.24 增至 1142.08 ms。此前 B4 的 XCD 时间线显示，全开时四张图共用一个 QKV 完成事件，attention 等待增加。本次直接计时了含 CFG 和采样器的完整循环。官方 PyTorch 在这组形状下用时更短，B1 的最快 Fleet 配置用时是 PyTorch 的 26.9 倍，B4 是 46.4 倍。[单次去噪与五组消融](../2026-11-30-MI300X-DiT-XL-2-512/README.md) · [B4 的物理 XCD 时间线](../2026-11-30-MI300X-DiT-512-B4-XCD/README.md)

B1 每步串行调用两次单图网络，分别计算条件和无条件预测，八步共 16 次前向，生成一个条件 latent。B4 每步一次前向同时处理两个条件行和两个无条件行，八步共 8 次前向，生成两个条件 latent。吞吐按实际条件 latent 数除以该轮中位耗时计算。[B1 普通](b1-plain/result.json) · [B1 全开](b1-both/result.json) · [B1 PyTorch](b1-official/result.json) · [B4 普通](b4-plain/result.json) · [B4 全开](b4-both/result.json) · [B4 PyTorch](b4-official/result.json)

所有输入已在 GPU 就绪。每轮在同步 GPU 后开始墙钟计时，执行官方 `p_sample_loop`，在最终 FP32 latent 就绪并同步 GPU 后停表。计入去噪器调用、输入缓冲区拷贝、CFG、高斯噪声生成和八次采样更新。权重加载、JIT、初始输入准备、VAE 解码和图像写盘均在边界外。每组独立进程完成 2 次预热和 7 次测量，每轮结束后验证最终 latent 与该实现的自由轨迹末步相等。性能测量使用原有 Fleet worker 构建，保留其内置日志输出，关闭逐步数值采集和 XCD 时间线采集。[计时程序](../../../experiments/benchmark_mi300x_dit_sampling.py)

## 第几步开始偏离 PyTorch

表中每个数表示一张条件图的自由轨迹相对 L2。两端从同一份 FP32 初始 latent 和逐步噪声出发，此后各自使用上一步的输出。第 2 步的原模型 timestep 为 856。B4 两张图早期误差接近，第 8 步分别达到 20.03% 和 8.65%。所有无条件辅助行在八步中均低于 5%。[完整逐样本记录](summary.json)

| 网络 batch / 类别 | 第 1 步 | 第 2 步 | 第 3 步 | 第 4 步 | 第 5 步 | 第 6 步 | 第 7 步 | 第 8 步 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| B1 / 207 | 3.50% | **5.34%** | 4.76% | 5.40% | 7.90% | 10.76% | 13.59% | 13.60% |
| B4 / 207 | 3.44% | **5.30%** | 4.84% | 5.52% | 9.33% | 15.38% | 20.02% | 20.03% |
| B4 / 360 | 3.44% | **5.24%** | 4.97% | 4.27% | 4.08% | 6.07% | 8.65% | 8.65% |

![八步条件 latent 的自由轨迹与同输入回放相对误差](trajectory-errors.png)

每步都把输入重置到官方步首 latent，并使用同一份高斯噪声，可以单独测量当前一步引入的偏差。第 2 步在相同输入上，条件与无条件分支的四通道噪声预测误差为 0.23%–0.24%，官方 CFG 对前三个通道合并后的误差为 1.16%–1.21%。再经官方采样更新，B1 类别 207 的误差为 **2.87%**，B4 类别 207、360 分别为 **2.80% 和 2.83%**。八步的同输入更新全部低于 5%。这表明早期去噪差异经 CFG 放大，并随自由采样的步首输入传播。实验排除了这两种 gang 调度之间的数值差异，尚不能把 Fleet 和 PyTorch 的差异全部归因于某个 BF16 算子的舍入方式。[分支、CFG 与更新的逐步回放](summary.json)

普通与全开各自独立生成轨迹。在两种 batch 的八步中，自由 latent、同输入的原始八通道预测、CFG 输出和单步更新分别按字节比较，四项均完全一致。官方参考的同输入更新也在每一步精确复现其自由轨迹。以上覆盖一个初始种子和两个类别，5% 门限衡量条件 latent 的数值一致性，图像感知质量需要另外评估。[B1 归档张量](b1-trajectories.safetensors.xz) · [B4 归档张量](b4-trajectories.safetensors.xz)

## 实验设置与复跑

使用 DiT-XL/2-512 官方权重，SHA-256 为 `21eb44f14a72d7476b0e29a1c1cb78ec0f311c98740351952b0a0ba681513510`。每图 1024 个 token，28 层，权重与激活 BF16，矩阵乘 FP32 累加，采样状态和高斯噪声 FP32。保存的初始 latent 来自种子 314，逐步噪声种子 79，CFG 系数 4，空类标签 1000。原模型 timestep 依次是 999、856、714、571、428、285、143、0。平台为 AMD Instinct MI300X VF，PyTorch 2.12.0+rocm7.14.0，HIP 7.14.60850。官方 PyTorch 模型使用相同权重、相同网络 batch 和相同 CFG 调用方式。[官方模型与 CFG](https://github.com/facebookresearch/DiT/blob/ed81ce2229091fd4ecc9a223645f95cf379d582b/models.py) · [官方采样器](https://github.com/facebookresearch/DiT/blob/ed81ce2229091fd4ecc9a223645f95cf379d582b/diffusion/gaussian_diffusion.py)

在已编译 gfx942 扩展的 MI300X 容器内，按下列命令运行。脚本要求新的输出目录，以便为每种配置保留独立 JIT 产物。先执行两组 PyTorch 参考，再顺序运行四组 Fleet。计时与轨迹检查完成后，`evidence/` 包含报告使用的原始数据。[运行脚本](../../../experiments/run_mi300x_dit512_sampling.sh) · [汇总与绘图程序](../../../experiments/summarize_mi300x_dit_sampling.py)

```bash
source /shared-docker/fleet-runs/env
cd "$MIRAGE_HOME"
bash experiments/run_mi300x_dit512_sampling.sh \
  /shared-docker/dit512/DiT-XL-2-512x512.pt \
  /shared-docker/official-dit /shared-docker/dit512-sampling-repeat
```

离线复核时，解压对应 batch 的 `.safetensors.xz` 后用 `safetensors.torch.load_file` 读取张量。每种实现的字段名、归档键与 SHA-256 记录在 `summary.json` 的 `archived_tensors` 中。内容相同的张量共用一个归档键。自由轨迹的维度依次为采样步、采样行、通道、高和宽，前半批为条件样本。
