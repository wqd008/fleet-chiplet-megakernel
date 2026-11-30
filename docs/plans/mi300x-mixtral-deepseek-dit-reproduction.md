# Fleet + MI300X 复现计划：Mixtral、DeepSeekMoE 和 DiT

起点为 `fix/mi300x-moe-baseline` 分支的 `c893ed1`。Qwen3-30B-A3B 已在 gfx942 上验证。Mixtral-8x7B-v0.1 和 DeepSeekMoE-16B-base 已完成单层检查、完整 decoder 对照和 batch 1 性能测量。DiT-XL/2-256 也已接入完整去噪网络。[Qwen 正确性基线](../results/2026-11-28-MI300X-MoE-baseline.md) · [Qwen 性能报告](../results/2026-11-28-MI300X-Qwen-MoE-gang-profiling/README.md)

2026-11-29 的后续验证已将 Mixtral 的 32 层 decoder 接入 Fleet。两条 prompt 的普通和 gang W2 生成 ID 均匹配，每种 W2 有 15/16 步通过预设全词表 logits 门限。[完整 decoder 实测与剩余差异](../results/2026-11-29-MI300X-Mixtral-decoder.md)

Mixtral 完整 decoder 的 batch 1 性能基线也已完成。W13 和 W2 可独立选择 gang，五种配置在两条提示各 32 步的完整 logits 逐位一致。仅开 W13 最快，prefill 71.91 ms，decode 76.98 ms/token，端到端 13.00 个新 token/s。第 8 步用 7 行静态图时每层实际调度 3–8 名专家，专门化为 1 行后每层才恰好 2 名。报告保留了两种图的物理 XCD 时间线、与 Transformers 的偏差，以及完整重跑命令。[性能报告与原始测量](../results/2026-11-29-MI300X-Mixtral-gang-profiling/README.md)

DeepSeekMoE-16B-base 已接入第 0 层稠密 FFN 和第 1 层共享/路由 MoE 的单层图。batch 1、8、32 均保留真实输入和官方 PyTorch 对照，路由专家核对了普通、gang 两种 W2。该单层结果为完整 decoder 的逐层验证提供了参照。[DeepSeek 前两层实测及复跑命令](../results/2026-11-29-MI300X-DeepSeekMoE-FFN/README.md)

DeepSeekMoE 完整 28 层 decoder 已在 MI300X 上执行两条 prompt 各 8 步的生成。普通和 gang W2 的固定前缀 logits 逐位一致，均通过 16/16 步全词表门限。质数提示 greedy 全匹配，法国首都提示第 6 步在参考并列的两个候选中分叉。[完整 decoder 实测与分叉诊断](../results/2026-11-29-MI300X-DeepSeekMoE-decoder/README.md)

DeepSeekMoE 完整 decoder 的五组性能对照已完成。两条提示各生成 32 个新 token 时，五组完整 logits 逐位一致。单请求下未编入 gang 的全普通最快，prefill 13.42 ms、decode 12.65 ms/token、端到端 78.44 个新 token/s。已编入 gang 的四组中全开最快，decode 18.49 ms/token。报告给出共享和路由分支的物理 XCD 时间线、按 W2 分片事件计算的汇合等待，以及真正单行图的 top-6 分布。[性能报告、代码入口和原始数据](../results/2026-11-29-MI300X-DeepSeekMoE-gang-profiling/README.md)

DiT-XL/2-256 的 28 层 FP32 去噪前向已在 batch 1、4 与官方 PyTorch 对齐，含非因果 attention 扰动测试、8 步带 CFG 的采样轨迹和八个物理 XCD 的时间线。[DiT 验证结果与复跑入口](../results/2026-11-29-MI300X-DiT-XL-2-256/README.md)

DiT BF16 权重与激活、FP32 累加的 28 层版本也已在 MI300X 实测。batch 1、4 的固定输入前向均通过同精度对照，8 步自由采样仍有条件样本超过 5% 相对 L2 门限。报告附同机 FP32 计时、两种精度的逐步 latent 和逐算子回放。[BF16 性能与采样对照](../results/2026-11-29-MI300X-DiT-BF16/README.md)

DiT-XL/2-256 的 BF16 chiplet 调度对照已覆盖完整 28 层：QKV 与两次 MLP 投影独立启用 gang。两种 batch 均以全开最快，完整去噪前向分别为 42.03 和 137.35 ms；测试输出与普通调度逐位一致。[五组计时与物理 XCD 时间线](../results/2026-11-30-MI300X-DiT-gang-profiling/README.md)

DiT-XL/2-512 的 1024-token、28 层 BF16 去噪前向已在新 MI300X 上完成。batch 1 和 4 通过同精度 PyTorch 对照，五种调度在固定和扰动输入上逐位一致。batch 1 全开最快（294.68 ms），batch 4 全普通最快（1081.24 ms），全开耗时 1142.08 ms。[512 版计时、误差与复跑入口](../results/2026-11-30-MI300X-DiT-XL-2-512/README.md)

DiT-512 的 batch 4 物理 XCD 时间线已完成。三种策略覆盖 28 层、8 个 XCD，复测全普通 1086.44 ms、QKV 与 MLP 全开 1141.52 ms。全开时四张图共用一个 QKV 完成事件，attention 失去按图提前启动的机会。独立 scheduler 观测显示，28 层从 QKV 完成到 attention 完成合计多用 63.49 ms。[三组时间线、原始事件与归因范围](../results/2026-11-30-MI300X-DiT-512-B4-XCD/README.md)

DiT-512 的 BF16 八步采样与到最终 latent 的计时已完成。全普通和 QKV、MLP 全开的轨迹逐位相同。对照同精度 PyTorch，三个条件样本都在第 2 步首次超出 5%。B1 全开最快（4.742 s），B4 普通最快（8.690 s），两者均为两种已测 Fleet 策略间的比较。VAE 解码尚未计时。[八步逐样本对照与端到端计时](../results/2026-11-30-MI300X-DiT-512-sampling/README.md)

## 两个模型应选哪组 Fleet 性能基线

下表给出同一 MI300X 上两条短提示各生成 32 个新 token 时的 decode 延迟，单位为 ms/token，取七轮中位数。表中的 W13 和 W2 均指路由专家投影。

| 模型 | 全普通，未编入 gang | 编入 gang，两个都不开 | 只开 W13 | 只开 W2 | 全开 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Mixtral-8x7B | 78.41 | 80.35 | **76.98** | 101.29 | 97.65 |
| DeepSeekMoE-16B | **12.65** | 20.26 | 18.68 | 20.04 | 18.49 |

在 W13 已开的条件下再打开 W2，Mixtral 的 decode 延迟增加 26.9%，DeepSeekMoE 降低 1.0%。DeepSeekMoE 全开的延迟比编入但不开启低 8.7%，比未编入 gang 的全普通高 46.2%。后续比较新框架在此负载上的端到端性能，可分别采用 Mixtral 的只开 W13 和 DeepSeekMoE 的全普通作为各自最快的 Fleet 对照；分析调度策略本身时，可用同一模型编入 gang 但不开启的结果作参照。[Mixtral 逐组数据](../results/2026-11-29-MI300X-Mixtral-gang-profiling/summary.json) · [DeepSeekMoE 逐组数据](../results/2026-11-29-MI300X-DeepSeekMoE-gang-profiling/summary.json)

完整 decoder 的并发 batch 8、32 已补测，两个模型均覆盖五种路由专家调度。在两条短提示交错组批、每请求生成 32 个新 token 的设置中，两种并发度下全普通均有最高吞吐。Mixtral 分别为 91.39、124.24 token/s，DeepSeekMoE 分别为 533.82、848.72 token/s。DeepSeekMoE 在 batch 32 开启 W2 gang 会改变两条提示的自由生成轨迹，报告另列五种策略沿同一批 token 前缀的计时。[多请求计时、数值对照与复跑入口](../results/2026-11-30-MI300X-MoE-multibatch/README.md)

## 第一个可交付结果：Mixtral 真实单层

2026-11-29 已完成这个里程碑。第 0 层的普通和 gang W2 在 batch 1、8、32 均已通过真机对照。下列步骤保留为原始计划。[Mixtral 单层实测报告](../results/2026-11-29-MI300X-Mixtral-layer0.md)

**先改两个入口。** 当前单层脚本写死了 Qwen 的尺寸，且从已生成的 logits 开始检查。当前 demo 的普通 gate 投影则用 `num_experts // 64` 计算任务数，代入 Mixtral 的 8 个专家会得到 0。首轮要把 gate 投影也纳入验证，否则即使单层脚本通过，完整模型仍可能在 router 之前失败。[单层检查](../../experiments/check_mi300x_moe.py) · [MoE 构图](../../demo/qwen3/demo_30B_A3B.py)

1. 在原 MI300X 容器记录所用 checkout、模型快照和 ROCm/PyTorch 版本。先运行下方已有的 Qwen 回归命令，保留普通版和 gang 版的输出。
2. 将单层脚本的 hidden、专家中间维度、专家数、top-k 和权重归一化规则改为可配置，保留 Qwen 默认值。支持人工指定的无并列 logits，以及从参考模型保存的真实层输入和权重。
3. 适配 Mixtral 的 8 列 gate 输出、GQA 和专家权重布局。若投影内部需要填充，只允许 8 个真实专家参与 top-2。逐层打包 W13/W2 权重并记录加载峰值显存。
4. 用同一份真实层输入，在 batch 1、8、32 分别跑普通 W2 和 gang W2。依次核对 gate logits、top-2 ID 和权重、W13、激活、W2、加权输出。额外构造一次同一专家在不同 token 上占据不同 top-k 槽位的输入，验证 W2 的索引。**首个完成标志是六组单层结果均可重跑，并保存参考值和误差。**

在原容器执行以下命令可重跑已有的 Qwen 单层检查。两个临时目录分别保存各自的 JIT 产物。

```bash
source /shared-docker/fleet-runs/env
(cd "$(mktemp -d)" && python "$MIRAGE_HOME/experiments/check_mi300x_moe.py" --batch 32)
(cd "$(mktemp -d)" && python "$MIRAGE_HOME/experiments/check_mi300x_moe.py" --batch 32 --gang)
```

## 三个模型的实施与验收

| 模型 | 接下来实现什么 | 何时算复现完成 |
|---|---|---|
| **Mixtral-8x7B-v0.1** | 将已验证的单层接入完整 32 层 decoder。按模型配置处理 RoPE、GQA 和 KV cache。分别控制 W13、W2 的 gang 开关。 | 与 Transformers 对照固定前缀的 logits 和多步 greedy 输出，保留两个不同提示的结果。采集 batch 1 的专家阶段时间线，此时只有两个活跃专家，适合观察 XCD 分工。[官方配置](https://huggingface.co/mistralai/Mixtral-8x7B-v0.1/blob/main/config.json) |
| **DeepSeekMoE-16B-base** | 保留首层稠密 FFN。后续 MoE 层由 64 个路由专家选 6 个，两个共享专家在官方实现中合并为中间宽度 2816 的 FFN。将两条分支接到同一输入，明确汇合和残差位置。 | 分别对齐共享 FFN 输出、加权路由输出、合并残差后的输出，再对齐完整 28 层的 logits 和多步生成。时间线保留两条分支的起止时间和汇合等待。[官方配置](https://huggingface.co/deepseek-ai/deepseek-moe-16b-base/blob/main/config.json) · [参考实现](https://huggingface.co/deepseek-ai/deepseek-moe-16b-base/blob/main/modeling_deepseek.py) |
| **DiT-XL/2-256** | 以一次完整 `model(x_t, t, y)` 去噪前向为边界。先跑一个含条件调制、LayerNorm、带 bias 的 QKV、双向 attention、tanh 近似 GELU 和门控残差的 block，再接 patch/位置/条件嵌入、28 个 block 与最终投影、unpatchify。 | 固定 latent、类别和 timestep，对齐首层、中层、末层及最终噪声预测和方差通道。再接回官方采样器，固定随机种子、采样步数及 guidance 核对多步轨迹。256 版通过后再测 512 版。[官方实现](https://github.com/facebookresearch/DiT/blob/main/models.py) · [采样入口](https://github.com/facebookresearch/DiT/blob/main/sample.py) |

**DeepSeek 先解决两个已定位的差异。** 官方配置的 `norm_topk_prob=false` 表示选出 top-6 后保留原 softmax 概率；Fleet MI300 代码生成固定传入 `renormalize=true`，要将这一语义从模型传到 router，并回归 Qwen。其次，DeepSeek W2 的 `K=1408` 可被 128 整除。普通 W2 在 batch ≤16 时选 256 并要求整除，gang W2 已有选择 128 的路径。先用 batch 1、8 验证普通 W2 的兼容 tile，再比较调度性能。[router 代码生成](../../src/kernel/task_register.cc) · [普通专家模板](../../include/mirage/persistent_kernel/tasks/mi300/moe_linear_mi300.cuh) · [gang 专家模板](../../include/mirage/persistent_kernel/tasks/mi300/gang_moe_linear_mi300.cuh)

**DiT 先验证双向 attention。** 256×256 图像对应 `[B,4,32,32]` latent，2×2 patch 产生 256 个 token，1152 维隐藏状态分 16 头，每头 72 维。先在这个真实形状下用后方 patch 的扰动验证前方 patch 的输出能随之变化，并与官方 block 对照，再接完整网络。[DiT 模型定义](https://github.com/facebookresearch/DiT/blob/main/models.py)

## 性能记录与交付

- **两种 MoE** 分别报告 prefill、稳态 decode TPOT 和整批 token/s。保留默认普通版、编入 gang 支持但执行零个 gang 任务的普通版，以及独立选择 W13/W2 后最快的正确配置。记录 worker 静态 LDS 大小，沿用相同权重、提示、输出长度、精度及计时边界。
- **DiT** 先在 batch 1、4 报告 ms/denoiser forward，再报告固定步数的采样总耗时。使用 classifier-free guidance 时标注网络实际 batch，VAE 解码单独计时。
- **每个模型交付**可运行入口、固定输入与数值对照、预热后的重复计时及一份按算子和 XCD 展开的 trace。若某个算子仍通过外部 PyTorch/HIP 调用执行，在图和结果表中标明边界，便于后续与自研生成器比较。
