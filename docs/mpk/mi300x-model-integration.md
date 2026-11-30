# Mixtral、DeepSeekMoE 和 DiT 怎样接入 Fleet

在本分支的 MI300X（gfx942）实现中，开发者负责把模型的前向计算写成 Fleet 图，指定权重布局、张量分片和可选的 gang 策略。Fleet 根据这些描述生成具体的 GPU 任务和完成事件，组合已有的设备端实现，编译为可执行的持久化 megakernel。接入工作量取决于模型需要的计算、数据类型和形状有多少已被后端支持。[各模型实验报告与复跑入口](../results/README.md)

## 以 Mixtral 的一次 decode 为例

1. **确定一次调用的输入和输出。** 一次 decode 读取每个请求的新 token 和已有的 KV cache，通过 32 层 decoder、最终 RMSNorm、词表投影和 argmax，给每个请求产生下一个 token。多请求共用这一张图，每个请求使用独立的 KV 页。驱动负责更新 query 偏移、页表和输入 token，再次调用同一份已编译的图。生成 32 个新 token 时，首个预测来自 prefill，其余来自后续 decode。[多请求驱动](../../python/mirage/mpk/single_request.py#L107)
2. **把 checkpoint 权重整理成算子约定的布局。** 例如，每个 Mixtral 专家有三组权重。把 gate 投影的 `w1` 和 up 投影的 `w3` 拼成 W13，让一个投影任务同时产生两组激活；down 投影的 `w2` 单独保留。attention 的 Q、K、V 权重按 KV head 分组，使每个 attention 任务能读取该组 Q heads 及对应的 K、V。数值验证仍使用官方布局的权重作对照，可以发现拼接顺序错误。[权重打包与绑定](../../demo/mixtral/decoder.py#L78) · [真实权重单层检查](../../experiments/check_mi300x_mixtral.py)
3. **用 Python 接口把算子接成图。** 在 MoE 子图中，gate 产生 8 个专家的分数，router 为每个 token 选择两个专家，记录权重及专家对应的 slot。W13、SiLU、W2 按这些映射计算，最后对专家贡献加权并加回残差。调用 `mpk.*_layer` 时传入生产者的输出张量，让 Fleet 知道消费者读取什么。Python 的循环在构图时展开 32 层。[完整 decoder 构图](../../demo/mixtral/decoder.py#L71)
4. **决定关键投影的任务划分。** W2 的普通版和 gang 版接收相同的激活、权重、路由信息和输出缓冲区。单层实测中，普通 W2 展开为 512 个任务描述符；gang W2 展开为 8 个，每个物理 XCD 一个，XCD 内的 worker 分担该任务的矩阵块。模型代码通过 `gang_w2` 选择要注册的任务，W13 有独立开关。我们分别编译并计时各配置，由实测确定哪种组合最快。[W2 的选择位置](../../demo/mixtral/decoder.py#L106) · [gang W2 的分片与注册](../../python/mirage/mpk/persistent_kernel.py#L1383) · [单层任务数](../results/2026-11-29-MI300X-Mixtral-layer0.md)
5. **生成、编译和验证。** `mpk.compile()` 调用 C++ 的 `generate_task_graph`，把已注册的算子及其网格和张量映射展开为任务描述符、任务间的依赖事件以及可启动的首批任务。JIT 目录中会写出 `task_graph.json` 和设备源码 `test.cu`，ROCm 路径调用 `hipcc` 编译。执行时，GPU 上的 scheduler 分发任务，持久化 worker 执行相应的设备函数。我们先对照单层的路由、W2 与残差，再检查完整图在相同前缀上的 logits、自由生成的 token，最后比较无探针性能。[Python 编译入口](../../python/mirage/mpk/persistent_kernel.py#L2439) · [C++ 任务图生成](../../src/kernel/runtime.cc#L1686) · [多请求验证与计时](../results/2026-11-30-MI300X-MoE-multibatch/README.md)

## 三个模型各补了什么

| 模型 | 接入时需要补的实现 |
| --- | --- |
| **Mixtral-8x7B** | 复用已有 GQA、路由和专家投影任务，适配 8 专家的窄 gate。原 Qwen 示例用 `num_experts // 64` 计算 gate 分片数，代入 8 会得到零。现在窄 gate 用一个有效分片，写出 8 个真实 logits，再做 top-2。[gate 实现](../../python/mirage/mpk/persistent_kernel.py#L1243) · [单层报告](../results/2026-11-29-MI300X-Mixtral-layer0.md) |
| **DeepSeekMoE-16B-base** | 将第 0 层接为稠密 FFN，将第 1–27 层接为共享 FFN 和 64 选 6 的路由分支，按官方顺序合并并加残差。router 要保留所选专家的原 softmax 概率，因此将 `norm_topk_prob` 从配置传到设备端。路由 W2 的归约维度是 1408，小 batch 的普通实现需要支持 128 宽的计算块。两条分支汇合所需的完成事件也要在任务图中表达。[decoder](../../demo/deepseek/decoder.py) · [共享与路由 FFN](../../demo/deepseek/ffn.py#L38) · [后端适配与验证](../results/2026-11-29-MI300X-DeepSeekMoE-FFN/README.md) |
| **DiT-XL/2** | 一次调用计算完整的 28 层去噪前向，以 latent、timestep 和类别为输入，输出噪声与学习方差。我们补了 patch 展开与还原、条件调制、双向 attention 等 MI300 设备任务。在 Python 中用线程块图（`TBGraph`）描述张量映射，再用 `register_task` 绑定对应实现。QKV 和 MLP 投影可分别选择 gang。CFG 合成和扩散更新由图外采样器执行，每个采样步复用去噪图。[DiT 构图与注册](../../demo/dit/denoiser.py#L70) · [MI300 设备实现](../../include/mirage/persistent_kernel/tasks/mi300/dit_mi300.cuh) · [去噪和采样的验证边界](../results/2026-11-29-MI300X-DiT-XL-2-256/README.md) |

对于一个新模型，可以先画出一层真实的数据依赖，为每个节点找到现有 Fleet 接口，再核对接口支持的形状、精度和分片。如果这些都匹配，主要工作是构图、打包权重和验证。若有缺口，就像 DiT 的双向 attention 一样，需要实现并注册新的设备任务。比较不同生成框架时，可以分别衡量接入模型所需的手写部分，以及框架能否自行选择 XCD 分工和下游任务的启动时机。
