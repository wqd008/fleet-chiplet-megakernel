# MI300X 上 Mixtral 和 DeepSeekMoE 的多请求 megakernel

在单张 MI300X VF 上运行 Mixtral-8x7B-v0.1 的完整 32 层和 DeepSeekMoE-16B-base 的完整 28 层。两者均由 Fleet 生成 BF16 decoder megakernel，每次 decode 启动同时为 8 或 32 个请求各计算一个新 token。开关控制路由专家的 gate/up 投影 W13 和 down 投影 W2。DeepSeek 的第 0 层稠密 FFN 和后续共享专家沿用原实现。

两种模型在 batch 8、32 都以**全普通（不编入 gang）**获得最低的 decode 延迟和最高的端到端吞吐。Mixtral 在 batch 8 的 prefill 例外，只开 W13 最快。与此同时，DeepSeekMoE 在已编入 gang 的四种策略里，两种 batch 都以全开最快。batch 32 的 DeepSeekMoE 会随 W2 策略改变部分 greedy token，因此另做了五种策略的相同 token 前缀计时。

## 实验口径

- 每批交替排入两条提示：`The capital of France is` 和 `The first five prime numbers are`，含 BOS 分别为 6 和 7 个 token。每种提示在 batch 8 中各有 4 份，在 batch 32 中各有 16 份。每个请求自由 greedy 生成 32 个新 token。这里改变的是并发请求数，提示种类固定为两种。
- 每个请求有独立 KV 页，页大小 8，序列容量 39，最多预留 5 页。每次启动的行预算等于并发数。先按请求顺序将提示前缀装入预算内，最后让每个请求的末尾 token 一起产生首个预测。两种 batch 都用 7 次 prefill 启动，随后是 31 次 decode。此前 batch 1 采用 7 行图、一次 prefill，因此表中 prefill 指本次组批方式的整批耗时。[单请求 Mixtral](../2026-11-29-MI300X-Mixtral-gang-profiling/README.md) · [单请求 DeepSeekMoE](../2026-11-29-MI300X-DeepSeekMoE-gang-profiling/README.md)
- 五种配置各在独立目录 JIT。全普通不编入 gang；“编入但关闭”编入支持但不产生 gang 专家任务；其余三组分别产生 W13、W2 或两种 gang 任务。每组预热 2 次，计时 7 轮。每轮将 7 次 prefill 的 GPU event 时间相加，将 31 次 decode 的 GPU event 时间取平均，再取各指标的七轮中位数。decode 的单位是整批前进一步所用的毫秒，同步生成时也就是单个请求等到下一个 token 的 GPU 延迟。吞吐的分子是整批生成的 256 或 1024 个新 token，分母是整批墙钟时间，含输入准备、页表更新、逐步调用和 greedy ID 回读。计时不含 JIT、权重加载和全词表回读。
- 两个官方 BF16 快照沿用单请求基线；分别逐个校验 Mixtral 的 19 个权重分片和 DeepSeek 的 7 个分片。硬件为 gfx942、296 个 worker、8 个 scheduler，运行环境为 PyTorch 2.12.0+rocm7.14.0、HIP 7.14.60850。五组按全普通、只开 W13、全开、编入但关闭、只开 W2 顺序运行，每个策略先 DeepSeek 再 Mixtral。[Mixtral 权重哈希](../../../experiments/results/mi300x_mixtral_decoder/weights.json) · [DeepSeek 权重哈希](../2026-11-29-MI300X-DeepSeekMoE-decoder/weights.sha256)


## 五种 gang 配置的自由生成性能


### Mixtral-8x7B

| 调度 | B8 prefill (ms) | B8 decode (ms/步) | B8 吞吐 (token/s) | B32 prefill (ms) | B32 decode (ms/步) | B32 吞吐 (token/s) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 全普通 | 571.62 | **71.84** | **91.39** | **1677.21** | **211.61** | **124.24** |
| 编入但关闭 | 589.45 | 74.36 | 88.34 | 1686.72 | 213.00 | 123.44 |
| 只开 W13 | **550.62** | 75.18 | 88.74 | 1681.05 | 226.52 | 117.59 |
| 只开 W2 | 711.45 | 104.37 | 64.80 | 2105.38 | 325.04 | 84.03 |
| W13 + W2 全开 | 671.29 | 105.47 | 64.90 | 2092.94 | 337.37 | 81.55 |

原始七轮数据及逐请求核对见 [batch 8](mixtral-b8-runs.json) 和 [batch 32](mixtral-b32-runs.json)。

### DeepSeekMoE-16B

| 调度 | B8 prefill (ms) | B8 decode (ms/步) | B8 吞吐 (token/s) | B32 prefill (ms) | B32 decode (ms/步) | B32 吞吐 (token/s) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 全普通 | **95.41** | **12.29** | **533.82** | **237.52** | **31.13** | **848.72** |
| 编入但关闭 | 152.54 | 19.57 | 335.66 | 498.55 | 65.21 | 405.71 |
| 只开 W13 | 140.86 | 18.50 | 356.59 | 476.42 | 63.35 | 418.90 |
| 只开 W2 | 151.22 | 19.35 | 339.34 | 358.90 | 45.18 | 580.65 |
| W13 + W2 全开 | 139.92 | 18.36 | 359.32 | 339.39 | 43.75 | 602.51 |

原始七轮数据及逐请求核对见 [batch 8](deepseek-b8-runs.json) 和 [batch 32](deepseek-b32-runs.json)。


![五种调度的整批 decode 延迟除以同一模型与 batch 的全普通中位数，越低越好](decode-relative.png)

图中误差棒表示七轮最小至最大值。Mixtral 的全开相对全普通在 B8、B32 分别慢 **46.8%、59.4%**。在已经编入 gang、W13 保持普通时，单独打开 W2 使 decode 分别慢 **40.4%、52.6%**。B8 的 W13 对 prefill 有益，但 32 个新 token 的端到端吞吐仍以普通版最高。此前 B1 的最佳 decode 策略为只开 W13（76.98 ms/步），这一选择没有延续到本次两个并发度。

DeepSeekMoE 的全普通和编入但关闭使用同一张任务图，B8 的 decode 却从 12.29 增至 19.57 ms，B32 从 31.13 增至 65.21 ms。在这个已经编入 gang 的版本中，全开相对两个开关全关，B8 的 decode 减少 **6.2%**，B32 自由生成减少 **32.9%**。二者仍比各自未编入 gang 的全普通慢。时间表和任务图哈希可以区分编译配置与启用任务的影响，本次没有采集多 batch 的硬件计数器。[四组任务图指纹与七轮 decode 范围](summary.json)

## DeepSeekMoE batch 32 的相同 token 前缀复测

将全普通版保存的 32 条自由生成序列作为统一输入。每一步仍执行完整 decoder 并读取该策略自己的预测，下一步给每个槽位喂入保存的 token。各配置均重新 JIT、预热两次、测七轮。相同输入仍可能因 BF16 数值差异改变内部专家选择。这组对照消除了模型上一轮选词不同带来的后续输入差异。

| 调度 | Prefill GPU ms | Decode GPU ms/步 | 端到端处理速率（输出位置/s） | 相对全普通的 top-1 差异数，32 请求 × 32 步 |
| --- | ---: | ---: | ---: | ---: |
| 全普通 | **237.34** | **31.12** | **848.81** | 0/1024 |
| 编入但关闭 | 498.20 | 65.19 | 405.79 | 0/1024 |
| 只开 W13 | 476.27 | 63.37 | 418.77 | 0/1024 |
| 只开 W2 | 358.97 | 45.27 | 579.66 | 32/1024 |
| W13 + W2 全开 | 339.64 | 43.85 | 601.04 | 32/1024 |

复测得到相同的性能排序。编入 gang 后开启两种投影，将 decode 从 65.19 降至 43.85 ms/步（−32.7%），与未编入的全普通 31.12 ms/步相比仍慢 40.9%。在相同输入下，只开 W2 与全开的 logits 相对全普通最大逐步相对 L2 为 1.89%，最大绝对偏差占全普通峰值为 2.36%。每种 W2 gang 配置在 1024 个预测位置中有 32 个 top-1 改变。普通 W2 的三组在本次 32 步复测逐位相同。[原始计时、各请求 token 和比较](deepseek-b32-common-prefix.json) · [同前缀全词表 logits](deepseek-b32-common-prefix.safetensors.xz)


## 正确性与跨 batch 的差异


每组按请求校验有限 logits、设备端 argmax、自由生成 token，并在计时轮次核对生成序列。另将两类 prompt 的物理槽位对调，在 Transformers 的前 8 步历史 token 上回放。20 组的对应 logits 换回原槽位后全部逐位一致。固定前缀的数值门限沿用历史实验，为逐步全词表相对 L2 ≤ 3%、最大绝对偏差除以参考峰值 ≤ 6%。表中的检查数按请求 × 步累计，同类 prompt 的副本重复计数。

| 模型与 batch | 8 步同前缀 logits 过门限数 / 检查数，每策略 | 8 步同前缀 top-1 匹配数，每策略 | 32 步自由生成，五组与全普通逐位相同的策略数（含全普通） |
| --- | ---: | ---: | ---: |
| Mixtral · 8 | 60/64 | 64/64 | 5/5 |
| Mixtral · 32 | 240/256 | 256/256 | 5/5 |
| DeepSeekMoE · 8 | 64/64 | 60/64 | 5/5 |
| DeepSeekMoE · 32 | 256/256 | 240–256/256 | 3/5 |

- **Mixtral。** 两种 batch、五种策略的 32 步输出 ID 都与对应的 Fleet 单请求记录一致。相对 Transformers，质数提示第 8 步约 3.16% 的相对 L2 略超 3%，该步 top-1 一致；将自由生成延长至 32 步，质数提示的 ID 全部匹配，但同前缀最大相对 L2 达 7.24%。法国首都提示在第 11 步首次分叉。这些差异在全普通和 gang 下均出现。[B8 自由生成对照](mixtral-b8-free-prefix.json) · [B32 自由生成对照](mixtral-b32-free-prefix.json)
- **DeepSeekMoE。** B8 五组的 32 步自由生成 logits 完全相同。B32 出现两组，全普通、编入但关闭、只开 W13 相互逐位一致；只开 W2 与全开相互逐位一致。前一组两条提示的 32 个 greedy ID 均匹配 Transformers；后一组与历史 Fleet B1 的 greedy ID 相同。法国首都提示第 6 步，在两个候选 ID 4345、8814 上，普通 W2 为 22.25、22.25，gang W2 为 22.125、22.25。质数提示第 22 步，候选 4047、4484 在普通 W2 下为 27.25、27.375，gang W2 下为 27.25、27.25。这两步分别是两条提示的首次分叉，比较时每个请求的既有 token 相同。第 1 层的历史检查也曾记录 B32 两种 W2 分块的数值差异；上述全模型观测尚未定位导致输出分叉的具体层。[B32 全词表张量](deepseek-b32-scores.safetensors.xz) · [B32 与单请求及 Transformers 的对照](deepseek-b32-free-prefix.json) · [单层 W2 检查](../2026-11-29-MI300X-DeepSeekMoE-FFN/README.md)


## 实现与复跑

两个模型的 attention 任务网格按“请求 × KV head”构建。共享的 `PagedDecoder.generate_batch` 在每步生成紧凑的 query 行偏移、KV 页偏移、物理页号和每个请求最后一页的有效长度，然后一次启动整张图。验证阶段可对每个请求单独指定下一步参考 token，或让每个请求沿自己的 greedy 输出继续。[公共输入与 KV 页实现](../../../python/mirage/mpk/single_request.py) · [Mixtral 构图](../../../demo/mixtral/decoder.py) · [DeepSeekMoE 构图](../../../demo/deepseek/decoder.py)

在已安装此分支的 gfx942 Fleet 容器中，准备上述两个固定快照目录，运行以下命令。每个策略的 `result.json` 记录七轮原始样本、逐请求生成 ID、固定前缀误差和各输出张量的 SHA-256，`scores.safetensors` 保留原始 BF16 logits。汇总程序按张量内容去重，可通过各请求的 `row_keys` 还原完整输出。[运行入口](../../../experiments/mixtral_performance/run_batch.sh) · [测量程序](../../../experiments/mixtral_performance/benchmark_batch.py) · [校验与汇总程序](../../../experiments/mixtral_performance/summarize_batch.py) · [相同前缀复测](../../../experiments/mixtral_performance/replay_batch.py)

```bash
source /shared-docker/fleet-runs/env
cd "$MIRAGE_HOME"
base=/shared-docker/multibatch
bash experiments/mixtral_performance/run_batch.sh \
  "$base/weights/mixtral" "$base/weights/deepseek" "$base/repeat"
python experiments/mixtral_performance/summarize_batch.py "$base/repeat" "$base/repeat-evidence"
python experiments/mixtral_performance/replay_batch.py "$base/weights/mixtral" \
  "$base/weights/deepseek" "$base/repeat" --out "$base/repeat-evidence"
```
