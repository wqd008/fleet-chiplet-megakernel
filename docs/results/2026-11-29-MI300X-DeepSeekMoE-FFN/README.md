# DeepSeekMoE-16B-base 在 MI300X 上的前两层 FFN 校验

在单张 MI300X VF 上，对第 0 层稠密 FFN 运行 3 组真实权重检查，对第 1 层共享与路由 MoE 运行 6 组检查。输入为同一段真实前缀的前 1、8、32 个 token 位置。第 1 层的共享 FFN、64 选 6 的普通 W13、普通或 gang W2、加权汇合以及最外层 decoder 残差加法均在同一张 Fleet 图运行。残差输入来自参考 attention。每组检查另将路由支路写入独立输出，避免共享支路掩盖误差。[原始指标、token ID、路由和张量哈希](results.json) · [逐元素 BF16 输出](ffn-outputs.safetensors.xz)

## 输入和参考

使用官方快照 `521d2bc4fb69a3f3ae565310fcc3b65f97af2580` 的 BF16 权重、tokenizer 以及随模型发布的 PyTorch 类。词嵌入与前两层的全部权重都在第一个分片中，大小 4,996,067,952 字节，下载后校验的 SHA-256 为 `90b014e0c17f625e69057e97a7e7854e157f5213ba6e422f1bbbb4acf73b6ef1`。平台为 gfx942，304 CU，ROCm SDK 7.14.1，PyTorch 2.12.0+rocm7.14.0，Transformers 4.57.1。[官方快照](https://huggingface.co/deepseek-ai/deepseek-moe-16b-base/tree/521d2bc4fb69a3f3ae565310fcc3b65f97af2580) · [官方 PyTorch 模型](https://huggingface.co/deepseek-ai/deepseek-moe-16b-base/blob/521d2bc4fb69a3f3ae565310fcc3b65f97af2580/modeling_deepseek.py)

沿用 Mixtral 单层检查的观测站英文 prompt。PyTorch 用真实词嵌入、因果 attention、RoPE 和 RMSNorm 计算出每层 FFN 输入和待加的残差。第 1 层的输入来自官方第 0 层的完整输出。两组 W2 使用相同的输入、未打包的官方专家和参考输出，逐项核对哈希。本次覆盖两段 FFN 和残差；attention、RMSNorm 的 Fleet 实现以及完整 28 层生成留给后续 decoder 验证。[单层检查入口](../../../experiments/check_mi300x_deepseek.py)

## 与 PyTorch 对齐的程度

表中的相对 L2 为整张误差张量的 L2 范数除以参考张量的 L2 范数，单位为百分比。第 1 层除最终输出外，单独核对每个 token 选中的 6 个专家、对应概率、专家 W13、SiLU、逐 slot W2、共享 FFN、加权路由和，以及两条支路汇合处。再将 Fleet 自己的激活送给 PyTorch W2，隔离上游舍入影响。浮点输出缓冲预填 NaN，检查覆盖所有有效元素。投影的相对 L2 上限为 0.5%，最大逐行相对峰值误差上限为 1%；传播过激活及汇合的两项上限分别为 1.25% 和 2.5%，沿用之前的 Mixtral 单层门限。

| 第 0 层 token 行数 | 稠密 FFN 相对 L2 | 加残差后相对 L2 |
| ---: | ---: | ---: |
| 1 | 0.0285792% | 0.0301926% |
| 8 | 0.0201562% | 0.0177366% |
| 32 | 0.0188465% | 0.0131862% |

| 第 1 层 token 行数 | W2 | 活跃专家 | 共享支路相对 L2 | 逐 slot W2 相对 L2 | 路由加权和相对 L2 | 两支路合并相对 L2 | 加残差后相对 L2 |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | ordinary | 6 | 0.0000000% | 0.0002082% | 0.0000000% | 0.0000000% | 0.0000000% |
| 1 | gang | 6 | 0.0000000% | 0.0002082% | 0.0000000% | 0.0000000% | 0.0000000% |
| 8 | ordinary | 30 | 0.0019174% | 0.0120364% | 0.0161003% | 0.0093920% | 0.0094334% |
| 8 | gang | 30 | 0.0019174% | 0.0120364% | 0.0161003% | 0.0093920% | 0.0094334% |
| 32 | ordinary | 55 | 0.0022787% | 0.0023652% | 0.0003757% | 0.0004148% | 0.0005785% |
| 32 | gang | 55 | 0.0022787% | 0.0023600% | 0.0003757% | 0.0004148% | 0.0005785% |

**普通 W2 与 gang W2 的直接比较。** batch 1、8 的共享输出、逐 slot W2、加权路由和、汇合输出与最终 decoder 输出均逐位相同。batch 32 下，普通 W2 和 gang W2 使用不同的 CK 分块。逐 slot 输出有 49/393,216 个 BF16 元素不同，最大绝对差 0.0009765625。加权路由和与合并输出各有 1/65,536 个元素不同，最大绝对差 0.0000152587890625。加入相同 attention 残差并写回 BF16 后，第 1 层的 65,536 个元素全部逐位相同。两种实现各自对 PyTorch 的误差见上表。

**路由对照。** 三个 batch 的 gate logits、选中专家集合和每名专家的 top-6 概率均与官方 PyTorch 对齐，logits 和概率最大绝对差均为 0。官方 top-k 返回无序 ID，比较时将参考结果按专家编号重排，再逐一核对 Fleet 的 slot 与对应权重。batch 32 的第 27 个位置（行索引 26）在第 6、7 名的 BF16 概率上出现并列，本次两边选出的专家一致。全套 token 的 6 个概率之和落在 0.286133–0.963593，便于在回归中识别误开启归一化的情况。

## 移植中修复的问题

1. **路由归一化、精度与累加顺序。** Fleet 原先把 `renormalize=true` 写死在生成的 router 中。DeepSeek 在 BF16 上对全体 64 名专家做 softmax，选 6 个并保留原概率。官方推理实现按专家 ID 从小到大依次累加 BF16 加权贡献。为此添加可选的 BF16 softmax 输出取整及按专家编号排 slot，保证权重、slot、W2 激活和输出保持对应。DeepSeek 使用这两项，并通过 `norm_topk_prob` 传递是否重归一化。原有 Qwen 和 Mixtral 调用保留按分数排 slot 和 FP32 路由的默认值。[构图接口](../../../python/mirage/mpk/persistent_kernel.py) · [代码生成](../../../src/kernel/task_register.cc) · [MI300 router](../../../include/mirage/persistent_kernel/tasks/mi300/moe_topk_softmax_mi300.cuh)
2. **两种不同的 K 维问题。** 路由专家的 W2 使用 `K=1408`。原普通 W2 在小 batch 选 256 宽的 CK reduction tile，会触发整除断言。对这类尺寸改用 128，覆盖全部 11 个 tile；gang W2 已具备此路径。第 0 层稠密 down 投影的 `K=10944` 更特殊，既不能被 256 整除，也不能被 128 整除，现有稠密 CK 路径会向下取整循环次数。打包时将 gate/up 两半独立补零至 11008，down 权重列补相同的 64 个零。PyTorch 始终使用原始 10944 维权重。共享专家按原模型合成 2816 宽 FFN，无须补零。[普通专家 CK 模板](../../../include/mirage/persistent_kernel/tasks/mi300/moe_linear_mi300.cuh) · [DeepSeek 图和权重打包](../../../demo/deepseek/ffn.py)
3. **共享与路由分支的调度依赖。** 初次真机运行在 `register_mugraph` 的 `num_shared_tensors >= 1` 断言处退出。共享 FFN 的末尾和路由 gate 在构图顺序上相邻，两者都读取同一层的输入，但 gate 不读取共享 FFN 的输出。现在这种相邻算子用覆盖前一算子全部生产任务的完成事件连接。共享输出由此在汇合前就绪。该版图按顺序执行两条支路，分支并行仍可作为后续调度实验。[任务图事件生成](../../../src/kernel/runtime.cc)
4. **两次 BF16 加法的边界。** 先将 6 个路由专家的 BF16 加权和与共享专家输出相加，得到 MoE 输出，再加入 attention 残差。给 Fleet 增加独立的 BF16 残差加法任务，使最后的舍入位置与官方 decoder 一致。检查器分别对照汇合前、汇合后、加残差后这三处输出。[合并与残差算子](../../../include/mirage/persistent_kernel/tasks/mi300/moe_mul_sum_add_mi300.cuh)

Qwen 原有的 batch 32 合成单层检查在普通与 gang 两种配置下均通过，各覆盖 116 名活跃专家。真实 Mixtral 第 0 层 batch 8、gang W2 也通过原有 gate、slot、W2 与残差检查。两项回归均使用各自的原路由默认值。[回归记录](regressions.json)

## 复跑

在已配置 ROCm 的 Fleet 容器里，从本提交重新构建 C++ 运行时和 Python 扩展。下列命令仅下载前两层所需的分片。检查程序将导入该快照的官方 Python 模型。每组保存 JIT 源码、任务图、日志、指标以及原始 BF16 张量。汇总程序另逐元素比较两种 W2 的实际输出，归档所有九组主要输出及参考值。[批量脚本](../../../experiments/run_mi300x_deepseek_ffn.sh) · [跨模式比较](../../../experiments/summarize_mi300x_deepseek.py)

```bash
set -e
source /shared-docker/fleet-runs/env
cd "$MIRAGE_HOME"
cmake --build build -j8
python setup.py build_ext --inplace --force
export REV=521d2bc4fb69a3f3ae565310fcc3b65f97af2580
export CKPT=/shared-docker/deepseek/$REV
python - <<'PY'
import os
from huggingface_hub import snapshot_download

snapshot_download("deepseek-ai/deepseek-moe-16b-base", revision=os.environ["REV"],
                  local_dir=os.environ["CKPT"], allow_patterns=[
                      "config.json", "configuration_deepseek.py", "modeling_deepseek.py",
                      "tokenizer.json", "model.safetensors.index.json",
                      "model-00001-of-00007.safetensors"])
PY
result=$(mktemp -d /shared-docker/fleet-runs/deepseek-ffn.XXXXXX)
bash experiments/run_mi300x_deepseek_ffn.sh "$CKPT" "$result"
```
