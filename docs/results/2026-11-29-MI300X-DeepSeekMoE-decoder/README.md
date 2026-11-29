# DeepSeekMoE-16B-base 完整 decoder 在 MI300X 上的复现

完整 28 层 decoder 已在单张 MI300X 上执行 prefill、带 KV cache 的逐 token decode 和 greedy 生成。普通 W2 与 gang W2 在两条 prompt 的固定前缀上产生逐位相同的全词表 logits。两种配置各有 16/16 步通过原定数值门限。质数 prompt 的 8 个 greedy ID 全部匹配，法国首都 prompt 在第 6 步分叉，因此严格的“所有 logits 通过且所有生成 ID 相同”验收仍记录为失败。[逐步结果、任务图统计与哈希](results.json) · [完整 logits](logits.safetensors.xz)

## 端到端结果

使用官方 BF16 快照 `521d2bc4fb69a3f3ae565310fcc3b65f97af2580` 的全部七个权重分片，逐个校验 SHA-256。测试平台为单张 AMD Instinct MI300X VF（gfx942，304 CU），PyTorch 2.12.0+rocm7.14.0、Transformers 4.57.1。每次处理一个请求。两条 prompt 含 BOS 分别为 6、7 个 token，基准使用 7 行图一次完成 prefill，KV 页大小为 8。每条 prompt 再做 7 次 decode，共得到 8 次预测。固定前缀模式每步仍保存 Fleet 自己的 logits 和首选 ID，下一步输入换成官方参考 token；另跑完整的自由生成。[官方模型与权重](https://huggingface.co/deepseek-ai/deepseek-moe-16b-base/tree/521d2bc4fb69a3f3ae565310fcc3b65f97af2580) · [已验证分片哈希](weights.sha256)

| Prompt | 两种 Fleet W2 自由生成的续写 | 官方 PyTorch 续写 | 从开头连续匹配的 greedy ID | 同前缀 logits 通过步数，每种 W2 | 最大相对 L2 | 最大绝对误差 / 该步参考绝对峰值 |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| The capital of France is | ` a city of art, culture, and` | ` a city of art, history, and` | 5/8 | 8/8 | 1.5946% | 1.6736% |
| The first five prime numbers are | ` 2, 3, 5` | ` 2, 3, 5` | 8/8 | 8/8 | 1.5679% | 1.8433% |

分数比较覆盖每步全部 102,400 个词，沿用 Mixtral 完整 decoder 的相对 L2 ≤3%、最大绝对误差占参考绝对峰值 ≤6% 两项门限。法国首都的第 7、8 个输出 ID 恰好再次相同，此时自由生成走过的前缀已经不同。表中的误差始终在相同前缀上计算。两种 W2 在固定前缀的 1,638,400 个 logits 中有 0 个元素不同，各自两条自由生成的 token 序列也完全一致。[比较程序](../../../experiments/check_mi300x_deepseek_generation.py)

## 法国首都第 6 步

该步输入为相同的 11 个 token。PyTorch 对 `history`（4345）与 `culture`（8814）都给出 22.25，argmax 取 ID 较小的 4345。Fleet 对 4345 给出 22.125，对 8814 给出 22.25，取 8814。两条候选之间的差距是该量级的一个 BF16 可表示间距。该步相对 L2 为 1.4099%。以下复核使用普通 W2，带观测的图逐位复现原图直至该步的全部词表分数。[候选分数和逐层复算记录](decision.json)

- 将 Fleet 的最后一层 hidden 送入官方 PyTorch 的最终 RMSNorm 和 lm_head，同样得到 22.125 和 22.25，仍选 `culture`。直接对 Fleet 的最终 RMSNorm 输出重跑官方 lm_head，也得到相同的两个分数。实际两端最后一层 hidden 的相对 L2 为 1.0197%。这次选词差异在输出头之前就已形成。
- 对 11 个有效 token 位置、27 个 MoE 层的实际 Fleet gate logits，在同卡用 PyTorch 重做 BF16 softmax 与 top-6。全部 297 组的专家集合与对应权重都一致。两端各自按原生 hidden 运行时，第 15 层起在部分历史位置确实选过不同的专家；第 6 步的当前 token 在全部 27 层的专家集合一致。
- 对全部 28 层逐层给 PyTorch 喂入 Fleet 的实际输入，重算因果 attention 加残差、FFN 前 RMSNorm、FFN 加残差。取所有层和有效 token 的最大逐 token 相对 L2，三者分别为 **0.13871%**、**0** 和 **0.07937%**。官方模型在相同 11-token 前缀上关闭 cache、从头计算，完整末位 logits 与官方带 cache 的结果逐位一致。这些结果支持小数值差异经过多层传播后改变近并列决策；结论限于本次检查的前缀。[诊断程序](../../../experiments/check_mi300x_deepseek_decision.py)

## Fleet 的执行范围

图从词嵌入开始，包含每层 RMSNorm、QKV、RoPE、16 个 Q 头与 16 个 KV 头的因果 attention、KV 写入/读取、输出投影和残差。第 0 层使用 10944 维稠密 FFN；第 1–27 层使用 64 选 6 的路由专家和两个合为 2816 维 FFN 的共享专家；最后是 RMSNorm、独立 lm_head 与两阶段 argmax。权重预打包和 RoPE 表预计算在构图阶段完成。每次图调用后由宿主读取 greedy ID、更新下一步输入及 KV 元数据。普通与 gang 两种模式均编入 gang 支持，W13 始终普通。任务图中均有 27 个 router；普通 W2 的 6,912 个描述符在 gang 模式下替换为 216 个。[完整构图](../../../demo/deepseek/decoder.py) · [共享与路由 FFN](../../../demo/deepseek/ffn.py)

PyTorch 参考执行快照自带的模型代码，严格载入全部权重。原代码使用 Transformers 4.36 的 cache 长度接口，本次在 4.57.1 的无截断 DynamicCache 上提供其等价的已有 KV 长度，逐步调用官方 forward 后取 argmax。两端共享 tokenizer 和提示文本。[生成入口与参考适配](../../../demo/deepseek/generate.py)

额外将普通 W2 的 KV 页缩至 4，保留 7 行 prefill。两条 prompt 的 prefill 均跨页，后续 decode 继续跨页，全部自由及固定前缀 logits 均与页大小 8 逐位相同。抽出 DeepSeek 和 Mixtral 共用的单请求生成循环后，在同卡重跑 Mixtral 普通 W2 的两条 prompt，8 步完整 logits 均逐位匹配原有归档。[分页与 Mixtral 回归](controls.json) · [共用生成循环](../../../python/mirage/mpk/single_request.py)

## 复跑

在已有 Fleet 的 MI300X 容器中使用该分支的源码。下载相同快照并运行下列命令，脚本先检查七个分片，再依次跑 PyTorch、普通 W2 和 gang W2。证据保存在新运行目录的 `evidence/`。脚本在严格验收失败时保留数据、对首个 greedy 分叉做诊断，并返回非零退出码。[复跑脚本](../../../experiments/run_mi300x_deepseek_decoder.sh)

```bash
source /shared-docker/fleet-runs/env
export REV=521d2bc4fb69a3f3ae565310fcc3b65f97af2580
export CKPT=/shared-docker/deepseek/$REV
python - <<'PY'
import os
from huggingface_hub import snapshot_download
snapshot_download("deepseek-ai/deepseek-moe-16b-base", revision=os.environ["REV"],
                  local_dir=os.environ["CKPT"])
PY
run=$(mktemp -d /shared-docker/fleet-runs/deepseek-decoder.XXXXXX)
bash "$MIRAGE_HOME/experiments/run_mi300x_deepseek_decoder.sh" "$CKPT" "$run"
```

归档张量按原始 dtype 保留，Fleet 为 BF16，官方 forward 返回 FP32。解压后可用 `results.json` 中的 `tensor_keys[backend][free0|fixed0|free1|fixed1]` 在 safetensors 中按 SHA-256 键查找对应张量，相同内容只存一份。本轮是短前缀的数值验证，prefill/decode 性能和 XCD 时间线仍待测量。
