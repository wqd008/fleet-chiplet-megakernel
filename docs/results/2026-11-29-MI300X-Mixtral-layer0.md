# Mixtral-8x7B 第 0 层 MoE 在 MI300X 上的正确性验证

Fleet 生成的单层 MoE persistent megakernel 在 1、8、32 行真实输入上通过了普通 W2 和 gang W2 的六组检查。同一批次，两种调度的每个 W2 输出元素以及加回残差后的输出都逐位相同。与 Transformers 的独立 BF16 参考比较时，六组的 gate logits 和有序 top-2 专家 ID 均完全相同，浮点中间量按下述容差验证。[逐配置原始结果与张量 SHA-256](../../experiments/results/mi300x_mixtral_layer0.json)

## 测了什么

使用官方 `mistralai/Mixtral-8x7B-v0.1` 快照 `fc7ac94680e38d7348cfa806e51218e6273104b0`。第 0 层的 hidden 为 4096，专家中间宽度为 14336，8 个专家中每个 token 选 2 个。仅获取词嵌入和第 0 层所需的第一个 safetensors 分片，实测 SHA-256 为 `b43400ce8695edf089a8c276245f670ef0f39e798688e7cf9256636c8f5da053`，与官方分片的 LFS 哈希相同。[官方固定快照](https://huggingface.co/mistralai/Mixtral-8x7B-v0.1/tree/fc7ac94680e38d7348cfa806e51218e6273104b0)

检查器取固定英文 prompt 的前 32 个 token，使用原版 Transformers decoder、真实词嵌入和因果 attention，捕获第 0 层 post-attention RMSNorm 的输入（残差）和输出（MoE 输入）。表中 batch 是送入 Fleet MoE 的 token 行数，各自取同一份激活的前 1、8、32 行。这个设置测量固定前缀上的单层算子正确性。attention 及 RMSNorm 由 PyTorch 计算。完整 32 层生成和性能比较仍是独立实验。[检查脚本](../../experiments/check_mi300x_mixtral.py) · [Transformers 4.57.1 Mixtral 实现](https://github.com/huggingface/transformers/blob/v4.57.1/src/transformers/models/mixtral/modeling_mixtral.py)

实机为单张 AMD Instinct MI300X VF，gfx942，304 CU。ROCm SDK 为 7.14.1，PyTorch 为 2.12.0+rocm7.14.0，Transformers 为 4.57.1。六次都使用 `online_notoken` 和普通 W13。生成的 task graph 中，gate 为 1 个任务，W13 为 3584 个普通专家任务。切换 W2 后，普通 W2 的 512 个任务替换为 8 个 gang 任务。两种 W2 的输入和参考张量哈希逐批核对。从载入真实权重到完成打包，PyTorch 分配器记录的显存峰值为 5.65 GiB，包括参考权重和 Fleet 打包副本。

## 适配内容

- **8 列 gate 投影。** 旧 demo 用 `num_experts // 64` 决定 grid，8 个专家会生成 0 个分片。新增共享的 `moe_gate_linear_layer`，整 64 列分片沿用原分法，窄 gate 用 1 个分片。复用已有 CK linear 的边界处理，按真实宽度写出 8 个 BF16 logits，再对 8 个专家做 top-2。Qwen 的 128 列 gate 仍对应 2 个分片。[构图接口](../../python/mirage/mpk/persistent_kernel.py) · [demo 调用点](../../demo/qwen3/demo_30B_A3B.py)
- **单层图和真实权重。** 共用构图函数从输入与权重取得形状，单独控制 W13、W2 调度，并支持从输入激活算 gate。Mixtral 按专家把真实 `w1`、`w3` 依次打包为 W13，`w2` 保持 `[expert, hidden, intermediate]`。参考侧使用 Transformers 自己的 gate 和各个未打包专家，能识别打包或 slot 次序错误。[共用构图](../../experiments/check_mi300x_moe.py) · [Mixtral 权重及对照](../../experiments/check_mi300x_mixtral.py)
- **路由和数值判定。** 每行核对专家 ID、顺序、slot 和活跃专家集合。检查 W13、激活、W2、未加残差的加权专家输出、残差合并和 decoder 输出。另将 Fleet 实际产生的激活直接送入 PyTorch 的同一专家 W2，单独测量 W2 投影的误差。浮点输出缓冲预填 NaN，未覆盖的元素会触发失败。

## 实测数值

两种 W2 在每个 batch 的结果相同。表中“独立 W2”给两边喂完全相同的激活。“整链 W2”让 PyTorch 和 Fleet 各自计算 W13 和激活，再比较对应 slot 的 W2 输出。相对 L2 为误差张量的 L2 范数除以参考张量的 L2 范数。

| Token 行数 | 活跃专家 | 在两种 slot 均出现的专家数 | 独立 W2 最大绝对误差 | 整链 W2 相对 L2 | 加残差后相对 L2 |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 2 | 0 | 0.00012207 | 0.01318% | 0.34647% |
| 8 | 7 | 3 | 0.00024414 | 0.03688% | 0.34594% |
| 32 | 8 | 8 | 0.00024414 | 0.05139% | 0.34400% |

batch 8 时专家 2、3、7 分别出现在两个不同的 slot。batch 32 时全部 8 个专家均覆盖这个情形，检验了 W2 根据“当前 token 和专家”读取激活并写回正确 slot 的逻辑。全套结果中，top-2 权重最大绝对误差为 `5.96e-8`，整链 W2 为 `0.00390625`，加残差后为 `0.03125`。

数值门限在实机测试前设定。gate、W13 和同输入 W2 的相对 L2 上限为 0.5%，单行最大绝对误差除以该行参考绝对峰值的上限为 1%。传播过激活、专家合并的输出分别使用 1.25% 和 2.5%。另对 Fleet 自身 logits 算出的 top-2 权重逐元素检查，`atol=1e-7`、`rtol=2e-6`。Fleet 的 fused SiLU×up 及 FP32 路由权重加权残差，与 Transformers 的 BF16 中间取整位置有所不同。表中的独立 W2 对照把这些上游差异与 W2 实现的误差分开。[Fleet SiLU](../../include/mirage/persistent_kernel/tasks/mi300/silu_mul_mi300.cuh) · [Fleet 合并](../../include/mirage/persistent_kernel/tasks/mi300/moe_mul_sum_add_mi300.cuh)

Qwen 原有的 128 专家合成单层测试也在同一实例复跑。batch 32 的全普通和全 gang 均通过，活跃专家数均为 116，W2 最大绝对误差为 0.00048828125，合并输出为 0.0078125。

## 复跑

使用已构建的 Fleet MI300X 环境。下列命令按本次实例的持久挂载路径下载最小文件集合，并在同一 GPU 上顺序执行六组检查。每个目录内的 `metrics.json` 保存精度指标、输入和输出哈希，`permanent_output_dir` 保存生成源码和 task graph。[环境重建说明](2026-11-28-MI300X-MoE-baseline.md)

```bash
set -eu
source /shared-docker/fleet-runs/env
rev=fc7ac94680e38d7348cfa806e51218e6273104b0
export CKPT=/shared-docker/mixtral/$rev
mkdir -p "$CKPT"
python - <<'PY'
import os
from huggingface_hub import snapshot_download
from pathlib import Path

path = Path(os.environ["CKPT"])
snapshot_download("mistralai/Mixtral-8x7B-v0.1", revision=path.name, local_dir=path,
                  allow_patterns=["config.json", "tokenizer.json", "model.safetensors.index.json",
                                  "model-00001-of-00019.safetensors"])
PY
for b in 1 8 32; do
  for mode in ordinary gang; do
    dir=/shared-docker/fleet-runs/mixtral/b$b-$mode
    mkdir -p "$dir"
    extra=()
    if [[ $mode == gang ]]; then extra+=(--gang-w2); fi
    (cd "$dir" && python "$MIRAGE_HOME/experiments/check_mi300x_mixtral.py" \
      --checkpoint "$CKPT" --batch "$b" "${extra[@]}" --json metrics.json)
  done
done
```
