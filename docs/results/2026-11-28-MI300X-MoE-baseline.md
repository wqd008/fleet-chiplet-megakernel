# MI300X 上的 Fleet MoE 基线

本次验证使用一张 MI300X VF（gfx942，304 CU），模型为完整的 Qwen3-30B-A3B，48 层，隐藏宽度 2048，128 个专家，每个 token 选择 8 个专家，专家中间宽度 768。代码提交 `20a991b` 以 fork 默认分支 `amd_mi350` 的 `b12dbd7` 为起点。运行走 Fleet persistent megakernel，参考值由 Transformers 或独立 PyTorch 算子计算。[模型卡](https://huggingface.co/Qwen/Qwen3-30B-A3B)

## 起点与修复明细

fork 已经合并 `70cb04e` 的 gfx942 移植和后续环境、结果记录。它包含 dense 路径、非 gang 专家 GEMM、按 XCD 分发的 gang 专家 GEMM，以及兼容 MI300X 的 lm_head 分区。此前把 153600 个 logit 分成 240 份，每份 640 列，解决了用 296 个 worker 直接切分词表时局部形状与指针步长不一致的问题。

前一轮移植还将 gate linear 拆成两个分片、为非法 expert ID 增加保护，并加入路由、RMSNorm 和 linear 的调试打印。ROCm 后端在 PersistentKernel 中已禁用 CUTLASS。旧记录中的开关调整没有单独的正确性证据。

在本次实例上重新构建 `b12dbd7` 后，BS=1、两个 gang 开关均关闭。36 个 prompt token 输入后，程序退出码为 0，生成的 22 个位置均解码为一个空格和一个零宽空格（U+200B）。已有移植能完成 kernel 编译与调度，生成结果仍然错误。此前 BS=32 日志中的 tokenizer 异常发生在 GPU 已经产出非法 token 之后。

| 位置 | 旧实现如何出错 | 本次修改 |
| --- | --- | --- |
| `src/kernel/runtime.cc`、`moe_linear_mi300.cuh` | 非 gang W13、W2 的权重和输出指针已经移动到 `bid.y` 对应的列分片，局部宽度是 64。kernel 又用全局 `bid.y` 在局部空间选 tile，通常只有第 0 片执行。W13 的 24 片、W2 的 32 片因此缺列。 | MI300 任务元数据只传专家起点 `bid.x`。在局部 N 范围内从 0 遍历，按实际分片宽度和 K 选择 CK tile，同时保留物理行和专家跨度。 |
| `moe_linear_mi300.cuh` | 非 gang W2 为每个 token 加载一行，但 scatter 用整批边界判断有效行。tile 里的其余行可能写到同一专家的其他 token/slot。 | W2 跳过未路由的 token，使用其实际 slot 读输入，仅允许本 tile 的有效行写回。 |
| `moe_topk_softmax_mi300.cuh`、`src/kernel/task_register.cc`、MoE demo | 路由是 worker 调用的 device 函数。图里写 1024 个线程、模板里写 16 个 wave，都不能改变真实 worker 的 256 个线程。128 专家、每线程 8 个值时，一轮只处理 16 行。旧代码还会一边读取活跃标记，一边把专家编号回写到同一数组头部。 | 按实际 `blockDim.x` 循环处理行。用独立 LDS 位图原子标记活跃专家，CTA 同步后按编号压紧，最后发布计数。每行 slot、权重与全批专家集合均可单独校验。 |
| `multitoken_paged_attention_ck{,_pagedkv}_mi300.cuh` | BS=32 的实际生成代码把每个请求的 `MAX_TOKENS` 实例化为 32。每个 KV head 对应 8 个 Q head，旧 LDS 布局需要 247824 字节，worker 的动态 LDS 预算为 58368 字节。即使某一步实际 token 很少，数组起始偏移仍按模板上限计算。 | 按 Q、K、V、scores、softmax 与输出累加缓冲的字节数计算每块可容纳的 token。本模型每块最多 5 个。长 prefill 按顺序处理，使用正确的位置、因果前缀和已写入的 KV cache。编译期检查最终 LDS 布局。 |
| `python/mirage/mpk/persistent_kernel.py`、`argmax_mi300.cuh` | gang W13 的 M tile 数向下取整会漏掉非整齐 batch 的尾行。argmax 的各个 wave 也可能在上一行尚未读完 LDS 时写入下一行的部分最大值。 | gang W13 改为向上取整。argmax 完成跨 wave 读取后同步。并列最大值按较小的有效索引归约，与贪心参考的顺序一致。 |
| `demo/qwen3/demo_30B_A3B.py`、`experiments/{moe_smoke,b4_moe}.sh` | 默认只给 16 页，BS=32 时每个并发请求至少需要一页。旧 offline 入口解析了 `--max-new-tokens`，但运行时仍按原 `max_seq_length` 停止。旧计时按估计迭代数把总耗时拆分为 prefill/decode，BS>1 时还遗漏其他请求。 | 依据并发请求和实际序列上限配置页数，显式给少时提前报错。将生成上限传入 runtime，增加逐请求 token 对照，输出实测整批 prefill+decode 耗时及生成吞吐。驱动按 checkout 定位代码，分开保存每次编译输出。 |

另一次对照使用已修好路由和专家 GEMM、且 KV 页数足够的中间版本。BS=32 gang 运行仍在第一个生成位置返回 `-1`。修正 attention 布局后同配置通过了逐 token 对照。此次保留了 Fleet 的 XCD 任务分发和完成计数协议。历史记录关于 RMSNorm→gate 跨 XCD 可见性的推测，没有独立的真机证据把它认定为本次故障根因。

## 实机结果

- 模型快照 `ad44e777bcd18fa416d9da3bd8f70d33ebb85d39`，BF16，Transformers 4.57.1，PyTorch 2.12.0+rocm7.14.0，Python 3.12.3，主机 ROCm 7.14.1。Fleet 配置为 296 个 worker、8 个 scheduler。所有结果使用单卡，`USE_CK_FMHA=0`，普通 gate。
- 同一条 36-token 对话模板输入 `What is the capital of France?`。BS=1、32，分别运行两个 gang 开关全关和全开，共四种配置。每个请求都检查全部 12 个新 token。参考序列为 `[151667, 198, 32313, 11, 279, 1196, 374, 10161, 11, 330, 3838, 374]`。
- 跨页/EOS 对照使用 BS=32、page size=16、dense gang 开、expert gang 关。输入 `Reply with just the word Paris. /no_think`。32 个请求都完整匹配 `[151667, 271, 151668, 271, 59604, 151645]`，最后两个 token 对应 Paris 和 EOS。
- 单层对照使用种子 17、完整模型维度、按行独立的合成 logits 和带 NaN 哨兵的输出缓冲。BS=32 有 116 个活跃专家。两个实现的路由、活跃集合全部匹配。top-k 权重通过 `rtol=2e-6, atol=1e-7`。W13、SiLU、W2、加权残差输出的最大绝对误差依次为 `0`、`0`、`0.00048828125`、`0.0078125`，逐元素检查使用 `rtol=0.01, atol=0.002`。
- 把同一份 32 行 logits 喂给修复前后的路由 device 函数，并以 256 个线程启动，旧代码只有行 0–15 得到八个专家和有限权重。修复后行 0–31 全部通过。
- 额外测试覆盖了两个易遗漏的边界。BS=17 的 gang W13 包含第 17 行，90 个活跃专家，四个中间输出最大绝对误差均为 0。另以 32 行具有并列最大值的 logits 单独调用 argmax，旧实现有 32 行与 PyTorch 选取的首个最大值索引不同，修复后 32 行全部一致。
- 两个 batch 的逐 token 对照只覆盖上述提示和生成长度。长负载的退出状态、耗时与校验配置见[运行结果](../../experiments/results/mi300x_moe_baseline.json)。

## B4 长负载

相同长 prompt，32 个请求各生成 256 个 token，合计 8192 个。以下均为本机单次观测。

| dense gang | expert gang | 整批耗时，秒 | 生成 token/s |
| --- | --- | ---: | ---: |
| 开 | 开 | 24.887 | 329.17 |
| 开 | 关 | 20.629 | 397.10 |
| 关 | 关 | 42.861 | 191.13 |

三组配置各自的 32 条文本在组内一致。固定 dense gang，只切换专家调度，两组 B4 输出文本一致。另以同样的长 prompt 为全 gang、全非 gang 分别重跑 `--verify-greedy`。全 gang 的第一个请求在第 73 个新 token 首次与 Transformers 不同（Fleet 6174、参考 11221）。全非 gang 在第 144 个首次不同（Fleet 1752、参考 1096）。

在第 73 步另行挂接 lm_head 输出，151936 个真实词表 logit 全部有限。Fleet 的前两名 `ones` 和 `instructions` 同为 44.75，argmax 取较小 ID 6174。重新运行 Transformers 并保存各步分数，256 个参考 ID 完整复现。对应位置 `instructions` 为 44.75，`ones` 为 44.25。第 144 步的对照中，参考本身给 `This` 和 `For` 同样的 31.625，贪心选较小的 ID 1096。完整长序列可用于运行和计时。需要相同工作量的专家调度对照可固定 dense 路径，或使用上面的单层固定路由用例。

Fleet 的 combine 使用 FP32 权重，在 FP32 中累加残差和专家输出，最后转换为 BF16。Transformers 4.57.1 的 Qwen3 MoE 会先将路由权重转回激活精度，再将专家贡献累加到激活精度的输出，残差在后续步骤相加。这些舍入顺序确实不同。本次测量只能定位首次分歧的候选分数，无法将差值唯一归因到某个算子。[Transformers 参考实现](https://github.com/huggingface/transformers/blob/v4.57.1/src/transformers/models/qwen3_moe/modeling_qwen3_moe.py#L226-L264)

后续真机对照定位了两个分歧位置的数值原因，并已在只改变 Transformers 的 MoE 合并运算时复现第 144 步的两个候选分数。[长序列舍入排查](2026-11-28-MI300X-MoE-long-rounding.md)

## 在已配置的实例上复跑

宿主机执行下列命令进入本次容器并载入环境。首次下载权重时在原 `rocm` 容器补装了 Transformers 等 Python 依赖，正式构建和验证在独立的 `fleet-mi300x` 容器完成。checkout 和模型缓存在宿主机的持久挂载 `/shared-docker` 下。一次核验约需加载 57 GiB 权重并 JIT 编译，运行日志和每个配置生成的 task graph 位于 `/shared-docker/fleet-runs`。

```bash
docker exec -it fleet-mi300x bash
source /shared-docker/fleet-runs/env
cd "$MIRAGE_HOME"
BS=1  USE_GANG=0 USE_GANG_MOE=0 bash experiments/moe_smoke.sh
BS=32 USE_GANG=1 USE_GANG_MOE=1 bash experiments/moe_smoke.sh
```

单层 benchmark 使用 Fleet 的 `online_notoken` 入口，按图执行 router → W13 → SiLU → W2 → combine，用 PyTorch 对照每个中间输出。每个进程从独立目录启动，便于保留各自的 JIT 图和二进制。

```bash
(cd "$(mktemp -d)" && python "$MIRAGE_HOME/experiments/check_mi300x_moe.py" --batch 32)
(cd "$(mktemp -d)" && python "$MIRAGE_HOME/experiments/check_mi300x_moe.py" --batch 32 --gang)
bash "$MIRAGE_HOME/experiments/b4_moe.sh"
```

`USE_GANG` 控制 dense gang 任务，`USE_GANG_MOE` 控制其下的专家 gang 任务。研究专家调度时，可固定 `USE_GANG=1`，只切换 `USE_GANG_MOE=0/1`。B4 保留原驱动的长 prompt、BS=32、256 个新 token 和三种开关组合。计时覆盖一次 `mpk()` 的整批 prefill+decode，排除加载、JIT、参考模型和文本解码。单次计时不能确立性能排名。

## 在同款新镜像上重建

以下路径适用于本次使用的 Ubuntu 24.04 / ROCm 7.14 镜像。它的预装 PyTorch 在名为 `rocm` 的 Docker 镜像里。使用该镜像再建一个 Fleet 容器，可以保留原 PyTorch 版本。先在宿主机准备源码、固定的头文件依赖和 ROCm 开发包。

```bash
cd /shared-docker
git clone -b fix/mi300x-moe-baseline https://github.com/wqd008/fleet-chiplet-megakernel.git fleet
cd fleet
fetch_dep() {
  mkdir -p "deps/$1"
  git -C "deps/$1" init -q
  git -C "deps/$1" fetch --depth 1 "https://github.com/$2.git" "$3" &&
    git -C "deps/$1" checkout -q FETCH_HEAD
}
fetch_dep json nlohmann/json 8c391e04fe4195d8be862c97f38cfe10e2a3472e
fetch_dep cutlass NVIDIA/cutlass f3fde58372d33e9a5650ba7b80fc48b3b49d40c8
fetch_dep composable_kernel ROCm/composable_kernel ac18460782fadcd24aa321394c63dc284c90593b
mkdir -p /shared-docker/fleet-runs/sdk-debs
cd /shared-docker/fleet-runs/sdk-debs
apt-get download amdrocm-runtime-dev7.14 amdrocm-blas-dev7.14 amdrocm-hipblas-common-dev7.14
for f in ./*.deb; do dpkg-deb -x "$f" extract; done
docker run -d --name fleet-mi300x --device=/dev/kfd --device=/dev/dri --shm-size=16g \
  -v /shared-docker:/shared-docker -v /opt/rocm/core-7.14:/opt/rocm/core-7.14:ro \
  --entrypoint /bin/sleep rocm infinity
docker exec -it fleet-mi300x bash
```

继续在新容器里执行。host SDK 提供 hipcc/clang。额外的开发包补齐 CMake 的 hip-lang 配置和 rocBLAS 头文件。每次打开 Fleet 容器后载入同一份 `env`。

```bash
cd /opt/rocm
cp -as /opt/rocm/core-7.14/. .
cp -ran /shared-docker/fleet-runs/sdk-debs/extract/opt/rocm/core-7.14/. .
cat > /shared-docker/fleet-runs/env <<'ENV'
export MIRAGE_HOME=/shared-docker/fleet MIRAGE_ROOT=/shared-docker/fleet
export ROCM_PATH=/opt/rocm AMDGPU_TARGETS=gfx942 HF_HOME=/shared-docker/hf
export PATH=/opt/rocm/bin:/root/.cargo/bin:/opt/venv/bin:$PATH
export CMAKE_PREFIX_PATH=/opt/rocm
export LD_LIBRARY_PATH=/opt/rocm/llvm/lib:/shared-docker/fleet/build/abstract_subexpr/release:/shared-docker/fleet/build/formal_verifier/release:/opt/venv/lib/python3.12/site-packages/z3/lib:${LD_LIBRARY_PATH:-}:/opt/rocm/lib
export PYTHONUNBUFFERED=1
ENV
source /shared-docker/fleet-runs/env
cd "$MIRAGE_HOME"
pip install "cmake==3.27.9" "transformers==4.57.1" "accelerate==1.8.0" "z3-solver==4.15" \
  cython hatchling graphviz protobuf "tg4perfetto @ git+https://github.com/flashinfer-ai/tg4perfetto.git@2c1248a2f08e93c83fb312a544b701223c0d0bf3"
command -v cargo || (curl -fsSL https://sh.rustup.rs | sh -s -- -y --profile minimal)
pip install -e . --no-build-isolation --no-deps
python -c 'import torch, mirage; print(torch.__version__, torch.cuda.get_device_properties(0))'
python -c 'from huggingface_hub import snapshot_download; print(snapshot_download("Qwen/Qwen3-30B-A3B", revision="ad44e777bcd18fa416d9da3bd8f70d33ebb85d39", allow_patterns=["*.safetensors","*.json","*.txt","*.jinja"]))'
```

固定快照时，将上一步输出的本地快照路径传给 `MODEL`，例如 `MODEL=/shared-docker/hf/hub/models--Qwen--Qwen3-30B-A3B/snapshots/ad44e777bcd18fa416d9da3bd8f70d33ebb85d39 BS=32 bash experiments/moe_smoke.sh`。只编辑 HIP 任务头文件后，下次 demo 会重新 JIT。编辑 `src/kernel/*.cc` 后需先重新安装可编辑包。
