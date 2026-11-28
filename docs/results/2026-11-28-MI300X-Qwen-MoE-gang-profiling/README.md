# MI300X 上的 Qwen MoE megakernel：Fleet gang 调度的收益与 W2 性能回退

2026-11-28 · 单张 MI300X · Qwen3-30B-A3B · BF16

在同一批请求上，Fleet 默认普通 megakernel 耗时 **16.011 s**，QKV/O 与两个专家投影全部开启 gang 后耗时 **9.192 s**，表面上加速 **1.74×**。但只把 gang 支持编入普通版，保留完全相同的任务图、实际执行零个 gang 任务，耗时就降至 **8.027 s**。相对这条编译条件匹配的基线，全开 gang **慢 14.5%**。最快的已测组合是 **QKV/O 和 W13 开 gang，W2 保持普通调度**，耗时 **7.362 s**，加速 **1.09×**。

这两个结果有不同的来源。普通任务图的双向填充实验将近两倍的耗时差定位到 worker 的片上共享内存（LDS）布局。保持编译宏和 QKV/O 调度相同，单独给 W2 开 gang，两组对照都让整批耗时增加约 **25%**。

## 实验口径

- **比较对象。** 普通版与 gang 版均由同一版本的 Fleet 生成，执行完整的 48 层 Qwen3-30B-A3B。普通版保留 MI300X 后端共有的 XCD 本地队列和分层事件计数。“全开”指对注意力的 QKV 投影、输出投影 O，以及专家的 gate/up 投影 W13、down 投影 W2 四处开启 gang。各组均设置 `USE_CK_FMHA=0`，使用相同的 attention 实现。[被测代码 e494b6e](https://github.com/wqd008/fleet-chiplet-megakernel/tree/e494b6e757fc60493354693c20c50e138399bf64) · [模型构图入口](https://github.com/wqd008/fleet-chiplet-megakernel/blob/e494b6e757fc60493354693c20c50e138399bf64/demo/qwen3/demo_30B_A3B.py#L270)
- **平台与模型。** 单张 MI300X VF（gfx942），8 个计算芯粒（XCD），304 个 CU，296 个 worker、8 个 scheduler。ROCm 7.14.1、PyTorch 2.12.0+rocm7.14.0、Transformers 4.57.1。模型为 BF16，128 个专家，每个 token 选择 8 个，权重快照为 `ad44e777bcd18fa416d9da3bd8f70d33ebb85d39`。
- **负载与正确性。** 32 个请求重复同一条 94-token 的 RISC/CISC 提示，每个请求 greedy 生成 64 个新 token，忽略 EOS。每轮调度预算为 32 个 token。对保存的每次运行检查了请求长度、32 行输出的一致性，以及输出 ID 与 Transformers 参考前缀的逐项相等。证据包中 70 条运行记录的完整 2,048-token 输出矩阵哈希相同。结论适用于这个固定前缀和并发度。长序列另有逐 token 对照。[正确性基线](../2026-11-28-MI300X-MoE-baseline.md) · [长序列验证](../2026-11-28-MI300X-MoE-long-rounding.md)
- **计时。** 每个配置独立加载、编译并预热一次，每次测量前重置请求和输出状态。GPU event 覆盖整批 prefill、decode 及批次调度。模型加载、JIT 编译和输出拷回位于计时区间之外。表中取同一进程内无插桩重复运行的中位数，吞吐为 2,048 除以整批秒数。预热、硬件计数和插桩均单独记录。

## 完整模型实测

| 配置 | QKV/O | W13 | W2 | 无插桩计时次数 | 中位耗时（s） | 新 token/s |
|---|---|---|---|---:|---:|---:|
| 默认普通版 | 普通 | 普通 | 普通 | 5 | 16.011 | 127.91 |
| 普通版，编入 gang 支持 | 普通 | 普通 | 普通 | 3 | **8.027** | **255.14** |
| 仅稠密投影 gang | gang | 普通 | 普通 | 5 | 7.542 | 271.55 |
| 稠密投影 + W13 gang | gang | gang | 普通 | 3 | **7.362** | **278.20** |
| 稠密投影 + W2 gang | gang | 普通 | gang | 3 | 9.416 | 217.50 |
| 全开 gang | gang | gang | gang | 5 | 9.192 | 222.81 |

原 demo 的 `USE_GANG`、`USE_GANG_MOE` 两个开关分别取 `0/0`、`1/0`、`1/1`，即可得到默认普通版、仅稠密投影版、全开版。三组五次计时范围依次为 **15.998–16.019 s、7.531–7.546 s、9.185–9.195 s**。另两组专家消融通过测量驱动分别选择 Fleet 已有的 W13 和 W2 实现。

![同一任务图的编译对照，以及分别切换 W13、W2 的完整模型耗时](matched-controls.png)

## 为何普通版有两条基线

对完全相同的普通任务图添加编译宏 `-DMPK_ENABLE_GANG_TASKS`，三次耗时为 8.018–8.030 s。两组任务图文件逐字节相同，生成的 HIP 源码在归一化进程内设备地址后也相同。作为另一项对照，只替换普通 QKV/O 的 CK 计算 tile，保持其任务分片和调度，耗时为 **16.183 s**。仅改变这个 tile 无法复现近两倍的性能变化。

反汇编显示，打开宏后，worker 的静态 LDS 从 2,008 B 变为 2,016 B。为检验这个差异，在两个版本中分别给每个 worker 增加一个 8 B 静态 LDS 数组，只在启动时写一次。四组都执行相同的普通任务图。

| 是否编入 gang 支持 | 额外填充 | worker 静态 LDS | 字节数对 16 取余 | 中位耗时 |
|---|---:|---:|---:|---:|
| 否 | 0 B | 2,008 B | 8 | 16.011 s |
| 否 | 8 B | 2,016 B | 0 | **7.963 s** |
| 是 | 0 B | 2,016 B | 0 | **8.027 s** |
| 是 | 8 B | 2,024 B | 8 | 16.085 s |

两组加填充配置各取两次无计数器运行的中位数。加上相同的 8 B，原先慢的版本变快、原先快的版本变慢，各自的 VGPR 数和 SGPR spill 数保持一致。四个 worker 二进制均含 722 条静态 `ds_read_b128` 和 381 条 `ds_write_b128` 指令，地址常量随 LDS 布局变化。两组加填充版本的 `LDSBankConflict` 均值在快配置为 5.60%、慢配置为 0.23%。证据支持该 worker 对 LDS 布局及对齐敏感。将代价进一步分配到特定指令，需要指令级测量。因此，**16.011 s 适合报告默认配置差异，8.027 s 适合作为相同编译宏下普通任务图的参照**。

## 全开后退化发生在 W2

固定 QKV/O gang，W13 保持普通时，单开 W2 让整批从 **7.542 s 增至 9.416 s**。W13 已开 gang 时，开 W2 让整批从 **7.362 s 增至 9.192 s**。两组都增加 **24.9%**。反过来，W2 保持普通时，单开 W13 节省 0.180 s。独立开关实验将 W2 的代价与 W13 的收益区分开来。

在独立插桩运行中，记录每个 worker 在依赖满足后开始执行任务、到块内同步结束且即将发出完成事件的设备时间戳。观察第 1、100、175 轮，分别覆盖起始 prefill、混合批次和尾部 decode，有效 token 行数为 32、32、8。每轮均观测到 8 个 XCD 各 37 个 worker。下图展示第 100 轮、第 24 层（从 0 计），每根条带对应同一算子首个 worker 开始到末个 worker 结束的时间范围。

![第 100 轮第 24 层普通版、全开及仅稠密 gang 的实测算子时间线](operator-timeline.png)

下表按模型顺序计算各阶段使最晚完成时刻向前推进的时间，再跨 48 层累加。相邻算子重叠的时间只计一次，阶段间隙也在内。全轮一行包含表中省略的算子。

| 第 100 轮（ms） | 默认普通版 | 仅 QKV/O gang | 全开 gang |
|---|---:|---:|---:|
| QKV 投影 | 5.01 | 0.74 | 0.73 |
| Attention | 11.03 | 10.82 | 10.95 |
| O 投影 | 10.05 | 1.04 | 1.05 |
| W13 | 19.84 | 10.00 | 9.27 |
| W2 | 29.17 | **12.25** | **21.36** |
| 全轮跨度 | 80.59 | **38.47** | **47.25** |

从仅 QKV/O gang 到全开，这一轮总跨度增加 **8.78 ms**。其中 W2 增加 **9.11 ms**，W13 缩短 **0.73 ms**。第 1 轮的 W2 也从 11.67 增至 20.80 ms，第 175 轮从 12.38 增至 21.45 ms。第 100 轮两组的各层活跃专家数范围均为 51–81，中位数均为 63.5，这项统计只核对了活跃专家的数量。

### 普通 W2 和 gang W2 如何给 worker 分工

普通 W2 每层生成 256 个任务描述符。scheduler 将一个任务派给一个 worker。worker 负责一个输出列分片，遍历压缩的活跃专家列表，对每个专家查询哪些 token 选中了它，再沿本任务的输出列做计算。路由表给出的 top-k 槽位决定从哪里读取该 token 的中间激活。不同列分片可能重复查询同一个专家与 token 的关系。[普通 W2 的循环顺序](https://github.com/wqd008/fleet-chiplet-megakernel/blob/e494b6e757fc60493354693c20c50e138399bf64/include/mirage/persistent_kernel/tasks/mi300/moe_linear_mi300.cuh#L140)

Gang W2 每层生成 8 个描述符。每个 XCD 取得一个任务，scheduler 将它分发给一组本地 worker，worker 按本地编号跨步领取 tile。程序将“专家槽、token 行、输出列 tile”展平成候选位置，再检查专家是否活跃、当前 token 是否选中它。活跃专家列表只能回答“这一批用到哪些专家”，worker 仍要查路由表才能知道“这个专家负责哪些 token”。[gang 任务分发](https://github.com/wqd008/fleet-chiplet-megakernel/blob/e494b6e757fc60493354693c20c50e138399bf64/include/mirage/persistent_kernel/persistent_kernel.cuh#L1644) · [gang W2 的索引和提前退出](https://github.com/wqd008/fleet-chiplet-megakernel/blob/e494b6e757fc60493354693c20c50e138399bf64/include/mirage/persistent_kernel/tasks/mi300/gang_moe_linear_mi300.cuh#L284)

在 32 行全部有效时，gang W2 每层遍历 **128 个专家槽 × 32 行 × 32 个列 tile = 131,072** 个候选位置。top-8 路由只选出 **32 × 8 = 256** 个有效的 token–专家对，对应 **8,192 个**实际 GEMM tile。余下的位置可以提前退出，但仍要定位并判断。**6.25% 是候选位置中有效工作的比例**。独立开关和时间线已经测实 W2 回退，候选遍历、有效 tile 计算和同步各自贡献多少，仍需在 W2 内部计时。后续框架可以试验在路由阶段按专家生成紧凑的 `(token, top-k 槽位)` 列表，将列表构造与分发时间一并计入比较。

## 性能回退与缓存改善同时出现

使用 ROCprofiler-SDK 的设备级计数覆盖并发运行的 worker 和 scheduler HIP kernel。每个主配置按三组计数器分别重放完整批次，每组两次。下表取两次均值，L2 命中率用 TCC 命中数除以命中与未命中数之和。容器缺少 `SYS_PERFMON`，SDK 提示无法锁定设备进行独占计数。原始重复值和 64 MiB 读写校验均保存在证据包中。[AMD 设备级计数文档](https://rocm.docs.amd.com/projects/rocprofiler-sdk/en/docs-7.14.1/api-reference/counter_collection_services.html)

| 配置 | L2 命中率 | 显存读取（TiB） | 显存写入（GiB） |
|---|---:|---:|---:|
| 默认普通版 | 48.15% | 10.190 | 56.73 |
| 仅 QKV/O gang | 45.81% | 10.034 | 43.59 |
| 全开 gang | 55.25% | 8.239 | 43.46 |

从仅 QKV/O gang 到全开，L2 命中率增加 **9.45 个百分点**，整批显存读取减少 **17.9%**，但耗时增加 **21.9%**。整卡计数说明总体访存得到改善，算子时间线和独立开关实验则说明 W2 的额外耗时超过了收益。跨 XCD 链路字节数和 W2 独占的显存流量仍需分别测量。

![整批耗时与显存读取量](performance.png)

## 后续研究如何引用这组结果

衡量新框架的调度与分块策略，可用 **8.027 s / 255.14 个新 token/s** 作为同编译宏的普通基线。比较新框架与 Fleet 在既有实现中能达到的性能，可用 **7.362 s / 278.20 个新 token/s** 作为最强已测组合，并注明专家投影由测量驱动分别选择。仅使用原 demo 自带的两个开关时，最快配置是 **7.542 s / 271.55 个新 token/s**。复用这些数值时，应同时给出提示分布、并发、输出长度、正确性检查和计时边界。

### 数据与复现

[汇总数据 JSON](summary.json) · [交互式 worker 时间线，可拖入 Perfetto](worker-timeline.json.gz) · [原始计时、生成代码、计数器与复现脚本（ZIP）](fleet-mi300x-evidence.zip)

ZIP 中的 `runs/` 保存每次完整输出的哈希、代表请求的全部 ID、计数器 CSV、日志及三个采样窗口的原始 trace。`analysis/manifest.json` 保存被测提交、参考 ID 与生成文件的 SHA-256。`scripts/` 包含实验驱动和插桩。证据包 SHA-256 为 `cf2e9718d02f5f6a9645e8956abed02f68b7d0791d92d53cfab33ec847792734`。

在原 MI300X 实例的 `fleet-mi300x` 容器中，使用已配置的 ROCm 环境和已缓存的模型快照，从本报告目录运行以下命令可重放实验。命令会打印本次运行的输出目录。

```bash
source /shared-docker/fleet-runs/env
run_dir=$(mktemp -d)
unzip -q fleet-mi300x-evidence.zip 'scripts/*' -d "$run_dir"
export P="$run_dir/scripts"
mkdir -p "$P/evidence"
echo "$P"

BS=32 LENGTH=64 REPS=5 bash "$P/batch.sh" plain dense all
bash "$P/controls.sh"
bash "$P/expert_controls.sh"

python "$P/build_counter.py"
g++ -O2 -std=c++17 -shared -fPIC -D__HIP_PLATFORM_AMD__=1 -I/opt/rocm/include "$P/device_counter.cpp" -L/opt/rocm/lib -lrocprofiler-sdk -o "$P/device_counter.so"
bash "$P/profile_batch.sh" pmc plain dense all
bash "$P/lds_controls.sh"
python "$P/make_trace.py"
bash "$P/profile_batch.sh" trace plain dense all
python "$P/analyze.py"
```
