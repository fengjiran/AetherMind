# CPU GEMM 算子内多线程并行方案

**状态**：Draft，CPU-08，待复审。**版本**：0.3（2026-11-28）。

首个实验选用 FP32 identity Linear 的单 token Decode，测量多核读取权重节省的时间能否覆盖每次投影的派发与同步开销。线程数、启用阈值和加速比均待实测。[CPU 算子路线图](../operators/cpu-operator-evolution.md#34-线程与资源规划) · [GEMM 单线程基线与布局状态](../operators/gemm/README.md)

## 1. 生产入口与执行边界

首版沿用已注册的 FP32 Linear、现有 plain/identity 权重格式及串行 microkernel，首个并行实验限定为 identity Decode 的独立 Linear。计划构建时按现有规则解析 descriptor 和 recipe，启用线程池的 Runtime 须先按 §4.1 确定执行域。冷路径按实际形状、stride、线程预算确定分片，需要额外 workspace 的范围按 §3.2 先规划容量，再绑定地址。执行时从 kernel 调用上下文借用窄的同步并行接口，由 GEMM driver 派发。调用线程继续按原顺序执行计划，单次 Generate 同步返回。[FP32 Linear 绑定与入口](../../src/backend/cpu/kernels/linear/linear_entry.cpp) · [prepared kernel 调用入口](../../src/execution/kernel_invoker.cpp) · [产品边界](../product.md)

## 2. 输出 tile 分片

对逻辑矩阵乘法 `C[M,N] = A[M,K] × B[K,N]`，每个输出 tile 交给一个线程写入，由它按原内核顺序完成全部 K 归约。线程之间共享只读输入与权重，一次 GEMM 在所有分片结束后同步一次。首版采用静态分片，无需跨线程合并部分和。

| 场景 | 分片方法 | 选择依据 |
|---|---|---|
| Decode，M=1 | 按 N 方向的完整列 tile 数均分为连续区间，末段处理尾列 | 权重沿输出通道分工。实际线程数取单 token 延迟进入带宽平台期的最小值 |
| 短 Prefill，M 行块少 | 优先切 N，每个线程处理所领列区间内的全部行块 | 同一个 B panel 可跨行复用，完整行块可继续走 blocked driver |
| 长 Prefill | N 块充足时先按列分工。列块不足时再沿完整 M 行块拆成矩形 | 比较增加 M 分片带来的负载均衡收益与多个线程重读或重复打包同一 B panel 的成本 |

例如 `M=1, N=4096, K=4096`，若选择四个参与线程，各线程负责连续 1024 列，每列完成 4096 项归约。一般形状按 microkernel 的列宽确定边界，结合输出首地址、元素宽度和行 stride 检查相邻线程是否反复写同一缓存行。可用线程数上限取线程预算与独立 tile 数的较小值。

**先按完整形状与 stride 选 driver，再划分其外层 tile 循环。** FP32 AVX2 的 K 连续权重路径在 `N<16` 或 `M≤8` 时使用 full-N 的不打包直连微核（3×4 主微核，M 按 3 行分块，2/1 行余数专用 kernel）；`3≤M≤9、K≥128、N>16` 时使用按 16 列分组的直连微核。其余形状使用 6×16 panel driver。提前切小 M 或 N 可能改变选路、累加方式和 panel 复用。分片沿用完整问题的 tile 分解、数值安全检查与尾块处理。[AVX2 选路策略](../../src/backend/cpu/kernels/gemm/gemm_a32_b32_policy.h)

首轮 `M=1` 的 K 连续 AVX2 路径沿完整问题的四列点积组划分，最后一片接手原 driver 的 0–3 个单列尾部。缓存行检查可合并相邻完整组作为分片粒度。后续接入 packed-B 和融合投影时保留原权重的逻辑维度、分段列偏移及输出 stride，并覆盖起点落在 panel 内部的切片。[单行点积实现](../../src/backend/cpu/kernels/dot_product/dot_product_f32_avx2.cpp) · [GEMM 参数、布局与 driver 契约](../../src/backend/cpu/kernels/gemm/gemm_internal.h)

设完整列 tile 数为 Q，参与线程数为 P。对非空完整块取 P ≤ Q，按商和余数分配，各片的完整块数相差至多一块，最后一片另处理尾列；只有尾列时走串行。采集每片的块数、尾列数和执行时间，报告最慢片与平均片的差值。短 Prefill 沿 N 切分时，P 个线程可能各读一遍 A，逻辑读取量可达单次遍历的 P 倍。分别记录逻辑字节与可测的 cache miss、内存流量；若 A 重读抵消 B panel 复用收益，该形状改试 M 分片或保留串行。

## 3. 同步接口与资源契约

### 3.1 从 Runtime 到 GEMM driver

本提案将线程预算归入 `ExecutionRuntimeOptions::intra_op_threads`（拟新增），默认 T=1，零值无效。T 包含调用线程。首版按已验证的物理核集合取预算，每核一个执行线程；超过集合容量的显式配置在创建 Runtime 时报告错误。SMT sibling 作为后续独立实验。T=1 走现有串行入口。T>1 时 Runtime 启动 T−1 个 worker，所有 worker 完成绑核和浮点环境初始化并报告就绪后才交付 Runtime。部分启动或初始化失败时先停止并 join 已启动线程，再返回初始化错误。宿主串行使用 Runtime，在所有请求返回后销毁。[现有 Runtime 配置](../../include/aethermind/runtime/runtime_options.h)

下列 C++ 签名是拟新增的窄接口。共享契约只依赖基础类型；线程实现归 runtime，backend 无需包含 Runtime。区间按**完整问题中编号的输出 tile**计数，半开区间互不重叠且合起来覆盖全部输出；编号到 M/N 矩形的映射由已选 driver 定义。

```cpp
struct TileRange {
    size_t begin;
    size_t end;
};

struct TileTask {
    const void* args;
    StatusCode (*run)(const void* args, size_t slot, TileRange range) noexcept;
};

// IntraOpExecutor 的同步成员。ranges[0] 由调用线程执行。
Status RunTiles(const TileTask& task, std::span<const TileRange> ranges) noexcept;
```

- **传递与借用。** Session 在创建 ExecutionContext 时传入 Runtime 所有的 executor 借用句柄；LayerRunner 构造 KernelContext 时转交可空句柄。空句柄沿用串行 driver。具体 ranges 由 prepared bindings 在冷路径准备；每次调用的参数、权重、输出和 workspace 在 RunTiles 返回前保持有效。计划与 kernel 均不持有池的所有权。[ExecutionContext](../../include/aethermind/execution/execution_context.h) · [LayerRunner](../../src/execution/layer_runner.cpp) · [KernelContext](../../include/aethermind/backend/kernel_context.h)
- **发布与汇合。** Runtime 在建池时为每个 worker 预建可复用的任务槽、状态码和发布／完成代数。不同 worker 的槽分别按缓存行隔离。调用线程检查分片数量与容量后，将描述和范围写入本轮活动槽，以 release 发布与该槽上一次不同的任务代数，再唤醒对应 worker。worker 以 acquire 确认代数、执行回调、写入状态，再以 release 发布完成代数并通知调用线程。等待均按代数循环检查，调用线程以 acquire 观察全部活动槽完成后才复用。首轮采用 C++20 atomic wait/notify，空派发实测包含唤醒与汇合。
- **停止与回收。** 为每个 worker 等待的发布原子值保留一个终止值，任务代数分配跳过该值。正常销毁和部分启动失败都向每个已启动 worker 的发布原子值写入永久终止值，以 release 发布后逐一通知，再 join。worker 在首次检查及每次唤醒后以 acquire 读取该值，读到终止值即退出。停机前须已完成所有已发布任务，停机后关闭派发入口。此前各轮未参与派发而仍在等待的 worker 走同一退出路径。
- **浮点环境。** 首轮并行使用 round-to-nearest、渐进下溢（x86 MXCSR 的 FTZ/DAZ 均关闭）和屏蔽浮点异常的控制设置。worker 启动时设定并核对这些设置，回调保持控制设置。每次执行准入时复核调用线程当前的设置。若 ISA 准入通过而浮点设置不满足条件，本次执行沿用同一 driver 的串行路径。调用线程沿用宿主的控制设置，worker 产生的浮点异常标志保留在各自线程。[现有数值测试环境](../../tests/unit/backend/cpu/kernels/test_fp_environment_helpers.h)
- **再入与错误。** 调用线程和 worker 在回调范围内均用 RAII 维护 thread-local 深度。深度非零时，在当前线程按序处理内层任务的 ranges，使用内层调用自己的参数与 scratch，避免重入外层任务槽。正常路径按 slot 索引借用本次调用的独立 scratch。空输出直接成功；同一轮出现多个错误时，汇合后按最小失败分片索引将状态码转为 Status。普通错误终止本次执行。W16 数值回退请求单独写入对应分片的预建标志；所有分片完成且无普通错误时，才以 reference 覆盖整份输出。释放 arena、返回请求或提交 KV 均晚于最后一次 worker 访问。[W16 全量重算入口](../../src/backend/cpu/kernels/linear/linear_a32_optimized.cpp)

### 3.2 CPU-07 前置清单

| 责任与时点 | 带新增 scratch 的 Prefill 硬前置 | 验收 |
|---|---|---|
| CPU backend 在冷路径计算每片需求 | 对选定 driver 给出共享字节数、每个参与线程的 panel／累加缓冲大小和对齐。以包含 caller 的 P 计算总量：对齐的共享前缀 + P × 对齐的私有切片大小，检查对齐、乘法、加法溢出 | P=1、上限和溢出边界可独立复算 |
| execution 提供形状与 P，runtime 规划容量 | 共享的请求级规划先解析实际形状与 stride，按配置线程预算和形状策略生成各步分片与 `WorkspaceRequirement`，再由 runtime planner 计入对齐并分配 offset | 相同形状与配置得到相同的原始分片、字节数与对齐。峰值沿用 workspace 加上两阶段 activation 的较大值 |
| Session 负责准入与 arena，execution 绑定地址 | `Generate` 保留准入后选定的各步 P、ranges、offset 和 alignment，再预约 KV、分配 arena。execution 消费这份布局，按 slot 绑定独立切片并保持到汇合。池的常驻元数据单独计量 | 比对实际执行分片、arena 容量和准入布局，检查切片互斥、容量恰好／不足、OOM 传播和稳态零分配 |

`PlanResources` 复用请求级规划，报告配置线程预算和形状策略下的原始需求，保留超预算字节数供查询。对正生成 token 上限的请求，`Generate` 使用同一规划入口，先应用本次执行准入条件，再核对 workspace cap 与请求 payload cap。任一 cap 超限时逐步降低请求级线程上限，按相同规则重算所有分片及完整布局，直到两项均满足。线程上限降至 1 仍超限时返回现有预算错误。两个 cap 均为 0 时仍在 arena 分配前完成规划。验收覆盖两个 cap 均为 0、仅 workspace cap、仅 payload cap、两者同时生效，以及 cap 恰好容纳、降 P 后容纳和串行仍超限。核对 `PlanResources` 的原始报告、`Generate` 的准入布局及实际派发的 P。[资源查询契约](../../include/aethermind/inference/inference_session.h) · [Session 请求执行](../../src/inference/inference_session.cpp)

当前 planner 在建计划时接收已确定的每步 requirement。上述按形状与 P 解析需求是 CPU-07 的增量。直读 FP32 Decode 的任务槽由池预建，算子新增 scratch 为零，可与 CPU-07 同期推进。Prefill 的串行 profiling、切分对照和现有栈缓冲审计也可先做；使用额外 arena 切片的生产路径须通过表中三项。workspace lifetime 复用和 activation liveness 可独立排期。[现有 workspace 契约](../../include/aethermind/base/workspace_types.h) · [计划构建](../../src/execution/execution_plan_builder.cpp) · [workspace planner](../../src/runtime/workspace_planner.cpp)

## 4. 实施顺序

| 阶段 | 实施内容 | 进入下一阶段的证据 |
|---|---|---|
| O2 串行基线 | 冻结当前 FP32 Linear 的 descriptor、recipe、driver、实际形状与模型，分别测 prepared Decode、Prefill 及 Generate | 记录同机 A/A 噪声，按实际计划步骤列出首轮目标投影及其占 Decode 执行时间的比例 |
| FP32 Decode | 接通常驻线程池和同步接口，在 M=1 identity Linear 上按 N 分片。第一组实验轮转总量大于 LLC 的权重，并设置 hot 对照 | 验证单线程直通、失败收敛、稳态零分配与 TSAN，找到 streaming 延迟的带宽饱和点 |
| FP32 Prefill | 在已选 driver 内分配 N tile，随后对列块不足的形状试验 M/N 二维分片 | 分开验证短、长 prompt，比较重复打包成本、workspace 峰值、prepared 耗时和模型 Prefill 延迟 |
| 扩展 consumer 与精度 | 按生产 profile 接入 QKV、GateUp，再覆盖 W16 数值回退。B-panel 候选沿用其独立布局验收 | 分别验证融合输出段、权重偏移、精度与准备成本，每个新增范围单独作启用决定 |

### 4.1 采集机与依赖顺序

| 采集目标 | 拓扑与身份 | 用途 |
|---|---|---|
| 54H5MMI | Intel Core Ultra 9 285H，记录为 16 核、SMT off，WSL2，guest affinity 仅具咨询性 | 复用 FP32 identity 的单线程基线、验证采集脚本；虚拟化数据仅作本机诊断。[机器记录](../operators/gemm/benchmarks/54h5mmi-gemm.md) |
| 首轮启用验收机（待落实） | 目标规格为 Linux 裸机、单 socket、同一 NUMA node 至少 4 个可独占的同构物理核，支持 AVX2/FMA。实机型号、主机名和可用核数在采集前登记 | 在相同核集合比较 T=1/2/4，再按实际预算扩展，完成 TSAN、频率受控的 scaling 与模型验收 |

**建池与准备。** 首版限定受控 Linux 同构执行域，宿主在执行期间保持在线 CPU、cpuset 和线程亲和性稳定。Runtime 核实 topology、允许的 affinity mask、线程可运行的各核及其 OS 向量状态，以 ISA 能力交集应用 CPU feature policy。每个 worker 固定到一个指定物理核并回读实际掩码，为调用线程预留一个核。Runtime 在查询 recipe、预打包及选核前，将执行域的有效 ISA 提供给 CPU backend，并对准备期运行 ISA 特化代码的调用线程应用同一执行域约束。执行域无法核实则拒绝 `T>1` 配置。[模型准备顺序](../../src/inference/executable_model.cpp) · [CPU 内核解析](../../src/backend/cpu/cpu_backend.cpp)

**执行准入。** 启用线程池的计划在每次执行进入首个已绑定内核前，核对当前执行域仍满足准备时的 ISA、在线 CPU 和 affinity 约束。`Generate` 在预约 KV 前完成该检查，低层 `ExecutionPlan` 入口和基准复用该检查。核对各 worker 的实际掩码，并在调用线程当前掩码允许时将其临时收窄到预留核，回读确认后才进入计划。收窄后在每条退出路径恢复调用线程原掩码并检查结果，恢复失败时报告错误。发现执行域失效或无法证明有效时返回 `FailedPrecondition`，由宿主在重新验证的 Runtime 上重新准备模型后再试。已绑定 descriptor、recipe 和 driver 的计划以执行域验证通过为调用前提，包括 `P=1` 的运行。[已绑定内核调用入口](../../src/execution/kernel_invoker.cpp) · [FP32 Linear driver 绑定](../../src/backend/cpu/kernels/linear/linear_entry.cpp)

多 socket 的权重 placement、first-touch 归 Runtime 与模型准备阶段，跨 node 的性能单独立项。[GEMM threading 与 NUMA](../operators/gemm/cpu-gemm-optimization.md#47-threading-与-numa)

先完成 O2、接口审查和目标机登记，再在该机采集 Decode 启用证据。Prefill 共用已验证的池与失败处理，新增 scratch 另受 §3.2 约束。与 11 号精度工作共享裸机时，为其 AVX-512 真机补证保留独立窗口；与 13 号验证工作复用模型、正确性 fixture 和构建记录。性能窗口独占主机，TSAN、其他基准和模型验证错峰执行。裸机尚未落实时可推进接口、测试与 WSL2 诊断，启用决定等待裸机证据。[11 号精度方案](11-fp16-bf16-execution-support.md) · [13 号验证方案](13-deepinfer-quality-and-validation.md)

## 5. 验收与启用条件

**首轮止损规则。** 对每个目标 shape、P 与缓存状态，以墙钟测串行整算子和相同 P 的空回调派发至汇合。若稳定测得空派发已达到或超过串行时长，该组合记为 Rejected，停止调阈值。若完整路径的配对收益落入同组 A/A 噪声，记为 Needs More Data 并结束该轮，沿用串行。若所有目标 Decode 组合均触发止损，暂停 Decode 推广；新的同步机制或负载证据可作为独立实验重新立项。负结果和原始数据同样归入对应机器记录。

1. **正确性与确定性。** 用独立 reference 对照，覆盖空 M/N、零 K 写正零、奇数尺寸、tile 边界、支持的 stride、非有限值和数值回退。固定线程数重复运行。保持相同指令与累加顺序时，对串行和并行结果逐位对照。Decode 覆盖 `N mod 4` 的全部尾部，Prefill 覆盖 `M=8/9/10、K=127/128、N=15/16/17` 的选路边界。用能产生次正规结果的输入验证 worker 的浮点设置，并覆盖 Runtime 建立后调用线程改变舍入模式或 FTZ/DAZ，以及换调用线程后的派发或串行回退。
2. **执行边界与回收。** 在模型准备后、首次 `Generate` 前将调用线程掩码改为排除预留核，验证 `FailedPrecondition` 发生在 KV 预约和任何 kernel 调用前。注入绑核或回读失败，核对成功和执行错误时的掩码恢复。用带超时的用例验证空闲销毁、部分启动失败以及 `P<T` 派发后销毁，检查所有已启动线程均完成 join。注入 worker 回调错误，验证汇合后返回且没有迟到写入。运行 TSAN，并在全进程 malloc-family 检查中覆盖实际发生派发的 prepared Decode。
3. **派发阈值。** 测不同 T 的空派发与完成屏障耗时，扫描 1、2、4 等参与线程数直至目标机器预算。Decode 分 hot 与 streaming 记录延迟和带宽；Prefill 按 M/N/K、线程数和切法记录耗时与吞吐。先在单 socket 上测饱和点，记录 affinity、SMT 和有效 ISA。小任务或收益落在噪声内的形状继续使用串行路径。
4. **生产收益。** 在同机同配置下交错运行独立进程，用原串行实现分别对照新实现 T=1 和候选线程数。依次测 registered/prepared Linear、ExecutionPlan、真实 Generate 的 Prefill 延迟和 Decode ms/token，分开记录准备与稳态。启用范围须同时满足正确性与资源门禁、T=1 无可辨回退、目标线程数的配对收益超过该组 A/A 噪声。阈值按已验证的机器、phase、dtype、布局和形状记录。

**模型派发证据。** 首轮用 O2/identity 模型的实际计划确认独立 Linear 目标，检查 `o_proj`、`down_proj` 和 `lm_head` 的 shape、driver、recipe 与各自的 Decode 耗时占比。QKV 与 GateUp 按融合步骤统计耗时，留到扩展阶段采集并行证据。对与计时组配置一致的独立验证轮，记录每个目标步骤的 T、实际 P、执行次数及 `RunTiles` 派发次数。prepared Linear、ExecutionPlan 和 `Generate` 各自核对这组数据。实际发生 `P>1` 派发的结果用于并行收益裁决，零派发结果归入串行对照。[Llama 投影构建](../../src/model/llama_dense_graph_builder.cpp) · [O2 融合流水线](../../src/compiler/optimize_graph.cpp)

**频率与功耗对照。** 在裸机上为 T=1 和 T>1 使用相同的 governor、turbo、包功耗限制、亲和性策略和预热条件。优先固定双方均可持续的 P-state，逐进程核实计时窗口的有效频率，并记录包能耗或平均功耗、温度及节流状态。无法锁频时按活动核记录有效频率和包功耗；仅对频率区间可比且无节流的样本解释并行 scaling。另以部署默认 DVFS 单列报告实际端到端墙钟延迟，保留所有样本及分组理由。每个 T 采同配置 A/A 与空派发，原实现对新 T=1 单独成对。WSL2 的预热频率漂移和不可控迁核会造成跨进程偏移；缺少可核实的频率或拓扑时，结论限于诊断。[噪声与跨进程偏移](../operators/gemm/cpu-gemm-optimization.md#681-噪声-floor-是机器属性必须按机器按组量化)

每轮 O4 实验按工作流保存 commit、构建配置、实际 descriptor/recipe、线程与拓扑、命令、配对样本和 raw 路径，将决定追加到对应算子的单机基准记录。[算子开发与优化工作流](../guides/operator-development-workflow.md) · [GEMM 优化提案](../operators/gemm/cpu-gemm-optimization.md)

## 修订记录

| 版本 | 日期 | 变更 |
|---|---|---|
| 0.2 | 2026-11-26 | 根据首轮评审补充同步接口、CPU-07 依赖、ISA 与拓扑约束、采集顺序、DVFS 对照和止损规则，并补列尾块不均与 A 重读的测量项。[首轮评审](14-cpu-gemm-intra-op-parallelism-review.md) |
| 0.3 | 2026-11-28 | 根据复审明确 ISA 执行准入、worker 停机与浮点环境、请求级 scratch 规划和模型派发证据，并按当前 AVX2 选路修订分片验收。 |
