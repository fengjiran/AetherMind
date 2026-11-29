# KV Cache 与 CPU Attention 能力演进方案

- **状态**: In Progress
- **版本**: 1.4
- **日期**: 2026-11-28
- **产品边界**: [AetherMind 当前产品 PRD](../product.md)；CPU-only、单请求、同步 Generate、静态 KV
- **架构边界**: [AGENTS.md](../../AGENTS.md) §2.1；`kv_cache` 拥有 KV 物理状态域，Runtime 按值聚合 Manager，execution 建立窄绑定，backend 执行 kernel
- **相关历史草案**: [05 号 KVCache Manager 演进方案](05-kv-cache-manager-evolution.md)（已被本提案取代；其接口草图不得视为当前实现）
- **算子工作流**: [算子开发与优化工作流](../guides/operator-development-workflow.md)

## 1. 结论与范围

| 能力 | 当前状态 | 后续范围 |
|---|---|---|
| 静态 KV 正确性与资源 | owner/generation 校验、完整 plan 提交、布局规划和分阶段 payload 限额已实现 | 维护单请求、连续预分配合同。全局多模型内存计量与 RSS 指标按独立需求立项 |
| KV 精度 | C++ 已交付限定的 FP16/BF16 KV 模型路径。支持组合按[产品能力矩阵](../product.md#14-当前能力与验证状态) | 新增组合按 [11 号精度提案](11-fp16-bf16-execution-support.md)补齐执行与数值证据 |
| CPU Attention | CPU-04 的 AVX2 SIMD、Decode GQA/KV 复用与 Prefill 双行分块已完成本机限定验收 | 以当前生产路径为基线，由长 context profiling 决定下一轮优化 |
| Paged KV / PagedAttention | 长期条件项 | 多 active requests、跨请求 prefix reuse 或实测静态预留浪费达到立项条件时，按[§4.3](#43-paged-kv-立项与生产验收)评估 |

这里的 PagedAttention 指非连续 KV block 的寻址与其配套 kernel；FlashAttention 指 exact Attention 的 I/O-aware 分块计算。二者分别改变**物理 KV 管理**和**Attention 算法/数据移动**，可以组合，但不互为前置条件。当前产品不需要引入第二套 Graph IR、在 operators 中表达 page/block id，或以 GPU FlashAttention 的结果推断 CPU 收益。

## 2. 现状分析与证据边界

### 2.1 已验证的当前实现

| 事实 | 代码/测试依据 | 边界 |
|---|---|---|
| `Runtime` 按值持有单个 `KVCacheManager`；Manager 属于 `kv_cache` 源模块，使用 K/V 两块连续 `Buffer` 和单个 `KVCacheSessionState`，Buffer 由 `Init` 收到的 `Allocator&` 分配 | [KV manager](../../include/aethermind/kv_cache/kv_cache_manager.h)、[实现](../../src/kv_cache/kv_cache_manager.cpp)、[分配入口](../../include/aethermind/memory/allocator.h) | 同一时刻只允许一个 reservation；Manager 只借用该 allocator 引用、不保存它，plane 存储与其余受管存储使用统一分配策略，没有 block table、prefix cache 或多请求调度 |
| `KVCacheStorage` 按值拥有 layout 与 K/V Buffer；`KVCacheSessionView` 仅借用 Manager 的 storage/session state 并经 storage 读取布局，`valid()` 检查 generation；Manager 在 Reset/Release 校验这两个借用指针的身份 | [KV view](../../src/kv_cache/kv_cache_session_view.cpp)、[KV manager](../../src/kv_cache/kv_cache_manager.cpp) | view 可复制；Manager 必须长于所有 view、保持地址稳定，访问由调用方串行化 |
| `LayerRunner` 完整 plan 成功后提交 KV watermark；`KVCacheUpdate`/`Attention` 已有窄绑定与真实 tiny Llama 执行证据 | [LayerRunner](../../src/execution/layer_runner.cpp)、[M4/M5 测试](../../tests/unit/inference/test_direct_prefill_decode.cpp) | 这是正确性 baseline；不等于 KV 生命周期全部边界已经验证 |
| CPU KVCacheUpdate 与 Attention 已注册 F32、F16 和 BF16 KV 的受支持组合。C++ 模型路径包括 W16/A32 + KV16 和已验收的 FP16/BF16 A16 | [KVCacheUpdate entry](../../src/backend/cpu/kernels/kvcache_update/kvcache_update_entry.cpp)、[Attention entry](../../src/backend/cpu/kernels/attention/attention_entry.cpp)、[KV16 模型验收](11-fp16-bf16-execution-support.md#44-p3独立-16-bit-kv) | 同一 Runtime 的 K/V planes 共享同一 scalar dtype。独立 CLI 和 C ABI v1.0 为 strict FP32，完整组合与覆盖范围见[产品能力矩阵](../product.md#14-当前能力与验证状态) |
| `PlanKVCacheLayout` 计算物理 plane 字节数。RuntimeBuilder 在分配前检查 `KVCacheRuntimeOptions::max_bytes`。workspace、请求、模型与 packed payload 限额分别在对应入口检查 | [布局规划](../../src/kv_cache/kv_cache_layout.cpp)、[RuntimeBuilder](../../src/runtime/runtime_builder.cpp)、[资源预算指南](../guides/resource-budgeting.md) | 低层 `KVCacheManager::Init` 的合同是几何校验和分配。物理规划支持的 dtype/lanes、CPU descriptor 支持的组合和模型入口准入各有独立校验 |
| FP32 Attention reference 对每个 query/head 扫描 K 两遍，第二遍读 V。生产路径已有 SIMD、Decode GQA/KV 复用和 Prefill 双行分块 | [reference 实现](../../src/backend/cpu/kernels/attention/attention_a32_kv32_reference.cpp)、[优化合同](../operators/attention/attention-optimization.md)、[本机验收](../operators/attention/benchmarks/desktop-qhihogq-attention.md) | reference 和现行优化路径均避免物化完整 score 矩阵。选路与性能证据按精度、shape、ISA 和请求阶段限定 |

[tests/unit/kv_cache/test_kv_cache_manager.cpp](../../tests/unit/kv_cache/test_kv_cache_manager.cpp) 覆盖基本 reserve/reset/release、越界、cross-manager Reset/Release 拒绝、成功或失败 re-init 后旧 view 永不复活，以及未借用 view 时的 Manager 移动。下述旧行为保留为缺陷背景，当前实现与验证边界分别说明。

### 2.2 已修复的 re-init generation 回退

旧实现中，[`KVCacheManager::Init`](../../src/kv_cache/kv_cache_manager.cpp) 将 `slot_` 赋为默认值，generation 重新从 0 开始；[`ReserveForSession`](../../src/kv_cache/kv_cache_manager.cpp) 随后将其增至 1。旧 view 保存的同一个 slot 地址与 generation 1 因此重新匹配，使其可访问新 KV storage。

2026-09-24 的临时复现结果为 `old_view_revalidated=1 fresh_view_valid=1`。2026-10-11 的修复在 Init 清空 reservation 时保留 generation，成功预约前检查上限并递增。Release 在上限仍完成清理，后续预约返回 `kOverflow`。Init 继续释放原 storage 与 active reservation，包括初始化失败的情形。Manager 回归覆盖 active view 副本、已释放副本，以及失败 re-init 后再次初始化和预约。

generation 达到上限时，[View 单测](../../tests/unit/kv_cache/test_kv_cache_commit.cpp)通过构造最终 `Idle` 状态验证旧 view 失效且提交被拒绝。Manager 分支的静态核对覆盖饱和时成功 Release，以及下一次 Reserve 返回 `kOverflow`。

### 2.3 已修复的跨 Manager 操作

旧实现的 [`ResetSession` 与 `ReleaseSession`](../../src/kv_cache/kv_cache_manager.cpp) 仅检查 `view.valid()`；A 的 view 可被 B 接受并错误修改 B 的 slot。历史复现为 `cross_release_ok=1 a_view_valid=0 b_view_valid=0`。2026-10-11 的修复增加了 borrowed owner 指针身份检查，再验证 reservation 是否仍有效；当前 layout 归 storage 持有，因此检查 view 的 storage/session-state 指针均属于当前 Manager。foreign 或 stale view 被拒绝，两个 Manager 的 reservation、watermark 与 view 均保持原状态。Manager 禁止复制，移动仅允许在没有任何 borrowed view（包括 stale 副本）时进行；它不承诺 Manager 销毁或非法移动后访问 view 的安全性。

### 2.4 提交入口与调用前提

现行公开接口为 [`KVCacheSessionView::CommitAppend(begin, end) const noexcept`](../../include/aethermind/kv_cache/kv_cache_session_view.h)。View 校验 generation、lifecycle、append range 和容量，失败时保持提交水位与 lifecycle。成功调用会更新 Manager 持有的会话状态。完整 plan 成功且每层写完同一 append range 是调用方前提，生产路径由 `LayerRunner` 验证。接口沿革与对应证据见 §5.2。

## 3. 目标职责与不变量

| 模块 | 职责 |
|---|---|
| inference | `InferenceSession` 管理一次请求的 reservation 和失败清理 |
| runtime | `RuntimeBuilder` 检查分配前的 KV payload 上限，Runtime 按值持有 Manager |
| kv_cache | Manager 管理布局、物理存储与单 reservation，校验 owner/generation 并维护提交水位 |
| execution | `LayerRunner` 建立窄读写绑定、追踪每层写入状态并在整个 plan 成功后提交 |
| backend | kernel 消费经解析的布局、访问区间和数据指针 |

1. `ResetSession` 与 `ReleaseSession` 要求 view 借用当前 Manager 的 storage 和 session state，且对应有效 reservation 的 generation。
2. `Init` 与 `ReleaseSession` 使旧 view 永久失效。后续预约递增 generation，并在计数耗尽时拒绝预约。`ResetSession` 保留 reservation 和 generation，既有 view 副本保持有效，提交水位归零，下一次 append 必须完整执行 Prefill。
3. 常规读取（`ValidateRead`、`KeyData`、`ValueData`）限于 `[0, committed_end)`。同一 plan 的 Attention 只有在 `LayerRunner` 确认本层 KVCacheUpdate 成功后，才可访问本层的 append window，并按各 query 的绝对位置执行 causal 限制。低层 `BindLayerForRead` 校验窗口边界，扩展窗口的写入完成证明由调用方提供。
4. 整个 plan 成功且每层写完同一 append range 后才推进提交水位。失败可留下未提交字节，后续 plan 仍只继承原提交水位。重试须先重写对应区间，才能在同层 Attention 中再次开放该窗口。
5. 模型 context limit、物理 KV capacity、requested reservation 和实际 committed tokens 分开记录，容量和字节计算检查溢出。
6. 优化路径的 layout/dtype 合同与绑定一致。reference kernel 保持独立，用于数值对照。
7. Decode 绑定与参数准备完成后，稳态成功路径保持零堆分配。新布局所需存储在稳态循环前完成规划和准备。

## 4. 方案与备选

### 4.1 当前静态 KV：最小正确性修复

当前连续布局使用借用指针标识 owner，通过跨 re-init 保留的 generation 校验 reservation。调用方保持 Manager 地址稳定，使其长于所有 view（包括 stale 副本），并串行化访问。一次 `Execute` 内由 execution 持有提交权。同一 Manager 的 `Init`、`ReserveForSession`、`ResetSession` 与 `ReleaseSession` 不得插入执行，包括从 kernel 重入。KV binding 的借用限于收到该 binding 的同步 kernel 调用。

在该合同内，Reset 保留 view 的 generation，下一次执行重新验证状态。若未来允许重入或并发，应另行设计同步和 append transaction identity，覆盖 Reset 后同一位置被复用的情况。模块依赖见[源码模块所有权](../architecture.md#源码模块所有权)。

### 4.2 CPU Attention 的生产基线与后续候选

当前 reference 已避免物化完整 score 矩阵。CPU 候选的收益应以现行两遍扫描的计算和访存成本为基线，在目标机器上测量。GPU HBM/SRAM 的 I/O 分析提供算法背景。 [FlashAttention 论文](https://arxiv.org/abs/2205.14135)

CPU-04 已交付兼容精度和形状上的 AVX2 SIMD、Decode GQA/KV 复用与 Prefill 双行分块。本机证据包含 prepared kernel、真实 ExecutionPlan 和公开 Generate，模型性能对照使用单层合成 Llama GQA。首段 SIMD 的 FP32 Generate 进程区间重叠，结论为 Needs More Data。代表性模型、其他硬件和更长上下文的性能仍需各自的测量。 [优化合同](../operators/attention/attention-optimization.md) · [本机验收](../operators/attention/benchmarks/desktop-qhihogq-attention.md)

- **Prefill** 按执行阶段归类，包含单 token prompt。后续候选是更宽的 query/key 分块、score strip 和 online softmax。先测长 context 的 QK 重算占比，按请求预算核算 scratch。
- **Decode** 在已提交历史后追加一个 token。兼容形状可走 GQA/KV 复用。后续候选包括单遍 online softmax 和 KV 访存改进。score tile 原型已有本机实验记录，模型 Decode 区间重叠，保留为候选。 [Decode 实验](../operators/attention/benchmarks/desktop-qhihogq-attention.md#cpu-04-第二段decode-gqakv-复用)

后续优化按目标精度、阶段、context 与 shape 记录实际选中的默认实现，将它作为算子 O2 性能基线。独立 reference 用于数值对照，包括 causal、GQA、tail/stride、alias、极值与非有限值。O3 记录瓶颈假设、适用负载和回退范围。O4 在同机交错比较当前生产默认实现和候选，分别报告 prepared、实际执行和公开请求结果，无法区分收益与噪声的组记录为 Needs More Data。非平凡方案、阈值和实测记录维护在 Attention 专题。 [算子开发与优化工作流](../guides/operator-development-workflow.md)

### 4.3 Paged KV 立项与生产验收

PagedAttention 让 Attention 消费非连续物理 KV blocks。block ownership 和回收属于资源管理层，跨请求复用再定义 prefix identity、共享与隔离合同。 [PagedAttention 原论文](https://doi.org/10.1145/3600006.3613165) · [vLLM prefix cache 设计](https://docs.vllm.ai/en/latest/design/prefix_caching/)

1. **原型立项。** 产品明确需要多 active requests 或跨请求 prefix reuse，或代表性请求实测静态预留浪费超过可接受上限时，启动专项评估。用 prompt/输出长度、并发度、静态已分配与实际使用的 KV 字节、空置比例和预期复用率（适用时）估算容量收益。记录测得的连续布局基线、估算依据和是否值得做原型的裁决。
2. **生产验收。** 获批后独立实现原型，使用相同内存上限、精度、请求分布和并发限制对比连续布局。分别报告峰值 KV 字节、block 空置和 metadata、寻址开销、吞吐及尾延迟。多请求试验在两侧使用同等调度条件，另测现行单请求路径的回归。按立项确定的容量和延迟目标裁决是否引入生产。

调度、block ownership 与 eviction 归 runtime/serving 资源层。Graph IR 与 OperatorSchema 保持语义合同。Paged 内核使用独立的物理 binding，连续布局继续直接寻址。

## 5. 实施步骤与退出证据

| 工作包 | 最小改动范围 | 必须通过的证据 | 状态 |
|---|---|---|---|
| **KV owner/generation** | Manager 生命周期、owner 校验与 generation 策略 | 跨 Manager Reset/Release 拒绝，re-init/re-reserve 后旧 view 失效，M4/M5 Generate 回归及定向 ASan/TSan 验证 | 已实现。历史验证见 §5.1，饱和边界分层覆盖见 §2.2 |
| **KV 提交与可见性** | 公共 View 接口、LayerRunner 的逐层写入和整 plan 提交 | 首次完整 Prefill、单 token Decode、同层 append 可见性、执行失败保持原水位 | 已实现。公开前后的运行证据与现行用例见 §5.2 |
| **静态 KV 布局与资源预算** | 布局字节规划，KV、workspace、请求、model 与 packed payload 的分阶段限额和查询 | 规划与分配请求一致，超限在对应 payload 分配前拒绝，未知 backing/packing query 在对应有限 cap 下明确失败 | 已实现，验证见 §5.3–5.4。全局多模型计量和 RSS 按独立需求立项 |
| **KV 精度** | 物理规划、CPU descriptor 与 C++ 模型准入分别校验 | 实际 KVCacheUpdate → Attention → Generate，独立数值对照及资源验证 | 限定模型路径已验收，覆盖见[精度提案](11-fp16-bf16-execution-support.md)和[产品能力矩阵](../product.md#14-当前能力与验证状态) |
| **CPU Attention** | 以现行 SIMD、Decode GQA/KV 复用和 Prefill 双行分块为后续生产基线 | 按 §4.2 做 O0–O4，按精度、阶段、context、GQA 与 ISA 记录选路、误差、资源和延迟，并说明字节数来自逻辑口径还是实测 | CPU-04 已完成本机限定验收。更宽分块、score strip 与 online softmax 按长 context profiling 推进 |
| **Paged KV 原型立项** | 需求与工作负载评估 | 用当前连续布局的数据说明容量问题，估算原型收益 | 长期条件项 |
| **Paged KV 生产验收** | 获批后验证 paged binding 与 kernel，按需求补齐资源管理 | 相同配置下实测容量、寻址开销、吞吐和尾延迟，检查单请求回归 | 依赖原型立项 |

每项分别记录已验证事实、机制推断和待测结果。文档相对链接与标题锚点用 `python3 tools/check_docs_links.py` 检查。运行时回归、数值和性能结论各自附对应证据。

### 5.1 2026-10-11 owner/epoch 修复验证

- 修复批次的 Debug 与 Release `aethermind_unit_tests` 均构建通过，聚焦 `CPUAllocator`、`Buffer`、`MemoryHandle`、KV、tiny Llama O1/plain 与 O2/packed、HF load/prepare、CPU weight packing，共 111/111 测试分别通过。包含新增 owner/re-init/诊断 OOM 回归、Generate OOM 清理与重试，以及 Decode 零分配检查。
- 焦点 sanitizer executable 直接编译受影响的 KV、CPU allocator、Session 源码及相关测试，链接 Debug 核心库；并非全库 sanitizer 验收。ASAN/UBSAN 的 32/32 测试通过，KV TSAN 的 19/19 测试通过；TSAN 使用 non-PIE executable 和 `setarch x86_64 -R` 避免本机随机地址映射启动失败。
- sanitizer 验证禁用 glibc malloc interposer，避免绕过 sanitizer allocator；故障注入用例在正常 Debug/Release target 验证。LSAN 受到当前执行环境 ptrace 限制，不能完成扫描；ASAN/UBSAN 运行使用 `detect_leaks=0`，不据此宣称泄漏验收通过。
- 本批对 Manager generation 耗尽分支做静态审查。当前 View 单测及其覆盖边界见 §2.2。

### 5.2 提交接口沿革与验证

#### 公开 CommitAppend 前的运行记录

这一批移除公开 `CommitUntil`，改用源码私有入口，并将 session lifecycle 收敛为 `Idle`、`AwaitingPrefill`、`PrefillCommitted`。Release 聚焦 128/128 通过，覆盖布局、Manager/View、提交、无效 reservation、`ExecutionContext`、KV update kernel、Runtime、workspace 与 tiny Llama O1/O2 路径，含 4 项 diagnostic OOM 回归和 Decode 稳态零分配证据。

当时以 `cmake --build build-tsan --target AetherMind -j8` 构建 instrumented core，并链接聚焦 non-PIE executable。首次启动遇到 `unexpected memory mapping`（66），使用 `setarch x86_64 -R` 与 `TSAN_OPTIONS=halt_on_error=1` 重试。filter 为 `KVLayoutContract.*:KVCacheManager.*:KVCacheSessionView.*:KVCacheCommitTest.*:InvalidReservations/KVCacheInvalidStateTest.*:KVCacheUpdateKernel.*`，结果为 64 ran、56 passed、8 skipped，且无 TSAN race 报告。跳过的 8 项依赖为 sanitizer 临时禁用的 glibc hooks，由上述 Release 运行覆盖。临时编译命令和 stub 属于当时的本地证据。验证范围为同步调用合同。

当时编译配置下测得 `sizeof(KVCacheSessionState)` 从 48 变为 40 字节。按值拥有该状态的 C++ 对象布局受影响，调用方需重新编译。

#### 公开 CommitAppend 后的回归与运行记录

2026-10-21 的提交 `ba63d13d` 公开既有 `CommitAppend(begin, end) const noexcept` 并移除私有访问入口。`ExposesNoexceptCommitAppendOnConstView` 验证公开签名，`KVCacheCommitTest` 覆盖 lifecycle、区间、容量和 stale view。执行层的 FP32、KV16 事务用例覆盖同层写完后可见与后续步骤失败不发布。 [提交接口变更记录](../../CHANGELOG.md) · [公开接口测试](../../tests/unit/kv_cache/test_kv_cache_commit.cpp) · [FP32 事务测试](../../tests/unit/execution/test_kvcache_update_kernel.cpp) · [KV16 事务测试](../../tests/unit/execution/test_kvcache_update_kv16_transaction.cpp)

2026-10-29 的布局规划回归在已公开该接口的源码上运行。Debug 与 Release 的 KV/Layout/Manager/Runtime 集合各 83/83 通过，过滤条件包含 `KVCacheSessionView.*` 和 `KVCacheCommitTest.*`。生产准备、生成与独立 HF 固定轨迹集合各 42/42 通过。这里的计数对应 10 月 29 日批次的完整聚焦集合。 [运行结果及命令](../archive/tests/kv_layout_planning_validation_2026-10-29.md#3-实际结果)

### 5.3 2026-10-29：静态 KV 纯规划

新增 `PlanKVCacheLayout` 与 `KVCacheLayout::TotalBytes()`，由 `KVCacheManager::Init` 复用同一布局算法。成功规划不分配内存；padding 使用 `alignment / gcd(alignment, element_bytes)` 的完整元素粒度，所有对齐与字节乘法均 checked。未初始化、scalable 或保留 lane 编码通过状态拒绝，避免调用要求固定 lane 的 dtype 查询触发断言。Init 保持失败时释放旧 storage/reservation、保留 generation 的语义。

本批验证范围为物理布局及字节规划，包含定长多 lane 几何。聚焦命令、实际覆盖及结果见[静态 KV 规划验证记录](../archive/tests/kv_layout_planning_validation_2026-10-29.md)。

### 5.4 2026-10-29：分阶段 payload budget

第二步复用 §5.3 的 layout planner，在 RuntimeBuilder 的 KV plane、Session workspace/request activation、model preparation 的 raw/constant/packed payload 三个阶段分别预检。`PlanExecutionBindings` 冻结 activation 布局，materialization 阶段分配 arena。Prefill arena 释放后才建立 Decode arena，请求 payload 为 workspace 加上两阶段 activation 的峰值。`InferenceSession::PlanResources` 在 reservation 与 tensor Buffer 分配前报告请求资源。设置有限 packed/model cap 时，CPU backend 以 exact recipe 的 metadata-only query 获取 packing 大小，查询失败时拒绝准入。

`RawStorage` 的可选 footprint 让模型汇总区分 mapped、owned、external 和 unknown backing。未知 source 仅在对应 model cap 下拒绝。预算口径是当前模型和请求在各阶段可确定的 payload。allocator rounding、metadata、RSS、外部 storage 和 Runtime 多模型全局字节计量属于独立口径。接口与证据范围见[资源预算指南](../guides/resource-budgeting.md)和[验证记录](../archive/tests/resource_budgeting_validation_2026-10-29.md)。

## 6. 风险与依赖

| 风险 | 应对 |
|---|---|
| 仅修 generation、不校验 owner | 跨 Manager 操作仍可破坏两个 slot；两类回归必须同时过门 |
| epoch 计数回绕或 Manager move 后 identity 不稳定 | 冷路径显式拒绝回绕，定义 move/lifetime 合同并覆盖测试 |
| 将物理规划可表达的 dtype 泛化为模型支持 | 按入口列出准入组合，以真实 `KVCacheUpdate → Attention → Generate` 数值链和资源证据决定支持状态 |
| online softmax/分块改变舍入顺序 | reference 保持独立，用绝对/相对误差与长上下文极值测试验收 |
| 用 Attention microbenchmark 宣称产品速度提升 | 必须同时测 production step 与端到端 Prefill/Decode，记录 Release flags、机器和重复运行 |
| 过早引入 Paged KV | 先验证产品范围与负载，不让 scheduler/block table 泄漏到当前语义 IR |

## 7. 关联资料与变更记录

- [当前产品 PRD](../product.md)：当前产品范围与 KV 内存目标。
- [M4/M5 执行闭环](01-inference-session-generate-readiness.md)：真实 CPU FP32 Prefill→Decode 与同步 Generate 的已实现证据。
- [11 号精度提案](11-fp16-bf16-execution-support.md)维护 KV16 与 A16 的模型准入和数值证据。
- [CPU Attention 专题](../operators/attention/README.md)维护执行合同、选路和性能记录。
- [05 号历史草案](05-kv-cache-manager-evolution.md)：存档的 lease/transaction/paged 接口草图；其中 2026-09-16 的“当前状态”已过期。
- [FlashAttention 原论文](https://arxiv.org/abs/2205.14135)、[PagedAttention 原论文](https://doi.org/10.1145/3600006.3613165)：机制来源，不能直接证明 AetherMind 的 CPU 收益。

| 日期 | 版本 | 变更 |
|---|---|---|
| 2026-11-28 | 1.4 | 同步限定 KV16、分阶段 payload 预算及 CPU-04 已有证据，明确提交与可见性合同，拆分 Paged KV 原型立项与生产验收 |
| 2026-10-29 | 1.3 | 实施静态 KV、workspace/request activation、packing 与模型 payload 的分阶段预算；保留全局多模型、RSS/backing 完整性和 dtype 扩展为后续工作 |
| 2026-10-29 | 1.2 | 实施静态 KV 纯布局/字节规划，保留 Init 清理与 epoch 合同；分项限额、预算聚合和 dtype 扩展继续待实施 |
| 2026-10-11 | 1.1 | 修复 owner/epoch 实现，加入正式回归并明确 Manager 的 move/lifetime/串行访问合同；publish/resource 与 Attention 优化仍保持待办 |
| 2026-09-24 | 1.0 | 以当前代码和临时复现证据重新划分 KV correctness、CPU Attention 优化与 Paged KV 长期准入；取代过期的 05 号当前状态叙述，未修改代码 |
