# CPU Attention 优化方案

本方案实现 [CPU-04](../cpu-operator-evolution.md#41-工作包与退出条件) 的 SIMD、Decode GQA 与首个 Prefill 分块。端口、数值与 KV 可见性合同见 [Attention](README.md)，机器实测归 [benchmarks](benchmarks/)。

## 首段：保持归约顺序的 AVX2

| 路径 | AVX2 工作 | 兼容回退 |
|---|---|---|
| F32 Q / KV32 / F32 output | 8 个元素并行计算 QK 乘积、累加 weighted-V、输出除法 | 非连续 Q/output 列、head_dim < 8 或构建/feature 不可用 |
| F32 Q / KV FP16 或 BF16 / F32 output | 批量 widening 后复用 FP32 循环；FP16 需要 F16C，BF16 用整数扩展 | 同上；只有 FP16 cache 路径受 F16C 限制 |
| BF16 Q / KV / output | 每个 query head widening 一次；FP32 局部累加，最后逐元素窄化一次 | 同上；head_dim > 256 用独立 A16 reference；FP16 A16 使用既有 reference |

- 只替换 compute body。各候选复用原有 metadata、张量绑定及 invocation KV 检查；行 stride 和 KV padding 可以保留，SIMD 只读完整的 8 元素组，剩余用 scalar tail。
- 仍按原顺序扫描两遍可见 K：第一遍求最大值，第二遍重算 QK、求标准 `std::exp` 并累加 V。QK 乘积向量化后按原维度顺序做 FP32 加法；denominator、weighted-V 保留 token 顺序。禁用 FMA contraction 与 fast-math，保留 overflow/NaN 分类。F16/BF16 widening 在 FP 计算前 quiet NaN。
- A32 直接把已验证的输出作为 FP32 累加空间。BF16 A16 使用两个 256 元素 FP32 栈数组，每个 query head 复用；无需额外 workspace，不缓存 KV 地址、不改变 KV 事务或 commit。相比 A16 reference 单独求 denominator、按 64 维分块重扫 V，本方案在第二遍同时求 denominator 与完整 head 的加权和。
- ISA 代码独立编译、禁用 LTO 与 Unity 合并；descriptor 声明现有 AVX2/FMA 构建配置要求，FP16 cache 额外声明 F16C。选核通过已有 CPU feature policy；首段不采用可重排归约、向量近似 exp 或 score scratch，以便先隔离 widening 与 SIMD 的收益。向量近似 exp 已在后续阶段接入 FlashAttention Prefill，见[softmax 权重向量化](#softmax-权重向量化)。

## 第二段：Decode 在一对 query heads 内复用 K/V

进入条件：SIMD 已可用、Q/output 列连续、head_dim 至少 8（BF16 A16 至多 256）；单行 Q、`query_begin == committed_end`、`query_end >= 16`，且至少两个 Q heads 对应一个 KV head。16 是本次实验覆盖到的最短生产启用点，不是跨硬件调优常量。单 token 首次 Prefill、普通 Prefill、MHA、非连续列与其余不适配组合继续走既有 per-head SIMD/reference。复用现有 descriptor 和 ISA feature policy；不增加公开选项。

- 按 KV head 分组，每次处理同组内相邻的两个 query heads。两遍扫描都把每个 K 向量组加载/widen 一次，供两条独立 QK 链使用；第二遍的 V 向量也共享。奇数组尾留给原 per-head driver，不跨 KV head 配对。
- 两个 heads 分别维护 FP32 max、denominator、weighted-V 和最终除法。每个 head 的维度累加、token 顺序与 narrowing 都保持原合同。单个 query head 的 NaN 不影响同组其他 head 的结果；共享的 K/V 值仍按原语义参与两者。
- 每次只读取 `[0, query_end)`。即使 invocation 的 `visible_end` 更大，也不读未来 token。所有 stride、alias 及状态检查继续在入口完成；不跨调用保存 KV 指针或 score。A32 写入既有输出，BF16 A16 需要固定的两个 widened Q 和两个 FP32 accum 数组，共 4 KiB（不计编译器栈帧开销）。不新增 workspace/allocator 调用，不改变 plan 的 KV commit。

| 方案 | 决策 |
|---|---|
| **配对、两遍扫描** | 本次生产路径。两条独立链可交错执行，K/V loads 与 widening 在一对 heads 内复用；context 任意增长均不增加 scratch。 |
| 配对 + 短 context 的 score tile | 固定 256-token / 2 KiB 原型可避免短 context 的第二次 QK，但超出容量仍重算；本机 prepared 算子有局部收益，模型 Decode 区间重叠，暂不增加生产分支。更长 context 的完整 score 缓存须单独核算 workspace。 |
| Online softmax | 可缩减 K 的扫描次数，但会改变归约顺序，尤其需处理非有限 score、denominator 重缩放和 A16 舍入。与 Prefill 的归约方案一起独立验证后再决策。 |

配对复用减少的是 kernel 发出的 load/widening 工作，不能由此计算 DRAM traffic。工作集、缓存层级与 register pressure 是否支持 4-head tile，需有单独 profiling 证据。

## 第三段：Prefill 双 query 行与 causal key 边界

进入条件：沿用四条 AVX2 精度路径及其连续列、head_dim 和 ISA 约束，至少 32 个 query rows。门槛来自本机 A/B，按 query 行数而非 KV cache 容量选路；短 Prefill、单 token Decode 和 reference fallback 继续使用原实现。

- **职责边界**：只在 Attention compute body 分块，保持当前单次同步 Prefill、KV layout、Graph IR、KernelSelector 和事务边界。每个 tile 由同一 query head 的相邻两行组成，按现有 GQA/MQA 映射读取同一个 KV head，MHA 同样适用。
- **数据流**：若第一行的 exclusive key end 为 `end`，两遍扫描均共享 `[0, end)` 的 K load/widening，第二遍共享 V。第一遍额外用位置 `end` 的 score 更新第二行的 max；第二遍结束后，仅为第二行累加该位置的 V。第一行从不读取对角尾部的 V，避免被 mask 的 NaN/Inf 参与运算。奇数末行使用原 per-head SIMD。
- **资源与数值**：沿用 Decode 的配对 AVX2 算术，每行保留 FP32 维度/位置归约顺序、独立 max/denominator，且 BF16 A16 只窄化一次。A32 在绑定的输出上累加，BF16 A16 使用固定的两份 widened Q 和两份 FP32 accumulator（合计 4 KiB 数组）。不新增 planner workspace、全局 score strip、payload 预扫或 hot-path allocation。KV 始终来自本次验证过的物理读绑定。
- **后续触发条件**：先用本实现做长 context profile，确认 QK 重算的实际占比。保存双行的全可见 FP32 scores 可省第二次 QK，但在 4096 keys 下需要 32 KiB strip，必须核算每 step 的 workspace 与整请求预算。只保存固定宽度的 score tile 无法在保持全局 max 与原归约顺序的同时消除重算。Online softmax 需独立冻结数值/非有限合同并跑模型校准；本阶段无此变更。

## 验证与后续

比较独立 reference 与实际 resolved/prepared kernel，覆盖 GQA、causal history、tail、padded stride、fallback、非有限分类及写出前拒绝非法 binding。Production A/B 使用 SIMD-eligible Llama geometry，通过 Compile/Prepare/ExecutionPlan 和公开 Generate 比较同精度轨迹；分别记录短、长 context 和可用的缓存轮转对照。每组仅在实际机器、构建、精度和 workload 范围内判读。

Decode 的生产决策与比较见 [本机证据](benchmarks/desktop-qhihogq-attention.md#cpu-04-第二段decode-gqakv-复用)。Prefill 双行验收见同一机器记录。

## FlashAttention 长 Prefill 实现方案

符合条件的 FP32 AVX2 Prefill 默认使用分块在线 softmax。

### 分块与归约

采用 FlashAttention-2 前向算法的分块 online softmax。每个 query 行保留运行最大值 `m`、指数和 `l`、未归一化的 weighted-V 向量 `u`，遍历完可见 KV 后只做一次归一化。CPU 分块与临时存储可参考 PyTorch 的 query/KV 双轴切分。首版从双行 AVX2 微内核起步，现重做为「行 × GQA head」条目 tile（见微内核小节），块宽在目标 CPU 上实测。[FlashAttention-2 论文，Algorithm 1](https://tridao.me/publications/flash2/flash2.pdf) · [PyTorch 2.8 CPU FlashAttentionKernel](https://github.com/pytorch/pytorch/blob/v2.8.0/aten/src/ATen/native/cpu/FlashAttentionKernel.cpp)

当前配置在同一 KV head 下取至多 8 个 query 行 × 该组全部 query head（合计不超过 32 个「行, head」条目）与 64 个 key 的块，`head_dim>=8` 通用。整个 tile 共享每个 key 的 K 加载，条目各自维护归约状态。以下是单条目的有限值常规路径，`j` 只遍历该条目在当前块内可见的 token。

```text
for each nonempty visible KV block in token order:
    s[j] = dot(q, k[j]) * scale                 # 每个可见分数只写入当前 score 块一次
    if first block:
        m = max(s)
        l = 0
        u[:] = 0
    else if max(s) > m:
        new_m = max(s)
        alpha = expf(m - new_m)
        l *= alpha
        u[:] *= alpha
        m = new_m
    for j in visible token order:
        p = expf(s[j] - m)
        l += p
        u[:] += p * v[j,:]
output[:] = u[:] / l
```

全可见块使用已知 K-contiguous 布局的 `RunGemmA32B32RhsKContiguousAvx2` 为整个 tile 生成 score，再求各条目的块内最大值并读取 V。GEMM 的列数为实际可见 key 数，score 缓冲仍以 64 个 key 为行步长。连续的 Q 条目直接作为一个矩阵，跨 token 存在步长间隔的 Q tile 在可放入 32 KiB 栈缓冲时打包一次。超过容量时按 token 内连续的 head 组分批调用同一个 GEMM。K 按实际 token stride 提供转置视图，Attention 在 softmax 前缩放有效分数。块内最大值、向量 exp 和指数和沿 key 轴向量化，数值由下述固定容差预算验收。

### 接入位置与 KV 边界

- 注册 FP32 AVX2 入口完成 binding 校验后，`RunAttentionF32Avx2` 对 Q/K/V/output 全 FP32、Q/output 列连续、`head_dim>=8` 且至少 32 行的 Prefill 使用（行 × GQA head）条目 tile 的在线重缩放。其他输入走两遍路径。[AVX2 分派](../../../src/backend/cpu/kernels/attention/attention_a32_kv32_avx2.cpp)
- 沿用 MHA/GQA/MQA 的 query-head 到 KV-head 映射，以本次 binding 的字节 stride 寻址。第 `i` 行只访问绝对位置区间 `[0, query_begin + i + 1)`。对角块按条目分别截断到对应行的可见上界，跳过可见范围为空的条目。共享加载也必须遵守各条目的算术可见性。[Flash Prefill driver](../../../src/backend/cpu/kernels/attention/attention_a32_kv32_flash_avx2.cpp#L557-L602)
- K/V 地址仅借用到本次同步调用结束。静态布局、每层写后可读和整份 plan 成功后提交均由现有 binding 与 execution 提供。首版的实现范围是单线程 backend compute body 和对应的测试、基准。[KVCacheReadBinding](../../../include/aethermind/base/kv_cache_binding.h) · [Attention 可见性合同](README.md)

### 数值与正确性验收

单行标量原型仅编入单测目标。每行一个连续的 64 维 head，按绝对位置截取可见前缀，每 64 个 key 为一块。原型在 `FE_TONEAREST`、gradual underflow 下使用 FP32 点积和 `std::exp(float)`，关闭 fast-math 和 FMA contraction。有限输出的逐分量验收式为 `abs(actual - ref) <= 1e-5 + 1e-4 * abs(ref)`，其中 `ref` 取自现有独立两遍 FP32 reference。绝对项覆盖接近零的结果。非有限 score/V 按在线算术传播，不承诺与两遍 reference 的分类一致；原型与 SIMD 之间只比对分类。[标量原型与回归](../../../tests/unit/backend/cpu/kernels/test_cpu_attention_flash_prefill.cpp) · [FP32 reference 合同](README.md)

在线路径不逐行回放：非有限 score 以普通 FP32 参与 max 与权重计算，非有限 V 直接累加，NaN/Inf 依算术路径传播；块间最大值由后续块抬高时照常重缩放已累加输出。因此 `-Inf - (-Inf)` 之类的组合会产生 NaN 行，与原两遍 reference 的分类可能不同。有限输入仍以冻结预算对参考验收；大数相消等对抗性输入不再由回放兜底，属于已知限制。AVX2 对拍沿用同一输出门槛；块内权重使用向量 exp（见[softmax 权重向量化](#softmax-权重向量化)），重缩放因子与现行编译选项不变。

标量校准覆盖 3 个固定种子和 9 个可见长度（1 至 2048，含 63/64/65 和 127/128/129）。27 行均走分块路径，1728 个输出分量的最大绝对误差为 `5.96e-8`，最大门槛占用率为 0.391%。另以解析结果和特殊值断言覆盖因果对角、下溢、溢出与传播分类。[本机数值记录](benchmarks/desktop-54h5mmi-attention.md#单行-fp32-online-softmax-数值校准)

| 用例 | 验收重点 |
|---|---|
| 跨块最大值与非有限值 | 覆盖前块全为 `-Inf` 后块有限、全程 `-Inf`、`+Inf`、NaN、点积或 weighted-V 溢出、`0 × Inf`。在线路径按普通 FP32 传播这些值（含 `-Inf - (-Inf)` 产生 NaN），与原型比对分类，不要求与两遍 reference 一致。 |
| Causal 对角与行隔离 | 把 NaN V 放在部分行不可见的位置，检查其余行与其余 head 的输出；单行 Q 为 NaN 时检查同 tile 的其他条目。掩蔽位置跳过乘加，避免 `0 × NaN`。 |
| 块尾、布局和事务 | 覆盖 63/64/65 个可见 key、奇数 query 行、非零 `query_begin`、padded stride 和三种 head 映射。通过真实 ExecutionPlan 检查非法 binding 写输出前失败、合法请求的 KV 提交位置与基线一致。 |

微内核按「行 × GQA head」组织条目。全可见块的 QK 由共享 GEMM 计算，随后更新整个 tile 的 softmax 和输出。weighted-V 阶段每次将 4 个条目的输出块驻留在 YMM 寄存器，并按 3、2、1 个 8 宽输出块级联处理（`head_dim=64` 拆为 3+3+2），每个 V 向量供组内条目共享、每次权重广播供同一组输出块复用，余数条目按同一算术处理。对角块沿各条目的可见上界截断，用共享 `DotProductF32Avx2` 计算每对可见 Q/K 的点积。非有限 score/V 按在线算术传播。[源码](../../../src/backend/cpu/kernels/attention/attention_a32_kv32_flash_avx2.cpp) · [共享 GEMM 对照](benchmarks/desktop-54h5mmi-attention.md#flashattention-prefill-复用-fp32-avx2-gemm)

真实模型验证比较了两种块间处理。直接微内核实验允许重缩放累计量；把它接入 SmolLM2 的全部 30 层后，即使生成 token 相同，接近零的 logits 也可能超出逐分量预算。当前分派在后续块抬高最大值时重缩放累计状态，并传播非有限值而不回放。末段 tile 按实际条目数计算。`FlashPrefillCompute` 通过 `RunFlashAttentionF32Avx2` 测量生产路径共用的 FlashAttention 内核。`TwoPassCompute` 固定走两遍路径。普通 prepared F32 基准和模型使用 `RunAttentionF32Avx2` 的生产分派。[执行计划与模型对照](benchmarks/desktop-54h5mmi-attention.md#真实-prefill-分派与模型数值边界)

### A/B/C 实验与启用决策

| 版本 | 目的与资源 |
|---|---|
| A · 现有双行两遍 Prefill | 本机 2048-token 公开 `Generate(1)` 中位数为 29.47 s，四个独立进程的范围为 26.88–30.32 s；同形状单层 Attention 为 617.1 ms。候选对比时同步复测 A/A。[模型与算子基线](benchmarks/desktop-54h5mmi-attention.md#smollm2-首-token-与同形状-attention-基线) |
| B · 分块 online softmax | 当前默认采用在线重缩放，实现为「行 × GQA head」条目 tile（64-key 块）。历史严格回放版本通过模型数值验收，在本机 2048-token 公开 `Generate(1)` 上测得延迟增加约 25%。历史重缩放版本出现模型 logits 超出容差。 |
| C · 双行完整 score 缓存（历史实验） | 本机在 FP32、head_dim 64、32–2048 行范围完成验收。相对当时的两遍基线，2048-token 公开 `Generate(1)` 的两组配对耗时降低了 37.4%–41.0%。候选实现已移除。[历史验收记录](benchmarks/desktop-54h5mmi-attention.md#双行完整-score-缓存-c) |

比较当前候选与两遍基线时，使用相同的 checkpoint revision、token 序列、CPU affinity、精度和 Release 构建设置，交错启动独立进程。**主指标为 2048-token 公开 `Generate(1)` 延迟**。同时采集内部 Prefill、公开 `Generate(9)`、512-token 与更短 prompt、单 token Decode，并通过真实执行计划确认候选命中。计时与采样在不同进程中完成，记录预热、重复次数、进程中位数、配对差值和 raw 路径。[算子开发与优化工作流](../../guides/operator-development-workflow.md)

只有在主指标收益超过同组 A/A 噪声、数值与 KV 检查通过、资源占用满足预算时，才按已覆盖形状确定生产选路。结果重叠则保留现有默认路径并记录 Needs More Data。扩展到 `head_dim=128`、KV16 或 Decode 时，分别建立该路径的数值与性能证据。

## Flash-Decoding 候选方案

**状态：单线程已接入生产分派，并行化未实现。** 首个目标是降低 SmolLM2-135M 在长历史下生成后续 token 的延迟。此前单核 FP32 基线中，512 和 2048-token prompt 后的 8 步 Decode 分别为 29.14 和 51.65 ms/token，Attention 占 Decode 执行时间的比例从 20.6% 升至 51.3%。[SmolLM2-135M 基线](benchmarks/desktop-54h5mmi-attention.md#训练权重-smollm2-135m-的长上下文-prefill-与-decode-基线)

### 沿可见历史分片

单 token Decode 只有一行 query。Flash-Decoding 沿 KV 的 token 维度切出互不重叠的连续区间，各片并行计算局部 Attention，再合并为完整输出。首版候选沿用 FP32 AVX2、`head_dim=64` 和静态 KV；SmolLM2 的 9 个 query heads 分属 3 个 KV heads，片内可沿用同组 query heads 共享 K/V 加载的做法。[Flash-Decoding 原始方案](https://crfm.stanford.edu/2023/10/12/flashdecoding.html) · [当前 GQA Decode 内核](../../../src/backend/cpu/kernels/attention/attention_avx2_internal.h#L418-L478)

对本次已通过校验的 Decode 调用，各片合起来恰好覆盖 `[0, query_end)`，包括本层 KVCacheUpdate 刚写好的当前 token。每片沿 binding 的实际 stride 读 K/V，每个 query head 独立保留局部最大值 `m_c`、指数和 `l_c`、未归一化的 weighted-V 向量 `u_c`。所有片结束后，按 token 区间起点升序归约。有限值路径对各非空片使用下式，空片跳过。[KV 读窗口](../../../include/aethermind/base/kv_cache_binding.h)

```text
m      = max_c(m_c)
w_c    = expf(m_c - m)
output = sum_c(w_c * u_c) / sum_c(w_c * l_c)
```

每个活动的「分片、query head」组合需要 `head_dim + 2` 个 FP32 元素保存合并状态。按计划允许的最大并发分片数和同时处理的 head 数预留 scratch，并计入对齐与片内临时空间。各 worker 独占局部状态，调用线程在同步归约后写出结果。所有 worker 在 kernel 返回前结束本次访问，KV 指针的借用和整份 plan 的提交仍遵循现有 execution 合同。

### 单线程实现与分派

注册入口 `RunAttentionF32Avx2` 对满足 `UseFlashDecode` 的调用分派到 `RunFlashDecode`，单测和 benchmark 也直接调用它。入口沿用 GQA Decode 的约束，并要求 FP32 Q/KV/output、AVX2/FMA、连续 Q/output 列和至少 16 个可见 key。QK 点积、每个分片的加权 V 及输出归一化都使用实际 `head_dim`，允许非 8 倍数。片内每块 64 keys，片宽取 `max(256, ceil(key_end / 8))`，最多 8 个互相独立的分片按各自的 log-sum-exp 统计合并。每次处理一个 query head 或一个同组 head 对。分片分子缓冲最多占用 32 KiB 栈空间，支持 `8 <= head_dim <= 512`，超出范围时走两遍路径。

与 Prefill 采用相同的无回放策略。非有限 score 和 V 依照分片内的在线更新与分片归约传播。例如，一个分片的首块全为 `-Inf` 时，`exp(-Inf - (-Inf))` 产生 NaN，并传播到该 query head 的输出。极端相消的残差取决于 FP32 的块间重缩放和分片归约顺序。

常规有限输出与独立 FP32 reference 使用 `1e-5 + 1e-4 * abs(ref)`，模型 Decode logits 使用 `2e-5 + 2e-4 * abs(ref)`，另核对逐步输入、生成 token 和 KV 水位。`DecodeTwoPassCompute` 与 `DecodeSplitCompute` 两个直接基准使用相同的 64、65 和 128 维 Decode 形状。`BenchmarkAttention/F32` 通过已注册入口执行生产分派（满足 `UseFlashDecode` 时走 Flash Decode）。[AVX2 实验计算](../../../src/backend/cpu/kernels/attention/attention_a32_kv32_flash_avx2.cpp) · [模型数值预算](../../../tests/fixtures/inference_numerical/README.md)

### 分片工作区与运行期分片数（方案，未实现）

当前实现的分片分子缓冲是 `AccumulateFlashDecodeHeads` 栈上的固定数组（8 片 × Heads × `kMaxFlashDecodeHeadDim` 个 FP32，上界 32 KiB），分片数固定为 8。分片之间已经互相独立，线程化时只需把分片循环换成并行调度；但若要让分片数跟随线程数或上下文长度在运行期决定，就需要把分子缓冲从栈帧移到 plan 预留的 workspace。

**现有基础设施**。`WorkspaceRequirement`（`bytes` / `alignment` / `lifetime` / `reusable`）由预备好的 kernel 声明，`PlanWorkspaceRequirements` 填 `offset`，执行期 `WorkspaceArena::Bind` 产出 `WorkspaceBinding`，经 `KernelContext.workspace_binding` 传入 kernel；会话按 `max(prefill, decode)` 预留并校验 `workspace_limit_bytes()`。[workspace 类型](../../../include/aethermind/base/workspace_types.h) · [KernelContext](../../../include/aethermind/backend/kernel_context.h) · [plan 构建](../../../src/execution/execution_plan_builder.cpp)

**具体改动**。

- 描述符声明需求：`bytes = 8 × 2 × head_dim × sizeof(float)`（8 是分片数上限，2 是成对 head 的上界；`head_dim` 在 `PrepareKernel` 时已知，字节数是预备期常量），`alignment = 64`，`lifetime = kPerToken`，`reusable = true`。
- `RunFlashDecode` 增加 workspace 参数（或读 `KernelContext.workspace_binding`），用切片替换栈数组；`split_states` 每片只有 `{maximum, exp_sum, output}`，可继续留在栈上。
- 分片数运行期化：容量由 `workspace.size() / (Heads × head_dim × sizeof(float))` 推导，实际片数 N 在执行期决定（未来等于线程数），`split_size = max(256, ceil(key_end / N))`，N 不超过容量。
- 直接调用点（单测与 benchmark）自行传入缓冲；生产分派经 `KernelContext` 取 binding。

**收益与代价**。

- 收益：去掉每次调用 32 KiB 固定栈帧及其 `__chkstk` 探测，分片数可运行期决定，无需模板或重新实例化；kernel 内仍零分配（分配发生在 planner）。
- 代价：新增「容量不超过预备字节数」的校验（越界须显式失败）；decode plan 的 `total_workspace_bytes()` 增加至多 32 KiB 并计入请求资源账本；直接调用点需要改造。

**迁移步骤**。

1. 描述符声明 `workspace_requirement`（`kPerToken`）。
2. `RunFlashDecode` 接受 workspace，内部按 `size` 推导容量；保留不满足资格时回退两遍的分支。
3. 单测补一条断言预备的字节数与对齐；直接调用点传缓冲。
4. 校验 plan 层 `total_workspace_bytes()` 与 `workspace_limit_bytes()` 的关系。
5. 保留 kernel 内 malloc 计数为零的断言。

**触发时机**：线程方案落地（分片数需跟随线程数）或固定 32 KiB 栈帧成为约束时实施。在此之前，固定 8 片的栈实现已可直接并行化（至多 8 个 worker，合并留在调用线程）。

### 实验顺序与启用条件

| 实验 | 对照和待回答的问题 |
|---|---|
| 单线程算法对照 | 保持相同 GQA 分组和 KV 读取范围，比较现有两遍 Decode 与单线程 online softmax。在独立 profile 进程测量第二遍 QK 的占比，并用未插桩的执行时间判断省去重算能否抵消重缩放成本。 |
| 按 KV head 并行 | 统一 CPU 算子内线程接口可用后，让每个任务处理一个 KV head 的完整历史及其 query heads。这一对照具有 3 个独立任务，可测得无需跨片归约时的并行收益。[CPU 线程方案](../../roadmap/14-cpu-gemm-intra-op-parallelism.md) |
| 按历史分片并行 | 使用与按 head 对照相同的 online softmax、线程预算和 affinity，改变历史长度、分片数与线程数。分别记录片内计算、派发与最终归约耗时，找到额外并行度足以覆盖开销的区间。 |

**主指标为给定历史长度下的 Decode 执行延迟（ms/token）。** 对齐原基线的 512/2048-token prompt、固定 8 步生成窗口，逐步记录实际 KV 长度，并增加短历史对照。先做同组 A/A 估计噪声，再用交错的独立进程比较各候选；以真实 ExecutionPlan 核对命中路径，用公开 `Generate` 复核生成轨迹和整请求耗时。[算子验收工作流](../../guides/operator-development-workflow.md)

启用前须与独立 FP32 reference 对拍，覆盖不整除的分片尾部、片间最大值变化，以及当前 token 恰在分片边界的情形。仅一片含非有限值时，按在线算术检查传播及 head 间隔离。验证固定分片和合并顺序的可重复性、不同线程数的误差预算、逐步 KV 提交水位、Decode 稳态零堆分配及多线程 TSAN。只有长历史收益超过同组噪声且短历史回归检查通过，才按实测历史长度和线程预算确定分派阈值。

## softmax 权重向量化

**状态为 FlashAttention Prefill 已接入。** 块内权重使用 CPU 内核的共享八路 AVX2/FMA 指数近似，两遍路径使用标量 `expf`。见 [本机基准](benchmarks/desktop-54h5mmi-attention.md#softmax-权重向量-expflashattention-prefill)。

- **计算与边界。** `ApproxExpNegativeAvx2` 与 SiluMul 共用 ln2 范围缩减、七阶 Taylor 多项式和按指数位构造的缩放因子。输入为 `[-87, 0]` 内的有限 FP32 差值。Attention 逐 lane 用标量 `expf` 处理更小的差值和非有限值，保留 subnormal 权重与零权重的区别。尾部只对可见 score 做减法，以零差值补齐。Prefill 入口检查一次 MXCSR，只有 round-to-nearest、渐进下溢且浮点异常全部屏蔽时才使用近似。 [共享函数](../../../src/backend/cpu/kernels/common/approx_exp_avx2.h)
- **覆盖范围。** `UpdateOnlineSoftmaxState` 的块内 max 扫描与指数和按 key 轴 8 lane 向量化。向量 exp 路径在权重写回时直接累加各 lane，每块做一次水平归约，再按 key 顺序加上尾部权重。有限输出按冻结预算验收。块间重缩放因子使用标量 `expf`。[softmax 更新向量化（approx exp 之后）](benchmarks/desktop-54h5mmi-attention.md#softmax-更新向量化approx-exp-之后)
- **验收。** FlashAttention Prefill 对照现有 `1e-5 + 1e-4 * abs(ref)` 误差预算，新增 subnormal 权重乘以大 V 的回归，覆盖向量宽度与块宽度前后的可见长度。两遍路径继续执行逐字节对照。 [FlashAttention 回归](../../../tests/unit/backend/cpu/kernels/test_cpu_attention_flash_prefill.cpp)
- **未覆盖两遍路径的原因**：同一轮 A/B 中，两遍路径（Decode、短 Prefill、KV16/A16 selector）的配对差值全部落在同组 A/A 噪声内，无可测收益；而向量化它们需要放宽 `test_cpu_attention_simd.cpp` 的逐字节门禁。沿用 [softmax 更新向量化尝试（已回退）](benchmarks/desktop-54h5mmi-attention.md#softmax-更新向量化尝试已回退) 的结论，收益为零时不保留这一合同代价。FlashAttention Prefill 的 max/指数和向量化是在向量 exp 接入后重测采纳的，见[后续记录](benchmarks/desktop-54h5mmi-attention.md#softmax-更新向量化approx-exp-之后)。
- **合同同步**：[Attention README](README.md#f32-reference-数值合同p3-o1-已实现) 已记录该近似与特殊值分类语义。
