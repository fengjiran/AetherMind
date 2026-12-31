# LinearOp 算子契约

版本：v0.2
状态：当前实现契约
适用范围：AetherMind CPU-first / Llama-family dense / FP32 Linear（无 bias）
更新时间：2026-09-15
前置文档（已归档）：`docs/archive/kernel_dev/LinearOp算子设计与实现方案_v1.0.md`、`docs/archive/kernel_dev/Operator语义层接口实施步骤_v1.0.md` Section 18
样板契约：`../rmsnorm/RMSNorm算子契约.md`

---

## 1. 算子语义

Linear 对输入张量 `X` 做线性变换 `Y = X @ W.T`，其中 `W` 为权重张量。Phase 1 不包含 bias、不融合激活、不做量化反量化，也不改变输入张量的 layout。

记号约定：

- `X` 形状 `[..., K]`（rank ≥ 1；rank-1 视作 `[1, K]`，rank > 2 的可折叠 leading dims 在 kernel 内侧展平为 `M` 行）
- `W` 形状 `[N, K]`（PyTorch/HF row-major 约定：`[out_features, in_features]`）
- `Y` 形状 `[..., N]`（与 `X` 的 leading dims 一致）

逐元素语义：

$$
Y_{m,n} = \sum_{k=0}^{K-1} X_{m,k} \cdot W_{n,k}
$$

注意：因为 `W` 按 `[N, K]` 行主序存放，`W_{n,k} = W[n \cdot K + k]`，所以 kernel 不需要对 `W` 做显式转置，直接按行访问即可。这与 `X @ W.T` 等价。

在 Llama 推理中的角色：每层 DecoderLayer 包含 7 个 Linear 投影（q/k/v/o_proj + gate/up/down_proj）+ 顶层 `lm_head`，是推理最大热点。

---

## 2. 输入输出契约

### 2.1 输入

| 输入 | 语义 | Phase 1 约束 |
|---|---|---|
| `input` | 激活张量 `X` | `float32`，rank ≥ 1，shape `[..., K]`（rank-1 视作 `M=1`；rank > 2 需可折叠 leading dims） |
| `weight` | 权重张量 `W` | `float32`，rank-2，shape `[N, K]`（`[out_features, in_features]`） |

### 2.2 输出

| 输出 | 语义 | Phase 1 约束 |
|---|---|---|
| `output` | 线性变换结果 `Y` | 预分配 `float32`，rank 与 `input` 相同，shape 为 `input.shape[:-1] + [N]` |

### 2.3 Shape 约束

- `M > 0`、`N > 0`、`K > 0`（空 tensor 见 2.6）。
- `input.shape[-1] == weight.shape[1]`（即 `K` 一致）。
- `output.shape = input.shape[:-1] + [weight.shape[0]]`。
  - rank-1 input：`output.shape = [N]`。
  - rank-2 input：`output.shape = [M, N]`。
- `M`、`N`、`K` 在运行时动态确定；kernel 不能依赖编译期固定 shape。
- correctness 与 benchmark 至少覆盖：
  - Decode GEMV：`[1, 4096] @ [4096, 4096]`、`[1, 4096] @ [11008, 4096]`、`[1, 4096] @ [32000, 4096]`（lm_head）。
  - Prefill GEMM：`[16, 4096] @ [4096, 4096]`、`[128, 4096] @ [4096, 4096]`、`[128, 4096] @ [11008, 4096]`。
  - SIMD tail：`K` 不是 8 / 16 / 32 的倍数。
  - 非 2 的幂和质数 `K`、`N`。
  - rank-1 input（`M=1` 退化路径）。

### 2.4 Layout / stride / alignment

- 语义 layout 为 row-major：`input` 尾维为 `K`，`weight` 为 `[N, K]`，`output` 尾维为 `N`；kernel 不接受转置 weight。
- `input`/`weight`/`output` 的每个维度 stride 必须为正；rank-1 输入的行 stride 视为 0（单行）；rank > 2 时 leading dims 必须可折叠（低维跨度等于下一维 extent × stride 的乘积），否则拒绝。
- 每个被访问操作数的行/列 stride 对必须至少有一个为 1（与 GEMM 合同一致），另一维可含空隙（如 padded rows）；两个 stride 都非 1 的布局在绑定期以 `InvalidArgument` 拒绝。
- 不支持负 stride、gather/scatter、blocked layout、transposed weight（如 `[K, N]`）、packed weight layout（`kPacked` 由 `PrepackWeightRequests` 处理，见 8.2）。
- 不要求调用方提供 32B / 64B 对齐地址；CPU kernel 必须能处理 unaligned load/store。
- 后续如果引入 aligned fast path，必须保留 unaligned fallback。

### 2.5 Aliasing / in-place

- **不允许** `output` 与 `input` 或 `weight` 重叠。Linear 输出 shape 与 input shape 不同（最后一维从 `K` 变为 `N`），不存在合法 in-place 场景；即使 `K == N`，写某一行 `output` 也可能破坏后续 dot product 尚未读取的 `input`，因此不提供 exact in-place 豁免。
- `input` 和 `weight` 在 kernel 执行期间只读，不得被修改。
- `output` 与 `input`、`output` 与 `weight` 两对关系使用与 RoPE / RMSNorm 相同的 row-wise alias 原语（`alias_utils`）按半开字节区间分类：

  | 分类 | 结果 |
  | --- | --- |
  | 可证明不相交（含同一 allocation 内分离的视图） | 允许 |
  | 可证明重叠（same base pointer，或 distinct base pointer 的部分重叠） | `InvalidArgument` |
  | column stride 空隙导致无法判定 | `Unimplemented` |

- kernel 层 `M == 0` / `N == 0`（无读写）与 `K == 0`（只 zero-fill `output`，不读取 `input` / `weight`）的早返回路径不做 alias 校验，见 2.6 的实现说明。
- 校验基于地址区间，不能证明 allocation 的真实容量；足够大的 backing storage 与元素自然对齐仍由调用方保证。

### 2.6 空 tensor

常规路径要求 `M > 0`、`N > 0`、`K > 0`。kernel 层对零维给出显式行为（不依赖循环隐式跳过）：

- `M == 0`（任一 leading dim 为 0）或 `N == 0`：成功 no-op，不访问任何指针，也不做输出行重叠/别名校验。
- `K == 0`：成功，输出全部写 `+0.0F`，不读取 `input` / `weight`（同样豁免别名校验）。

上述行为由统一 `BuildLinearPreparedArgs` 的显式分支实现（见 6.2），对应测试见 `CPUKernelLinear.Zero*`。

---

## 3. 参数契约

| 参数 | 类型 | 默认值 | 约束 | 语义 |
|---|---|---:|---|---|
| —（无） | — | — | — | Phase 1 `LinearParams` 为空结构体，无 tunable 参数 |

语义层参数为 `LinearParams`（空结构体，无字段）。CPU kernel 不注册 `metadata_builder`，也不读取 `ctx.attrs`（与 Embedding 一致）。

后续可扩展方向（不在 Phase 1 范围内）：

- `alpha`：标量缩放因子，`Y = alpha * X @ W.T`。
- `bias`：偏置向量，通过 schema 扩展为 3 输入或通过 attrs 传递。
- `transpose_weight`：是否允许 weight 以 `[K, N]` layout 直接传入。

任何新增参数必须在引入时同时定义 ABI 语义、attrs 编码方式与回归测试。

---

## 4. 数值契约

### 4.1 Reference 语义

Reference 实现用于 correctness oracle，应使用更高精度累加：

$$
\operatorname{acc}_{m,n} = \sum_{k=0}^{K-1}\operatorname{double}(X_{m,k}) \cdot \operatorname{double}(W_{n,k})
$$

$$
Y_{m,n} = \operatorname{float}(\operatorname{acc}_{m,n})
$$

Reference kernel 必须按 `k` 升序单线程累加，不重排 reduction order，不使用 FMA，不使用 approximate 指令。

### 4.2 Optimized kernel 允许的差异

- Optimized kernel 不要求 bitwise equal。
- 允许使用 FP32 累加、FMA、多累加器、blocked reduction、不同 reduction order、向量化 load/store。
- 允许对 `K` 做分块累加（例如 Kahan、pairwise summation）以降低误差；若引入则需在文档中记录分块策略。
- 默认不启用全局 fast-math；不得依赖破坏 NaN/Inf 传播或舍入语义的编译选项作为 correctness 前提。
- 默认不允许 approximate 指令（如 `_mm_rsqrt_ps`）；Linear 不涉及 rsqrt，本条仅作风格约束。

### 4.3 误差指标

Phase 1 correctness 以 double reference 为基准。Linear 的累加误差随 `K` 增长，阈值需要按 `K` 缩放：

- 常规输入（`K <= 4096`）：`max_abs_diff <= 1e-3F`。
- 大 `K` 输入（`K = 8192`、`K = 11008`）：`max_abs_diff <= 1e-2F`。
- 同时记录 `max_rel_diff`，建议目标 `<= 1e-4F`，但最终阈值应由真实模型 logits/token 回归确认。
- benchmark 输出应记录 `max_abs_diff`、`max_rel_diff`、`K`，不能只报告 latency。
- 上述阈值为初始建议值，第一次端到端回归后必须重新校准。

### 4.4 特殊数值

- NaN / Inf 不做额外清洗，遵循 IEEE-754 默认传播行为。
- 若 `X` 或 `W` 中存在 NaN，对应 `Y_{m,n}` 必须为 NaN。
- 若 `X` 中存在 Inf 且对应 `W_{n,k} != 0`，结果可以是 Inf 或 NaN（Inf * 0 = NaN 的传播行为允许）。
- denormal/subnormal 不在 kernel 内显式设置 flush-to-zero；实际行为继承进程和平台的浮点环境。
- rounding 依赖默认舍入模式；kernel 不应修改全局 rounding mode。
- 特殊数值测试必须按该契约补齐，再决定是否收紧或放宽行为。

---

## 5. 性能与执行契约

### 5.1 目标 workload

| 场景 | 典型 shape（M, N, K） | 优先级 | 目标 |
|---|---|---|---|
| Decode q/k/v/o_proj | `(1, 4096, 4096)` | 最高 | 低 latency，GEMV 路径，避免线程调度开销 |
| Decode gate/up_proj | `(1, 11008, 4096)` | 最高 | GEMV，`K` 维 reduction 热点 |
| Decode lm_head | `(1, 32000, 4096)` | 高 | GEMV，输出大但 `K` 中等 |
| Prefill q_proj | `(128, 4096, 4096)` | 高 | GEMM，row 维吞吐，稳定多核扩展 |
| Prefill gate_proj | `(128, 11008, 4096)` | 高 | GEMM，`N` 较大 |
| 边界测试 | 非 2 的幂、质数 `K`/`N`、SIMD tail | 高 | correctness 优先，验证 tail 不越界 |

### 5.2 内存与 workspace

- Steady-state zero allocation。
- Linear 不需要 workspace：execution 层为其规划的 workspace 需求为空（reference kernel 无临时 buffer）。
- kernel 不得分配临时 heap buffer。
- 主访问模式：
  - `input`：连续读取 `M` 行，每行 `K` 元素。
  - `weight`：连续读取 `N` 行，每行 `K` 元素；GEMV 场景下 `weight` 可能被多次扫描。
  - `output`：连续写入 `M` 行，每行 `N` 元素。
- 后续如果引入 blocked/tiled kernel，需要 workspace 用于 tile buffer；届时由 execution 层规划并在文档中记录 tile 尺寸与 workspace 大小关系。
- 默认不使用 non-temporal store，除非 profiling 证明收益且不会破坏后续 cache locality。

### 5.3 多线程

- Linear 的自然并行维度是 `M`（seq_len）和 `N`（out_features）。
- Phase 1 不做多线程；scalar reference kernel 单线程执行。
- Decode 小 shape（`M=1`）不应启动多线程；当前策略应保持 `M=1` 单线程执行。
- Prefill 阶段（`M >> 1`）后续可按 `M` 维切分；线程数阈值必须由 benchmark / profiling 驱动，不能凭经验固定后长期不回归。
- 多线程实现必须保证 reduction order 不影响 correctness（即不改变误差档位），否则需要单独定义多线程精度档位。

### 5.4 ISA 与 fallback

- CPU backend 必须提供可运行 fallback 路径；高级 ISA 路径不能成为唯一 correctness 路径。
- 当前只注册 1 个 kernel：`cpu::linear_f32_reference`，selector `{CPU, Float32, Float32, kPlain, kBoth}`（reference naive triple-loop，无 CPU 指令集要求/无 SIMD）。
- 后续扩展优先级（本节能力类别简写；实际注册以 `KernelSelector` 字段 + `CpuFeatureSet` 表达）：
  1. `kScalar + kDecode`：GEMV 优化（复用 `DotProductF32` 风格的内积 kernel，但注册为 `kScalar` 不强制 AVX2）。
  2. `kAVX2 + kPrefill`：blocked GEMM。
  3. `kAVX512 + kPrefill` / `kAMX + kPrefill`：高级向量化路径。
  4. `kPacked` selector 系列：消费 `WeightPrepacker` 输出。
- AVX2/FMA、AVX-512、AMX 等路径必须共享同一 reference 与测试体系。
- 不同 ISA 路径只要求 tolerance equal，不要求 bitwise equal。
- ISA dispatch 必须基于 runtime capability 和 `KernelSelector`，不能在不支持目标 ISA 的机器上执行对应指令。

---

## 6. 语义层 / Kernel 层边界契约

### 6.1 语义层职责

operators 层的 `InferLinear` 负责：

- 校验输入数量（必须为 2）、dtype（在 Linear 支持的 activation/weight dtype 集合内）、input rank（≥ 1）、weight rank（必须为 2）。
- 校验 `input.shape[-1] == weight.shape[-1]`（`K` 一致；静态不等立即拒绝，符号兼容时发出运行期 `DimEqualConstraint`）。
- 推导输出 shape：`output.shape = input.shape[:-1] + [weight.shape[0]]`。
- **不**产生 attrs（`LinearParams` 为空结构体，与 Embedding 一致）。

kernel 解析与冻结由 `ExecutionPlanBuilder::PrepareKernelForNode` 按 `KernelSelector` + `KernelRegistry` 完成，不在算子/图层面解析。

### 6.2 Kernel 层职责

执行期参数绑定：

- `ExecutionPlanBuilder::Build` 解析并冻结 kernel，但不绑定 concrete TensorView。
- 调用方提供 external bindings。`PrepareExecutionBindings` 生成每个 value 和 step 的 TensorView。Linear plain 和 identity-packed（F32/F16/BF16）的 params builder 校验视图，再将 `GemmArgs` 和选好的 GEMM/Linear kernel 函数指针写入 `LinearPreparedArgs`。
- `ExecutionContext` 按值持有 `PreparedExecutionBindings`；执行热路径通过 `InvokePreparedKernel` 直接使用已准备的 params，不再按 step 构造或校验。
- params 由 `PreparedExecutionBindings` 的 arena 持有（trivially destructible）；external data pointer、shape、stride、dtype 或 alias 变化时必须重新 prepare。

`LinearF32Entry` 读取 `LinearPreparedArgs` 并调用其中已冻结的 kernel；F32 使用 `RunGemmA32B32Ref`/scalar/AVX2，F16/BF16 使用对应 dtype 的 reference 或 AVX2 widening kernel（失败时完整回退 reference）。

- 调用方（bindings 构建期的 params builder）必须保证 args 中的指针非空、维度/stride 合法且 backing storage 覆盖所有访问元素；每个被访问操作数的行/列 stride 对至少有一个为 1。
- 零 `row_count`/`out_features` 为 no-op；零 `in_features` 只写 0，不读取 input/weight。
- 绑定期通过 `MakeLinearGemmArgs` 为 reference 和 optimized GEMM 提供相同的参数映射。reference 使用 double 累加并写回 float。参数借用输入、权重和输出内存。

---

## 7. 验证清单

### 7.1 Correctness

- [ ] 固定小 shape：`(M=1, N=4, K=4)`、`(M=3, N=4, K=8)`。
- [ ] rank-1 input：`[8] @ [4, 8]` → `[4]`（`M=1` 退化）。
- [ ] Decode q_proj：`(1, 4096, 4096)`。
- [ ] Decode gate_proj：`(1, 11008, 4096)`。
- [ ] Decode lm_head：`(1, 32000, 4096)`。
- [ ] Prefill q_proj：`(16, 4096, 4096)`、`(128, 4096, 4096)`。
- [ ] Prefill gate_proj：`(128, 11008, 4096)`。
- [ ] SIMD tail：`K` 不是 8 / 16 / 32 的倍数。
- [ ] 非 2 的幂和质数 `K`、`N`。
- [ ] 随机输入：uniform、normal、mixed sign、small magnitude、large magnitude。
- [ ] NaN / Inf / denormal 行为按契约记录。
- [ ] 与 double reference 比较 `max_abs_diff` 和 `max_rel_diff`，按 4.3 阈值缩放 `K`。
- [x] `output` 与 `input` / `weight` 重叠应被拒绝：覆盖 same base pointer 与 distinct base pointer 的 partial overlap（`InvalidArgument`）、column stride 空隙下无法判定的 overlap（`Unimplemented`）、同一 allocation 内可证明不相交的视图仍被接受，以及 `K == 0` 路径的豁免。

### 7.2 Benchmark

- [ ] benchmark 不在计时循环内 malloc/free。
- [ ] 记录 `M`、`N`、`K`、dtype、ISA、线程数。
- [ ] 同时报告 optimized kernel 与 reference/baseline。
- [ ] 记录 latency、items/s（= 2*M*N*K）、GB/s、GFLOPS、speedup。
- [ ] 对 decode 小 shape（`M=1`）单独观察线程调度开销（Phase 1 单线程基线）。
- [ ] 对 prefill 大 shape 观察 row 维吞吐与 cache behavior。
- [ ] 阈值调整必须附带 before/after benchmark 数据。

---

## 8. 当前开放问题

1. **rank > 2 input 支持**（已解决）：reference 实现通过 `row_count` 展平可折叠 leading dims（rank-1 视为单行，rank > 2 需可折叠）；不可折叠布局在绑定期以 `Unimplemented` 拒绝。
2. **`kPacked` selector 与 packing 链路的衔接**：`BuildWeightPackingRequests` 已为每个 Linear 权重创建 `kPacked` 请求，由 `PrepackWeightRequests` 执行打包；第一版只注册 `kPlain` kernel，`kPacked` 请求会被 prepacker 做 memcpy fallback。需确认 fallback 路径不引入静默性能回归。
3. **bias 支持**：Llama 部分投影（如 QKV bias）有 bias；Phase 1 不实现。后续需要决定：扩展 schema 为 3 输入，还是通过 attrs 传递 bias 指针。
4. **累加精度策略**：大 `K`（`K=11008`）下 FP32 累加误差可能超出阈值；需要决定是否在 optimized kernel 中使用 Kahan / pairwise summation，还是接受放宽阈值。
5. **多线程阈值**：Prefill 阶段按 `M` 维切分的线程数阈值需要按目标硬件和 workload 通过 benchmark 固化，而不是写死为永久策略。
6. **`test_cpu_resolve_kernel.cpp` 回归**（已解决）：`kLinear` 的 nullptr 断言已随实现更新，resolve 测试覆盖 `kLinear` 正常解析路径。
