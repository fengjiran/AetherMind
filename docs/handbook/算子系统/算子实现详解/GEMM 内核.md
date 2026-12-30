# GEMM 内核

**本文引用的文件**
- [gemm_internal.h](../../../../src/backend/cpu/kernels/gemm/gemm_internal.h)
- [gemm_avx2_internal.h](../../../../src/backend/cpu/kernels/gemm/gemm_avx2_internal.h)
- [gemm_a32_b32_reference.cpp](../../../../src/backend/cpu/kernels/gemm/gemm_a32_b32_reference.cpp)
- [gemm_a32_b32_scalar.cpp](../../../../src/backend/cpu/kernels/gemm/gemm_a32_b32_scalar.cpp)
- [gemm_a32_b32_avx2.cpp](../../../../src/backend/cpu/kernels/gemm/gemm_a32_b32_avx2.cpp)
- [gemm_a32_b32_packed_b_reference.cpp](../../../../src/backend/cpu/kernels/gemm/gemm_a32_b32_packed_b_reference.cpp)
- [gemm_a32_b32_packed_b_avx2.cpp](../../../../src/backend/cpu/kernels/gemm/gemm_a32_b32_packed_b_avx2.cpp)
- [gemm_b16_avx2_internal.h](../../../../src/backend/cpu/kernels/gemm/gemm_b16_avx2_internal.h)
- [gemm_a32_b16_avx2_internal.h](../../../../src/backend/cpu/kernels/gemm/gemm_a32_b16_avx2_internal.h)
- [gemm_a16_b16_reference.cpp](../../../../src/backend/cpu/kernels/gemm/gemm_a16_b16_reference.cpp)
- [gemm_a16_b16_avx2.cpp](../../../../src/backend/cpu/kernels/gemm/gemm_a16_b16_avx2.cpp)
- [gemm_a16_b16_avx512bf16.cpp](../../../../src/backend/cpu/kernels/gemm/gemm_a16_b16_avx512bf16.cpp)
- [gemm_a16_b16_avx512fp16.cpp](../../../../src/backend/cpu/kernels/gemm/gemm_a16_b16_avx512fp16.cpp)
- [linear_internal.h](../../../../src/backend/cpu/kernels/linear/linear_internal.h)
- [linear_a32_w32_scalar.cpp](../../../../src/backend/cpu/kernels/linear/linear_a32_w32_scalar.cpp)
- [linear_a32_w32_avx2.cpp](../../../../src/backend/cpu/kernels/linear/linear_a32_w32_avx2.cpp)
- [linear_a32_optimized.cpp](../../../../src/backend/cpu/kernels/linear/linear_a32_optimized.cpp)
- [linear_entry.cpp](../../../../src/backend/cpu/kernels/linear/linear_entry.cpp)
- [cpu_packed_weight_layout.h](../../../../include/aethermind/backend/cpu/cpu_packed_weight_layout.h)
- [cpu_packed_weight_layout.cpp](../../../../src/backend/cpu/cpu_packed_weight_layout.cpp)
- [test_cpu_gemm_helpers.h](../../../../tests/unit/backend/cpu/kernels/test_cpu_gemm_helpers.h)
- [test_cpu_gemm_reference.cpp](../../../../tests/unit/backend/cpu/kernels/test_cpu_gemm_reference.cpp)
- [test_cpu_gemm_scalar.cpp](../../../../tests/unit/backend/cpu/kernels/test_cpu_gemm_scalar.cpp)
- [test_cpu_gemm_avx2.cpp](../../../../tests/unit/backend/cpu/kernels/test_cpu_gemm_avx2.cpp)
- [benchmark_cpu_gemm_microkernel.cpp](../../../../tests/benchmark/cpu_kernels/benchmark_cpu_gemm_microkernel.cpp)
- [benchmark_cpu_linear.cpp](../../../../tests/benchmark/cpu_kernels/benchmark_cpu_linear.cpp)
- [cpu-gemm-optimization.md](../../../operators/gemm/cpu-gemm-optimization.md)
- [cpu-gemm-packed-weight.md](../../../operators/gemm/cpu-gemm-packed-weight.md)
- [54h5mmi-gemm.md](../../../operators/gemm/benchmarks/54h5mmi-gemm.md)

## 目录

1. [引言](#引言)
2. [文件与职责](#文件与职责)
3. [接口、参数与数值合同](#接口参数与数值合同)
4. [执行路径与数据流](#执行路径与数据流)
5. [核心计算流程](#核心计算流程)
6. [优化手段与取舍](#优化手段与取舍)
7. [性能基准与验证结果](#性能基准与验证结果)
8. [依赖关系与模块边界](#依赖关系与模块边界)
9. [故障排查](#故障排查)
10. [后续优化方向](#后续优化方向)
11. [结论](#结论)
12. [附录](#附录)

## 引言

本文描述 AetherMind CPU 后端内部的 GEMM primitive。它不是图 IR 中的独立算子：`Linear`、`QkvLinear`、`GateUpLinear` 各自保留语义、shape、stride、alias 与 packed artifact 校验，然后把已冻结的矩阵参数交给这里的 driver。

逻辑合同是：

```text
output[m, n] = sum(k = 0..K-1) lhs[m, k] * rhs[k, n]
```

`Linear` 的权重按 `[N, K]` 行主序存储，因此实际调用等价于 `C = A × W^T`。GEMM 内部只看到 `rhs[k, n]` 与两个元素 stride，不区分“权重”和普通右操作数。

当前实现覆盖四条产品路径：

| 家族 | 入口 | 权重/操作数布局 | 累加与输出 | 主要消费者 |
|---|---|---|---|---|
| F32 × F32 | `RunGemmA32B32RhsKContigAvx2`、`RunGemmA32B32RhsNContigAvx2`、`RunGemmA32B32Scalar` | plain/identity `[N, K]` 行主序 | F32 累加、F32 输出 | Linear、QKV、GateUp、MatMul、Attention |
| F32 × packed B | `RunGemmA32B32PackedB` | `[K-panel][N-block][K-row][N-lane]` | F32 累加、F32 输出 | packed candidate 消费者 |
| F32 × B16 | `TryRunGemmA32Bf16Avx2Fma`、`TryRunGemmA32F16Avx2Fma` | BF16/F16 `[N, K]` RHS | F32 累加、F32 输出 | Linear、LM head、QKV、GateUp |
| A16 × B16 | `RunGemmA16B16Avx2Fma`、AVX-512 BF16/FP16 | F16/BF16 同型 | F32 累加、同型或 F32 输出 | 同型 A16 Linear |

本文覆盖实现结构、参数合同、分块与微内核、所有已采用的优化及其 trade-off、当前机器上的验证结果，以及后续方向。线程池、CUDA 和 INT8/INT4 不在范围内；MatMul 的 descriptor 与消费路径见 [执行路径台账](../../../operators/gemm/execution-path-matrix.md)。当前产品边界仍是单请求、单线程，热路径零堆分配。

**章节来源**
- [gemm_internal.h:24-225](../../../../src/backend/cpu/kernels/gemm/gemm_internal.h#L24-L225)
- [gemm_a32_b32_policy.h:50-96](../../../../src/backend/cpu/kernels/gemm/gemm_a32_b32_policy.h#L50-L96)
- [gemm_a32_b32_avx2.cpp:613-636](../../../../src/backend/cpu/kernels/gemm/gemm_a32_b32_avx2.cpp#L613-L636)
- [cpu-gemm-optimization.md](../../../operators/gemm/cpu-gemm-optimization.md)

## 文件与职责

GEMM 代码集中在 `src/backend/cpu/kernels/gemm/`，按“ISA 中立头文件 + 每 ISA 翻译单元 + reference”组织。

| 文件 | 职责 | 关键约束 |
|---|---|---|
| `gemm_internal.h` | `GemmArgs`、`PackedGemmF32Args`、`GemmA16B16Args` 与所有入口声明 | 必须保持 ISA 中立，不能包含 intrinsics；byte 指针不放宽对齐/对象访问规则 |
| `gemm_a32_b32_policy.h` | A32B32 AVX2 的 `F32KContigPlan`/`PlanF32KContigAvx2`、`F32NContigPlan`/`PlanF32NContigAvx2`、`PlanPackedB` 与 `CanUseF32NContigAvx2` | 纯函数、ISA 中立；分派阈值只在此处维护 |
| `gemm_avx2_internal.h` | AVX2/FMA 常量、F32 B-operand adapter、B panel 打包、共享 Nx16 累加 tile（支持 panel 固定 stride 与 N 连续运行期 stride）、N 连续小 M 32 列 tile、N 连续 8 列 masked 尾 tile | 只能被 `-mavx2 -mfma` 翻译单元包含；函数为 inline，会编译进每个消费者 |
| `gemm_a32_b32_reference.cpp` | 双精度累加 oracle | 不参与性能结论；是所有 fallback 的最终语义基线 |
| `gemm_a32_b32_scalar.cpp` | 可移植标量优化 driver | 无 intrinsics、零堆分配；允许编译器 auto-vectorization |
| `gemm_a32_b32_avx2.cpp` | F32 AVX2 小 M 直连微核（3×4 + 2/1 行余数）、K 连续 16 列复用、N 连续 small-M/blocked/masked 策略、6×16 blocked/direct | 仅 F32 plain/identity；不处理 packed artifact |
| `gemm_a32_b32_packed_b_reference.cpp` | packed-B 共享参数校验与双精度 oracle | 按 B-panel 逻辑索引逐元素求和；校验规则与 checked 入口一致 |
| `gemm_a32_b32_packed_b_avx2.cpp` | packed-B checked 入口、scan 与 blocked 消费者 | 消费 exact `cpu_bpanel_f32_kc512_nr16` 字节 |
| `gemm_b16_avx2_internal.h` | F16/BF16 B-operand widening policy 与 B16 panel 打包 | F16 需要 F16C；BF16 用整数移位 widening |
| `gemm_a32_b16_avx2_internal.h` | F32 A × 16-bit B 的 direct/blocked driver | 幅值安全域失败时返回 false，由调用方全量重算 |
| `gemm_a16_b16_reference.cpp` | 同型 A16/B16 的 F32 累加 oracle | 逐元素 byte-safe widening；零 K 写正零 |
| `gemm_a16_b16_avx2.cpp` | 同型 A16/B16 AVX2 widening 与 blocked | 48×128 FP32 输出块跨 K 面板保留 |
| `gemm_a16_b16_avx512bf16.cpp` | AVX-512 BF16 原生点积 | 仅通过 `IsBf16NativeDotProductSafe` 的域走原生指令 |
| `gemm_a16_b16_avx512fp16.cpp` | AVX-512 FP16 widening + F32 FMA | FP16 乘积在 F32 中精确，无额外域检查 |
| `linear_internal.h` | Linear 参数/驱动契约与 Linear 参数到 `GemmArgs` 的逻辑权重转置适配 | `MakeLinearGemmArgs` 只做字段映射，不做形状分类 |
| `linear_a32_w32_scalar.cpp` | F32 scalar wrapper，调用 `RunGemmA32B32Scalar` | 不复制 GEMM 逻辑 |
| `linear_a32_w32_avx2.cpp` | F32 K/N 连续 GEMM 入口的 Linear 适配（绑定期选择） | ISA 隔离在独立翻译单元 |
| `linear_a32_optimized.cpp` | B16 BF16/F16 AVX2 wrapper 与 reference fallback | F32 适配不再位于此文件 |
| `linear_entry.cpp` | binding 期冻结 driver、注册 descriptor | 热路径不查 registry、不做 shape 分类 |

6×16 微内核统一由 `gemm_avx2_internal.h` 的模板 `AccumulateF32TileNx16Avx2<Rows, KUnroll = 4, FixedRhsKStride = 0>` 实现（Rows 为 1/2/3/4/6，KUnroll 为 1/2/4；Rows=6 仅允许 KUnroll=1/2，KUnroll=4 会超出 16 YMM 预算并产生累加器 spill），通过 `rhs_k_stride` 同时支持 packed panel（默认 NR=16）与 N 连续原始 RHS 行距；`FixedRhsKStride > 0` 时打包/缓冲路径使用编译期 B 行步长（`kGemmAvx2NR = 16`，生成固定位移寻址并释放步长寄存器），`0` 表示使用运行时 `rhs_k_stride`（N 连续原始 B 与 N 尾余块）。核心按 `Rows` 分支使用显式命名累加器以避免数组物化到栈。F32 direct-A 的 6 行主循环实例化 `<6, 1>`，K 逐 1 推进，12 个显式命名标量累加器使热循环保持 0 YMM 栈访问；F32 N 连续的 6 行使用 `<6, 2>`、4 行使用 `<4, 2>`、2/1 行使用 K4；4/3/2/1 行尾以及 packed-B、A32×B16、A16×B16 的 6 行块使用 `<6, 2>`，这些路径的 4/2 行块使用默认 K 展开 4 的实例，N 连续小 M 的 3 行余块使用 `<3>` 实例。K1/K2/K4 是同一模板的不同编译期展开实例，性能结论仍不能互相替代。N 连续小 M 策略在 `gemm_avx2_internal.h` 中使用 32 列 × 1/2/3 行的显式累加器模板 `AccumulateF32TileNx32Avx2`，不改变共享 Nx16 消费者。

```mermaid
graph TB
    subgraph "语义与绑定"
        Linear["Linear / QKV / GateUp"]
        Prepared["LinearA32W32PreparedArgs<br/>args + driver"]
        GemmArgs["GemmArgs<br/>byte 指针 + 元素 stride"]
    end

    subgraph "GEMM 入口"
        Scalar["RunGemmA32B32Scalar"]
        Avx2["RunGemmA32B32RhsKContigAvx2<br/>RunGemmA32B32RhsNContigAvx2"]
        PackedB["RunGemmA32B32PackedB"]
        B16["TryRunGemmA32Bf16Avx2Fma<br/>TryRunGemmA32F16Avx2Fma"]
        A16["RunGemmA16B16*"]
    end

    subgraph "计算核心"
        Direct["3×4 直连微核<br/>2/1 行余数"]
        Tile6["6/4/2 × 16<br/>6 行 K1/K2，4/2 行 K4"]
        Scan["packed-B scan"]
        PackedBlocked["packed-B blocked"]
        B16Tile["A32×B16 2×4 / blocked"]
        A16Block["A16 dot / 48×128 blocked"]
    end

    Linear --> Prepared --> GemmArgs
    GemmArgs --> Scalar
    GemmArgs --> Avx2
    GemmArgs --> B16
    GemmArgs --> A16
    PackedB --> GemmArgs
    Avx2 --> Direct
    Avx2 --> Tile6
    PackedB --> Scan
    PackedB --> PackedBlocked
    B16 --> B16Tile
    A16 --> A16Block
```

**图示来源**
- [gemm_internal.h:24-225](../../../../src/backend/cpu/kernels/gemm/gemm_internal.h#L24-L225)
- [gemm_avx2_internal.h:23-824](../../../../src/backend/cpu/kernels/gemm/gemm_avx2_internal.h#L23-L824)
- [linear_internal.h:115-144](../../../../src/backend/cpu/kernels/linear/linear_internal.h#L115-L144)
- [linear_a32_w32_scalar.cpp:1-9](../../../../src/backend/cpu/kernels/linear/linear_a32_w32_scalar.cpp#L1-L9)
- [linear_a32_w32_avx2.cpp:1-15](../../../../src/backend/cpu/kernels/linear/linear_a32_w32_avx2.cpp#L1-L15)

**章节来源**
- [gemm_internal.h:1-225](../../../../src/backend/cpu/kernels/gemm/gemm_internal.h#L1-L225)
- [src/CMakeLists.txt:21-57](../../../../src/CMakeLists.txt#L21-L57)
- [src/CMakeLists.txt:150-193](../../../../src/CMakeLists.txt#L150-L193)

## 接口、参数与数值合同

### GemmArgs

`GemmArgs` 是 backend-private、已由调用方验证的借用执行视图：指针、逻辑形状和六个元素 stride。没有 layout/transpose 标志，也不携带 `alpha`/`beta`——契约固定为覆盖写 `C = A × B`。

| 字段 | 含义 |
|---|---|
| `m`、`n`、`k` | **逻辑**形状：`A=[M,K]`、`B=[K,N]`、`C=[M,N]` |
| `a`、`b`、`c` | `std::byte*` 借用指针；不隐含 dtype、对齐或对象生命周期 |
| `a_m_stride`、`a_k_stride` | A 沿 M / K 轴的元素跨距 |
| `b_k_stride`、`b_n_stride` | B 沿 K / N 轴的元素跨距 |
| `c_m_stride`、`c_n_stride` | C 沿 M / N 轴的元素跨距 |

**词汇一致**：契约字段与 driver 入口处 hoist 的局部变量同名，6 行 hoist 只是把字段读成局部整数：

```cpp
const auto* const lhs = reinterpret_cast<const float*>(args.a);
const int64_t lhs_m_stride = args.a_m_stride;
// rhs ← args.b / args.b_k_stride，output ← args.c / args.c_m_stride
```

`MatMulArgs` 保持 `lhs`/`rhs`/`output`：它是 batch 描述，每个 batch 再构造 `GemmArgs`。

合同要点：

- 对外语义是覆盖写 `C = A × B`，没有缩放或累加语义。
- `m == 0` 或 `n == 0` 是 no-op。
- `k == 0` 时向每个输出元素写正零（F32 为 `+0.0F`，A16 为同宽位零），不读取 `a` 或 `b`。
- 被访问的每个操作数必须至少含一个单位 stride（双单位是退化情形）；绑定期用 `IsSupportedGemmStridePair` 拒绝两个 stride 都非单位的组合，未被访问的操作数（空输出、零 K）不受此约束。
- 每个入口自行解释存储格式。F32 入口把被访问的地址视为自然对齐的 `float`；`std::byte*` 不构成放宽 F16/BF16 或非对齐标量访问的许可。B16/A16 入口明确按 byte 读取 16-bit 元素。
- 调用方负责 dtype、shape、stride、alias、地址范围与整数溢出校验；微内核不做高层合法性检查。
- 输出必须 injective，且与输入/权重可证明不重叠。fallback 可能重算并覆盖已经写出的部分结果，因此这条约束是安全前提。
- packed-B 路径的 `gemm.b` 与两个 B stride 必须为空/零，B 字节由 `packed_b` 描述。

**章节来源**
- [gemm_internal.h:24-74](../../../../src/backend/cpu/kernels/gemm/gemm_internal.h#L24-L74)

### PackedGemmF32Args

packed-B 参数在 `GemmArgs` 之上增加 artifact 描述：

| 字段 | 含义 |
|---|---|
| `packed_b` | exact `cpu_bpanel_f32_kc512_nr16` 字节，64 字节对齐 |
| `packed_nbytes` | 必须等于布局公式算出的完整字节数 |
| `logical_n`、`logical_k` | 完整权重的逻辑形状 |
| `weight_n_offset` | 当前输出 slice 在逻辑 N 上的起点 |
| `n_blocks` | `ceil(logical_n / 16)` |
| `gemm.n` | 当前输出 slice 宽度，必须满足 `n <= logical_n - weight_n_offset` |

`gemm.b` 与 `gemm.ldb` 在 packed 路径中不使用，且必须是 `nullptr` 与 `0`；`ValidatePackedBArgs` 校验该哨兵，避免"空 B"与"packed B"混淆。校验失败返回 `InvalidArgument`，不会尝试把 packed 字节当作 plain RHS。

**章节来源**
- [gemm_internal.h:76-91](../../../../src/backend/cpu/kernels/gemm/gemm_internal.h#L76-L91)
- [gemm_a32_b32_packed_b_reference.cpp:11-45](../../../../src/backend/cpu/kernels/gemm/gemm_a32_b32_packed_b_reference.cpp#L11-L45)

### GemmA16B16Args

同型 A16/B16 在 `GemmArgs` 之外记录 `operand_dtype` 与 `output_dtype`。两个输入共享同一 16-bit dtype，输出可以是同型或 F32。所有 driver 都用 F32 累加，写回时一次性转换。

**章节来源**
- [gemm_internal.h:93-103](../../../../src/backend/cpu/kernels/gemm/gemm_internal.h#L93-L103)

### 数值门与 fallback

| 设施 | 作用 | 失败行为 |
|---|---|---|
| `GemmInputMagnitude` | 求一行 A 的最大有限绝对值；非有限输入返回 `+inf` | 归约门拒绝该 tile |
| `GemmReductionMagnitudeIsSafe` | 用 `|lhs|·|rhs|·k <= FLT_MAX/2` 证明所有部分和不可能溢出 | 返回 false，调用方全量重算 |
| `IsBf16NativeDotProductSafe` | 逐元素检查 BF16 指数，排除非有限、subnormal 与接近 F32 溢出的乘积 | 返回 false，回退 reference |

这些门只覆盖 optimized 路径无法保持 IEEE 语义的输入。合法但不能走 fast path 的布局直接走 compatible scalar/reference，而不是缩窄 operator 合同。

**章节来源**
- [gemm_internal.h:105-143](../../../../src/backend/cpu/kernels/gemm/gemm_internal.h#L105-L143)
- [gemm_a16_b16_reference.cpp:8-40](../../../../src/backend/cpu/kernels/gemm/gemm_a16_b16_reference.cpp#L8-L40)
- [gemm_a16_b16_avx512bf16.cpp:44-78](../../../../src/backend/cpu/kernels/gemm/gemm_a16_b16_avx512bf16.cpp#L44-L78)

### 入口与前置条件

| 入口 | 前置条件 | 不满足时 |
|---|---|---|
| `RunGemmA32B32Reference` | 任意 reference-legal stride | 无 fallback；自身是 oracle |
| `RunGemmA32B32Scalar` | `k > 0`、`a_k_stride == 1`、`c_n_stride == 1`，且 RHS K 或 N 连续 | 委托 reference |
| `RunGemmA32B32RhsKContigAvx2` | `m/n/k > 0`、`a_k_stride == 1`、`b_k_stride == 1`、`c_n_stride == 1`；内部按尺寸选策略并覆盖全部尾部 | 无 fallback；前置条件由调用方保证 |
| `RunGemmA32B32RhsNContigAvx2` | `m/n/k > 0`、`a_k_stride == 1`、`b_n_stride == 1`、`c_n_stride == 1`；16 列对齐主体 + masked 8 列 AVX2 尾列 | 无 fallback；前置条件由调用方保证 |
| `RunGemmA32B32PackedB` | artifact 校验通过；`M>=9` 且 slice 对齐时走 blocked | 降级 scan；scan 再降级 reference |
| `TryRunGemmA32Bf16Avx2Fma` | `k > 0`、`a_k_stride == 1`、`b_k_stride == 1`、`c_n_stride == 1` | 返回 false，调用方调用 B16 reference |
| `RunGemmA16B16Avx2Fma` | 两个操作数 `k_stride == 1`；blocked 另需 `M>8`、`K>=8`、`N>=16`、`c_n_stride == 1` | 委托 A16 reference |

注意：两个布局专用入口都不做 CPU 能力检测；descriptor 的 `cpu_requirements` 和 `CpuCapabilities` 已在 resolve 阶段保证 AVX2/FMA 可用，直接调用的内部 consumer 负责满足相同前置条件。

普通 FP32 的 Reference、Scalar 与 AVX2 入口均为 `void noexcept`：它们消费调用方已校验的 `GemmArgs` 并直接写 output，没有运行期失败分支。packed-B checked 入口仍返回 `Status`，并在选择 scan/blocked 消费者前统一校验 artifact。GCC 下 AVX2 入口保留普通调用边界，避免 sibling-call lowering 退化 prepared Linear Prefill。

K 连续内部按以下路径分派：

- `3 <= M <= 9 && K >= 128 && N > 16`：按 16 列分组复用原始权重，走不打包直连微核（3×4 主微核 + 2/1 行余数 kernel）；M=9 不再默认进入 blocked。
- `M <= 8` 或 `N < 16`：按 full-N 的直连微核；M 按 3 行分块，余数 2/1 行分别走专用 2×4 / 1×4 kernel。
- 其余：6×16 blocked；所有 M 行都由 blocked 驱动覆盖，奇数 M 的最后一行由 1×16 core 在同一 B panel pass 内完成。

N 连续路径要求 `b_n_stride == 1` 且满足 `CanUseF32NContigAvx2`（`K>=8`、单行 `N>=64`、一般多行 `N>=8`，另有[高 M 窄列规则](../../../operators/gemm/cpu-gemm-optimization.md#fp32-avx2-n-连续高-m-窄列分派)），由 `PlanF32NContigAvx2` 在三种策略中选择：`N<16` 为 masked 8 列尾块 `kMaskedTailOnly`；`M<=3, N>=16` 为 32 列 × 精确 1/2/3 行、KC=64 的 `kTinyM`；`M>=4, N>=16` 为原 KC=128、16 列、6/4/2/1 行的 `kBlockedPanel`。`kTinyM` 主体按 32 列对齐，余下不足 32 列由 16 列主体块和 8 列尾块覆盖；`M=3` 时 16 列余块和 8 列尾块也使用精确 3 行实例，不再拆成 2+1 行。

**章节来源**
- [gemm_internal.h:145-225](../../../../src/backend/cpu/kernels/gemm/gemm_internal.h#L145-L225)
- [gemm_a32_b32_policy.h:50-96](../../../../src/backend/cpu/kernels/gemm/gemm_a32_b32_policy.h#L50-L96)
- [gemm_a32_b32_scalar.cpp:332-368](../../../../src/backend/cpu/kernels/gemm/gemm_a32_b32_scalar.cpp#L332-L368)
- [gemm_a32_b32_avx2.cpp:613-636](../../../../src/backend/cpu/kernels/gemm/gemm_a32_b32_avx2.cpp#L613-L636)
- [gemm_a16_b16_avx2.cpp:153-190](../../../../src/backend/cpu/kernels/gemm/gemm_a16_b16_avx2.cpp#L153-L190)

## 执行路径与数据流

### 从 Linear 到 GEMM

```mermaid
sequenceDiagram
    participant Op as "Linear 算子"
    participant Registry as "KernelRegistry / CpuBackend"
    participant Builder as "KernelParamsBuilder"
    participant Prepared as "LinearA32W32PreparedArgs"
    participant Driver as "GEMM driver"
    participant Core as "microkernel"

    Op->>Registry: "PrepareKernel(selector, params)"
    Registry-->>Op: "ResolvedKernel"
    Op->>Builder: "binding 期构建参数"
    Builder->>Builder: "校验 dtype/rank/stride/alias"
    Builder->>Builder: "按 shape/layout 冻结 driver"
    Builder-->>Prepared: "args + driver 指针"
    Op->>Driver: "Execute: driver(args)"
    Driver->>Core: "直连 3×4 / 6×16 / panel / 余数 kernel"
    Core-->>Op: "覆盖写 output"
```

Linear 参数到 GEMM 参数的字段映射由 `MakeLinearGemmArgs` 完成，不做任何重排或拷贝：

| `LinearArgs` | `GemmArgs` |
|---|---|
| `input` | `a` |
| `weight` | `b` |
| `output` | `c` |
| `row_count` | `m` |
| `out_features` | `n` |
| `in_features` | `k` |
| `input_row_stride` | `lda`（本路径恒为 `Row + NoTrans`） |
| `input_col_stride` | `a_k_stride` |
| `weight_col_stride` | `b_k_stride` |
| `weight_row_stride` | `ldb`（本路径恒为 `Row + Trans`） |
| `output_row_stride` | `ldc` |
| `output_col_stride` | `c_n_stride` |

`MakeLinearGemmArgs` 把 Linear 的输入/权重/输出行列 stride 直接映射为六个 `GemmArgs` stride（权重 `[N,K]` 时 B 的 K 轴为单位 stride）；绑定期要求每个被访问操作数的行/列 stride 对至少有一个为 1，双非单位 stride 布局返回 `InvalidArgument`。输入或输出列 stride 非 1 时，绑定层按既有规则改选 reference driver；reference driver 也通过 `MakeLinearGemmArgs` 复用 `RunGemmA32B32Ref`。

`BuildLinearF32OptimizedArgs<Packed, Native>` 通过共享的 `SelectLinearF32Driver` 选择：

1. 若 `row_count == 0 || out_features == 0 || in_features == 0`、K 很小且 M/N 也小、或输入或输出列 stride 非 1，则冻结为 `RunLinearF32Ref`；
2. 否则若编译期有 AVX2/FMA 且 `allow_avx2`：按 `SelectF32RhsContiguityAvx2` 绑定 K 连续 `RunLinearF32Avx2RhsKContig` 或 N 连续 `RunLinearF32Avx2RhsNContig`；
3. 其余保持 `RunLinearF32Scalar`。

这里的“K 很小”条件是 `in_features < 8 && (row_count <= 8 || out_features < 16)`；N 连续 AVX2 的条件是 `K >= 8` 且 `M == 1 ? N >= 64 : N >= 8`。原因是极短 K 没有足够的向量主体，单行窄 N 与不足一个 8-lane 向量的形状仍由 scalar 更划算；通过该谓词后，小 M、窄 N 与常规多行策略由 `PlanF32NContigAvx2` 选择。

**章节来源**
- [linear_entry.cpp:24-51](../../../../src/backend/cpu/kernels/linear/linear_entry.cpp#L24-L51)
- [linear_internal.h:115-144](../../../../src/backend/cpu/kernels/linear/linear_internal.h#L115-L144)
- [linear_a32_w32_scalar.cpp:1-9](../../../../src/backend/cpu/kernels/linear/linear_a32_w32_scalar.cpp#L1-L9)
- [linear_a32_w32_avx2.cpp:1-15](../../../../src/backend/cpu/kernels/linear/linear_a32_w32_avx2.cpp#L1-L15)
- [linear_internal.h:20-43](../../../../src/backend/cpu/kernels/linear/linear_internal.h#L20-L43)

### descriptor 与优先级

| descriptor 名称 | 优先级 | ISA 要求 | 说明 |
|---|---:|---|---|
| `cpu::linear_f32_w32_scalar` | 10 | 无 | plain F32 scalar optimized |
| `cpu::linear_f32_w32_packed_identity_scalar` | 10 | 无 | identity packed 的 scalar 路径 |
| `cpu::linear_f32_w32_packed_bpanel_candidate` | 10 | AVX2 + FMA | bpanel candidate，exact recipe |
| `cpu::linear_f32_w32_avx2_fma` | 20 | AVX2 + FMA | plain F32 生产主路径 |
| `cpu::linear_f32_w32_packed_identity_avx2_fma` | 20 | AVX2 + FMA | identity packed 生产主路径 |
| `cpu::linear_f32_wbf16_avx2_fma` | 20 | AVX2 + FMA | F32 × BF16；另有 `_packed_identity_` 变体 |
| `cpu::linear_f32_wf16_avx2_fma` | 20 | AVX2 + FMA + F16C | F32 × F16；另有 `_packed_identity_` 变体 |
| `cpu::linear_f16_wf16_avx2_fma` / `cpu::linear_bf16_wbf16_avx2_fma` | 20 | AVX2 + FMA（F16 另需 F16C） | 同型 A16 plain；各有 `_out32_`、`_packed_identity_`、`_out32_packed_identity_` 变体 |
| `cpu::linear_f16_wf16_avx512_fp16` / `cpu::linear_bf16_wbf16_avx512_bf16` | 30 | AVX-512F + FP16/BF16 | 同型 A16 原生点积；各有 `_out32_`、`_packed_identity_`、`_out32_packed_identity_` 变体 |

identity optimized 的优先级高于 bpanel candidate，所以默认生产路径不会因为 packed artifact 存在就切换到 B-panel。B-panel 需要显式实验入口或后续 promotion 决策。

**章节来源**
- [linear_entry.cpp:962-1097](../../../../src/backend/cpu/kernels/linear/linear_entry.cpp#L962-L1097)
- [linear_entry.cpp:1263-1458](../../../../src/backend/cpu/kernels/linear/linear_entry.cpp#L1263-L1458)
- [linear_entry.cpp:1418-1458](../../../../src/backend/cpu/kernels/linear/linear_entry.cpp#L1418-L1458)

### F32 分派树

```mermaid
flowchart TD
    Enter(["调用方按已验证布局选择 GEMM driver"]) --> Base{"m/n/k>0、A-K/C-N 单位步长？"}
    Base -->|否| Scalar["RunGemmA32B32Scalar"]
    Base -->|是| RhsK{"RHS K 连续？"}
    RhsK -->|是| KGroup{"3≤M≤9、K≥128、N>16？"}
    KGroup -->|是| ColGroup["16 列分组直连微核<br/>权重按 16 列复用"]
    KGroup -->|否| KSmall{"M≤8 或 N<16？"}
    KSmall -->|是| Direct["3×4 直连主微核<br/>2/1 行余数 kernel"]
    KSmall -->|否| Blocked["6×16 blocked<br/>nb 外层；奇数尾行 1×16 并入"]
    RhsK -->|否| RhsN{"RHS N 连续且<br/>K≥8、M=1?N≥64:N≥8？"}
    RhsN -->|是| NPlan{"N<16？"}
    NPlan -->|是| NMasked["masked 8 列尾块 only"]
    NPlan -->|否| NMM{"M≤3？"}
    NMM -->|是| NTinyM["TinyM AVX2<br/>KC=64、32 列、1/2/3 行精确 tile"]
    NMM -->|否| NBlocked["blocked N AVX2<br/>KC=128、6/4/2/1 行、16 列"]
    RhsN -->|否| Scalar
    Scalar --> ScalarLayout{"k>0 且 A-K/输出-N 单位 stride？"}
    ScalarLayout -->|否| Ref["RunGemmA32B32Reference"]
    ScalarLayout -->|"RHS K 连续"| KPath{"M"}
    KPath -->|"M=1"| K4["4 列 K-contiguous block"]
    KPath -->|"M≥3 且 N≥32 且 K≥32"| Panel["32×128 转置 panel"]
    KPath -->|"M≤8"| KSmallScalar["2/1 行 4 列 block"]
    KPath -->|"M>8"| KGeneric["4/2/1 行 4 列 block"]
    ScalarLayout -->|"RHS N 连续"| NPath{"M"}
    NPath -->|"M=1"| N4["4 列 N-contiguous block"]
    NPath -->|"M≥2"| NGeneric["4/2/1 行 NC/KC"]
    ScalarLayout -->|"都不连续"| Ref
```

K 连续 16 列路径只覆盖 `M=3..9`；M=9 在 `K>=128,N>16` 时不再进入 blocked。RHS 两个 stride 都非 1 时 scalar 最终委托 reference。

**图示来源**
- [gemm_a32_b32_policy.h:50-96](../../../../src/backend/cpu/kernels/gemm/gemm_a32_b32_policy.h#L50-L96)
- [gemm_a32_b32_avx2.cpp:585-636](../../../../src/backend/cpu/kernels/gemm/gemm_a32_b32_avx2.cpp#L585-L636)
- [gemm_a32_b32_avx2.cpp:585-607](../../../../src/backend/cpu/kernels/gemm/gemm_a32_b32_avx2.cpp#L585-L607)
- [gemm_a32_b32_scalar.cpp:332-368](../../../../src/backend/cpu/kernels/gemm/gemm_a32_b32_scalar.cpp#L332-L368)

### 数据布局变换

```text
A (row-major, M×K) ───────────────► microkernel 直接广播
W (row-major, N×K) ──8 行一组──► B panel [kc][16] ──► microkernel 连续加载
C (row-major, M×N) ◄────────────── 覆盖写 / K 面板内累加
```

- F32 K-contiguous 16 列复用：A 直接读；每组 16 个权重行在所有 3/2/1 行块之间复用，不生成 B panel；N 尾由 2/1 列余数 kernel 覆盖。
- F32 blocked：A 不打包；B 按 `nb → kb` 顺序打包成 k-major panel，F32 的 6 行主循环使用模板 `<6, 1>`（direct K1）。
- F32 N-contiguous：B 按 N 连续视图传入，常规主体按形状和 B 行距选择直接读取或临时打包。`kTinyM`（M<=3）用 32 列、精确 1/2/3 行 tile，KC=64，沿 N 加载四个 8-wide 向量并广播 A 行；`kBlockedPanel`（M>=4）每次取 16 列，两个 8-wide load，按 6/4/2/1 行贪心累加（6/4 行 K2，2/1 行 K4），KC=128；首 panel 覆盖写，后续 panel 在 store 时累加。`kTinyM` 余下不足 32 列由 16 列主体块 + masked 8 列尾块覆盖；`kBlockedPanel`/`kMaskedTailOnly` 的不足 16 列由 masked 8 列尾块覆盖。
- packed-B：B 在准备期已经按 `[k_panel][n_block][k][n_lane]` 固化；运行期只打包 A，blocked 主循环使用共享 K4。
- B16：权重在打包时做 widening；A 可以直接读，或按短/长 Prefill 规则打包；共享 6×16 内核 K 展开 4。
- A16：A 与 B 都在运行期按 48×512 / 512×16 转成 F32，输出块 48×128 跨 K 面板保留；共享 6×16 内核 K 展开 4。

**章节来源**
- [gemm_avx2_internal.h:46-127](../../../../src/backend/cpu/kernels/gemm/gemm_avx2_internal.h#L46-L127)
- [gemm_a32_b32_avx2.cpp:179-583](../../../../src/backend/cpu/kernels/gemm/gemm_a32_b32_avx2.cpp#L179-L583)
- [gemm_a32_b32_avx2.cpp:585-607](../../../../src/backend/cpu/kernels/gemm/gemm_a32_b32_avx2.cpp#L585-L607)
- [gemm_a32_b32_packed_b_avx2.cpp:126-196](../../../../src/backend/cpu/kernels/gemm/gemm_a32_b32_packed_b_avx2.cpp#L126-L196)
- [gemm_a16_b16_avx2.cpp:80-151](../../../../src/backend/cpu/kernels/gemm/gemm_a16_b16_avx2.cpp#L80-L151)

## 核心计算流程

### F32 reference

`RunGemmA32B32Reference` 是三重循环：行 → 列 → K。每个点积先用 `double` 保存，最后一次窄化为 F32。零 `m/n` 直接返回；零 `k` 写 `+0.0F`。它同时是所有 layout 的最终 fallback，不能作为性能基线。

**章节来源**
- [gemm_a32_b32_reference.cpp:5-25](../../../../src/backend/cpu/kernels/gemm/gemm_a32_b32_reference.cpp#L5-L25)

### F32 scalar optimized

scalar driver 的目标不是替代 AVX2，而是在无 SIMD 或 SIMD 不适用时提供可移植的快路径。

**K-contiguous 4 列 block**（`RunRhsKContigOutputBlock<Rows>`）：

- 外层按 4 个输出列分块；4 个权重行指针只计算一次。
- 内层 K 每步处理 2 个元素，`Rows × 4` 个标量累加器。
- `Rows ∈ {1,2,4}`：M=1、M=2、generic M 的行分解分别是 `1`、`2`、`4/2/1`。
- 列循环边界是常量，`-O3` 会完全展开并把 `std::array` 标量替换；Release 反汇编中该函数只剩 4 个 `shufps`。
- 剩余 `N % 4` 列走逐列点积。

**32×128 转置 panel**（`RunRhsKContigPanelRows`）：

- 仅当 `M>=3 && N>=32 && K>=32` 时使用。
- 对每个 32 列块，把 B 的 `32 × 128` 切片转置到 `alignas(64) float panel[128][32]`（16 KiB）。
- 每个 K 面板内，每一行持有 32 个 sum；`kb != 0` 时先从输出读回部分和，继续按升序 K 累加。
- N 尾（`<32` 列）改走 4 列 generic 路径。
- 面板的转置成本由 M 行共同摊薄，所以 M=2 被明确排除；M=2 只有一次 B 遍历，panel 反而更慢。

**N-contiguous 路径**（`RunRhsNContigRowBlock<Rows>`）：

- 适用于 B 的 N 方向连续（`b_n_stride == 1`）、K 方向有跨度（例如 `[K, N]` 行主序）。
- `NC=128`、`KC=128`；若 `N<=128`，单个 N 块覆盖全部输出，直接跑完整 K，避免部分和往返。
- 遍历顺序是 K panel → N block → row → K；同一小块 B 页在推进 K 前被相邻 N tile 复用。
- 最多 4 行的 sum 暂存为 `4 × 128` floats（2 KiB），不分配堆内存。
- `N<=64 && K<=128 && b_k_stride<=64` 的 tiny 多行形状走 4 列轻量路径，避免宽暂存设置开销。

`kScalarSmallMMax = 8` 是保守分界，不是实测阈值；在 K-contiguous 下它只决定 panel 不适用的形状（M=2、K 太小、N 太窄）。

**章节来源**
- [gemm_a32_b32_scalar.cpp:10-28](../../../../src/backend/cpu/kernels/gemm/gemm_a32_b32_scalar.cpp#L10-L28)
- [gemm_a32_b32_scalar.cpp:154-239](../../../../src/backend/cpu/kernels/gemm/gemm_a32_b32_scalar.cpp#L154-L239)
- [gemm_a32_b32_scalar.cpp:281-328](../../../../src/backend/cpu/kernels/gemm/gemm_a32_b32_scalar.cpp#L281-L328)
- [gemm_a32_b32_scalar.cpp:30-152](../../../../src/backend/cpu/kernels/gemm/gemm_a32_b32_scalar.cpp#L30-L152)

### F32 AVX2 小 M 直连微核与 K 连续 16 列复用

K 连续 driver 将 M 按 3 行分块。完整行块和 2/1 行余数分别调用 `ComputeF32KContigTileAvx2<3, 4>`、`<2, 4>` 和 `<1, 4>` 处理完整的 4 列块。

- `3 <= M <= 9 && K >= 128 && N > 16`：外层按 16 列分组调用 `RunKContigRawRowsAvx2`，每组权重行服务全部 3 行块与 2/1 行余数；M=9 长形状走这里，不再进 blocked。
- `M <= 8` 或 `N < 16`：按 full-N 的直连微核；`M=1` 由 1×4 余数 kernel 覆盖，`M=2` 由 2×4 余数 kernel 覆盖。
- 其余：进入 6×16 blocked（见下一节）。

基本直连微核的行为：

- `ComputeF32KContigTileAvx2<3, 4>` 每次处理 3 行 A、4 列 B、8 个 K，12 个累加器保持独立。B 逐列加载，3 个 A 向量共用同一个 B 向量。
- 3×4 主微核使用 12 个累加器 + 3 个 A 向量 + 1 个 B 临时向量 = 16 个 YMM；2×4 余数 kernel 为 8 个累加器 + 2 个 A 向量 + 1 个 B 临时向量 = 11 个 YMM；1×4 余数 kernel 保留每列双累加链（K 展开 16）。
- K 主循环结束后做水平归约，剩余 K 用标量补齐；输出直接覆盖写。
- N 余数 1/2 列调用同一模板的 `<Rows, 1>` 和 `<Rows, 2>` 实例。3 行实例使用 K8，1/2 行实例在 `K>=32` 时使用 K16 双链。
- K-panel cache blocking 曾在小 M 路径实现并测量，但面板级归约/累加器重建成本超过缓存复用收益，已移除。

**章节来源**
- [gemm_avx2_internal.h 中的 4/2/1 列微内核](../../../../src/backend/cpu/kernels/gemm/gemm_avx2_internal.h#L129-L465)
- [gemm_a32_b32_avx2.cpp 中的尾列微内核与行块分派](../../../../src/backend/cpu/kernels/gemm/gemm_a32_b32_avx2.cpp#L342-L464)
- [gemm_a32_b32_avx2.cpp 中的 K 连续策略执行](../../../../src/backend/cpu/kernels/gemm/gemm_a32_b32_avx2.cpp#L233-L335)

### F32 AVX2 blocked 6×16（F32 direct K1）

blocked 路径在 K 连续分派落到最后一行时处理 `M>=10`，或 `M=9` 且 `N==16`，或 `M=9` 且 `K<128 && N>16` 的形状；同时要求 A 的 K stride、RHS 的 K stride 与输出 N stride 均为 1。`M=9` 且 `N<16` 仍走 full-N 直连微核。`PlanF32KContigAvx2` 在进入主循环前按 M 选择分块驱动：`M<512` 使用三层 `kPackBMicroPanel`，`M>=512` 使用五层 `kPackBMacroPanel`。

1. `n_full = n - n % 16`，分块驱动覆盖全部 M 行，奇数 M 的最后一行也由 16 列内核完成；N 尾由 `RunKContigPlanAvx2` 在分发驱动后统一交给 `RunKContigRawRowsAvx2`。
2. 三层 `kPackBMicroPanel` 调用 `RunKContigPackBMicroPanelDriverAvx2`，循环为 `Nb(16) → Kc(512) → Mr(6/4/3/2/1)`：每个 `(Nb, Kc)` 把 16 个权重行转置为 `[kc][16]` B panel（32 KiB 对齐栈缓冲），并对全部 M 行复用；核心自行覆盖写完整的 `m × n_full` 矩形（首个 K panel 覆盖，后续 panel 累加）。
3. 五层 `kPackBMacroPanel` 调用 `RunF32MacroPanelDriverAvx2<kTransposeKContigMacroConfig>`，按 `Nc(64) → Kc(512) → Mc(96) → Nr(16) → Mr(6/4/3/2/1)` 遍历。每个 `(Nc, Kc)` 面板把 `nc/16` 个 16 列 B 微面板转置到 `[nc/16][kc][16]` 的 128 KiB 对齐栈缓冲，供所有 `Mc` 行块复用。
4. 同一个 `mc × kc` 的 A 块连续服务最多四组 16 列。两个分块驱动共用 `AccumulateF32PanelNx16Avx2<1, 4>`，其中 6 行和 4/3/2/1 行分别使用 K 展开 1 和 4。`Mc=96` 是 6 的倍数，五层的 4/3/2/1 行尾出现在最后一个不足 96 行的块。
5. K 面板之间的部分和通过输出读改写传递：首个 panel 直接 store 覆盖核心，后续 panel load-add-store。外部语义仍是覆盖写，不再预清零。
6. N 尾（最多 15 列）由 `RunKContigRawRowsAvx2` 统一覆盖，由 3/2/1 行块与 4/2/1 列余数 kernel 处理；两套分块驱动都不处理 N 尾。

```mermaid
flowchart LR
    A["A 行（row-major）"] -->|"broadcast_ss"| Core["6/4/3/2/1 行 × 16 列累加核心<br/>F32 6 行 direct K1"]
    W["W 行（row-major, N×K）"] --> Pack["BuildGemmBKMajorAvx2<br/>三层单面板 / 五层 nc/16 微面板"] --> Panel["B panel [kc][16]（32 KiB）<br/>或 macro panel [nc/16][kc][16]（≤128 KiB）"] -->|"_mm256_loadu_ps"| Core
    Core -->|"首 panel 覆盖，后续 load-add-store"| C["C 核心 m × n_full"]
    C -->|"N 尾 ≤15 列"| RP["RunKContigRawRowsAvx2"]
```

**图示来源**
- [共享的行循环和五层驱动](../../../../src/backend/cpu/kernels/gemm/gemm_a32_b32_avx2.cpp#L44-L223)
- [K 连续分块驱动与分派](../../../../src/backend/cpu/kernels/gemm/gemm_a32_b32_avx2.cpp#L280-L335)
- [gemm_avx2_internal.h:642-824](../../../../src/backend/cpu/kernels/gemm/gemm_avx2_internal.h#L642-L824)

微内核结构：

F32 6 行 direct（`AccumulateF32TileNx16Avx2<6, 1>`，K 展开 1）：

```text
acc[6][2] = 0
for k in 0..kc-1:
    b0 = panel[k][0..7]; b1 = panel[k][8..15]
    for r in 0..5:
        x = broadcast(A[row r][k])
        acc[r][0] = fma(x, b0, acc[r][0])
        acc[r][1] = fma(x, b1, acc[r][1])
for r:
    if accumulate:
        out[row r][0..7]  += acc[r][0]
        out[row r][8..15] += acc[r][1]
    else:
        out[row r][0..7]  = acc[r][0]
        out[row r][8..15] = acc[r][1]
```

共享 Nx16 模板（Rows∈{1,2,3,4,6}，KUnroll∈{1,2,4}，Rows=6 仅允许 KUnroll=1/2；F32 6 行使用 1，B16/A16/packed-B 的 6 行使用 2，F32 4/3/2/1 行尾使用默认 4，N 连续小 M 的 3 行余块使用 3；Rows=1 要求 KUnroll=4 并按模 4 交错维护四组链（8 个累加器），Rows=2 要求 KUnroll=4 并额外维护偶奇第二组累加器（8 个累加器），均写回前合并；下面以单组累加器的 K 展开 4 为例）：

```text
acc[Rows][2] = 0
for kk in steps of 4:
    for s in 0..3:
        b0 = panel[kk+s][0..7]; b1 = panel[kk+s][8..15]
        for r in 0..Rows-1:
            x = broadcast(A[row r][kk+s])
            acc[r][0] = fma(x, b0, acc[r][0])
            acc[r][1] = fma(x, b1, acc[r][1])
for r:
    if accumulate:
        out[row r][0..7]  += acc[r][0]
        out[row r][8..15] += acc[r][1]
    else:
        out[row r][0..7]  = acc[r][0]
        out[row r][8..15] = acc[r][1]
```

F32 direct-A 与 packed-B 的首个 K panel 传 `accumulate=false`，直接覆盖 tile；后续 panel 读回部分和再累加。B16/A16 仍先清零输出或 scratch，使用默认 `accumulate=true`。寄存器预算：

| tile | 累加器 | B 向量 | A 广播 | 合计 YMM |
|---|---:|---:|---:|---:|
| 6×16 | 12 | 2 | 1 | 15 |
| 4×16 | 8 | 2 | 1 | 11 |
| 3×16 | 6 | 2 | 1 | 9 |
| 2×16 | 4 | 2 | 1 | 7 |

6 行是 16 个 YMM 下能容纳的最大满 tile；8 行需要 16 个累加器 + 2 个 B + 1 个 A，会溢出。`M=16` 的分解是 6+6+4，`M=64` 是 10×6+4，`M=128` 是 21×6+2，`M=48` 是 8×6。

N 尾和 M 尾的语义：

- 若 `N < 16`，生产入口直接用直连微核覆盖全部输出。
- 所有 M 行走 blocked；奇数 M 的最后一行由 blocked 内的 1×16 core 在同一 B panel pass 内处理，不再保留 M 尾。
- `n_full = n - n%16` 保证 blocked 内核不会写越界；最多 15 列给 `RunKContigRawRowsAvx2`（4/2/1 列余数 kernel）覆盖，与核心互不重叠。
- M=9 是否进入本路径取决于 K/N：`K>=128 && N>16` 时走 16 列分组直连微核，不进入 blocked。

直接 A 的测量使用生产入口 `RunGemmA32B32RhsKContigAvx2`。要测 blocked，可选 `M=16/64, K=N=4096`。

**章节来源**
- [gemm_a32_b32_avx2.cpp:179-583](../../../../src/backend/cpu/kernels/gemm/gemm_a32_b32_avx2.cpp#L179-L583)
- [gemm_a32_b32_avx2.cpp:179-223](../../../../src/backend/cpu/kernels/gemm/gemm_a32_b32_avx2.cpp#L179-L223)
- [gemm_a32_b32_avx2.cpp:280-309](../../../../src/backend/cpu/kernels/gemm/gemm_a32_b32_avx2.cpp#L280-L309)
- [gemm_a32_b32_avx2.cpp:613-636](../../../../src/backend/cpu/kernels/gemm/gemm_a32_b32_avx2.cpp#L613-L636)
- [gemm_avx2_internal.h:642-824](../../../../src/backend/cpu/kernels/gemm/gemm_avx2_internal.h#L642-L824)

### F32 AVX2 N 连续 direct

当 RHS 是 `[K, N]` 行主序（`b_n_stride == 1`，`b_k_stride` 可大于 1）且满足 `CanUseF32NContigAvx2`（`K>=8`、单行 `N>=64`、一般多行 `N>=8`，另有[高 M 窄列规则](../../../operators/gemm/cpu-gemm-optimization.md#fp32-avx2-n-连续高-m-窄列分派)）时，调用方选择 `RunGemmA32B32RhsNContigAvx2`。入口先调用 `PlanF32NContigAvx2`，按形状选择 `kMaskedTailOnly`、`kTinyM` 或 `kBlockedPanel`，再由 `RunNContigPlanAvx2` 分发。计划记录策略和 `n_full`，五层主体由 `ShouldPackB` 决定临时 B 打包。

- `kMaskedTailOnly`（`N<16`）：主体不运行，`RunNContigRemainderAvx2` 用 8 列尾块覆盖全部列；8～15 列的首个 8 列块走满宽路径。
- `kTinyM`（`M<=3`、`N>=16`）：`RunNContigTinyMDriverAvx2` 以 `n_full = N - N%32` 覆盖 32 列对齐区，使用 KC=64 和精确 1/2/3 行 tile `AccumulateF32TileNx32Avx2<Rows, 2>`。每个 K 步加载四个 8-wide B 向量并广播 A 行（Rows=3 按单向量更新累加器，避免 12 个累加器与临时向量溢出）；`kb==0` 覆盖写输出，后续 panel 在 store 时累加。余下不足 32 列由 `RunNContigRemainderAvx2` 在同一 K panel 循环内处理：若余量 >=16 先走独立的 16 列共享 Nx16 内核块，再对余下不足 16 列执行满宽/掩码 8 列尾块；`M=3` 时 16 列块使用 `AccumulateF32TileNx16Avx2<3>`，尾块使用 3 行 `AccumulateF32TileNx8Avx2<3>`。
- `kBlockedPanel`（`M>=4`、`N>=16`）由 `RunF32MacroPanelDriverAvx2` 按 `Nc=128 → Kc=128 → Mc=96 → Nr=16 → Mr=6/4/3/2/1` 覆盖 `n_full = N - N%16`。`ShouldPackB` 在 `M>=8, K>=2048, N>=3072` 且 B 行距至少为 `N` 个元素并为 1 KiB 的倍数时选择 `kPackNContigMacroConfig`，将 B 宏面板写入 64 KiB 栈缓冲供全部行宏块复用。其余形状选择 `kRawNContigMacroConfig`。`RunNContigRemainderAvx2` 覆盖不足 16 列的尾列。
- 16 列主体通过 `AccumulateF32PanelNx16Avx2<2, 2>` 调用共享的 `AccumulateF32TileNx16Avx2`。微核按原行距或打包步长读取 B，每个 K 步加载两组 8 列向量并广播 A。6/4/3 行使用 K 展开 2，2/1 行使用 K 展开 4。首个 K 面板覆盖写输出，后续面板在写回时加到已有输出部分和上。
- 不足 16 列的 N 尾由 `RunNContigRemainderAvx2` 调用独立的 8 列 `AccumulateF32TileNx8Avx2`：按 8 列分块；每行在 K 方向按奇偶 K 步维护两条独立累加链，`KUnroll=4` 主循环依次推进偶数、奇数、偶数、奇数步，余数步沿用奇偶链，写回前先合并两条链；8～15 列时在 K 循环外分派到 `Masked=false` 的满宽版本，首个 8 列块用 `_mm256_loadu_ps` / `_mm256_storeu_ps`，剩余 1..7 列仍走对应列 mask 的 `maskload` / `maskstore`；1～7 列直接走 masked 尾块。尾块同样按 6/4/3/2/1 行贪心与 K panel 累加，不使用 scalar、B panel 或额外栈 scratch。
- 不满足 `CanUseF32NContigAvx2`，或 `b_k_stride`/`b_n_stride` 都不连续时，回退到 scalar；scalar 再按自己的布局规则决定是否委托 reference。原门槛来自小 M 的 prepared Linear 对照。高 M 且窄 N 满足新增规则时，现有 `kMaskedTailOnly` 覆盖全部列。

**N 连续五层循环（`kBlockedPanel`）**

`RunF32MacroPanelDriverAvx2` 的两个 N 连续实例采用以下循环嵌套。

```text
Nc：nb，步长 NC=128                   第 1 层（最外）
 └─ Kc：kb，步长 KC=128                第 2 层
      └─ Mc：mb，步长 MC=96            第 3 层
           └─ Nr：col_offset，步长 NR=16      第 4 层
                └─ Mr：row，6/4/3/2/1 行块           第 5 层
                     └─ 微内核内部 K 循环：C 累加器驻留 YMM
```

设计目标是让 C、A、B 各自获得合适的复用窗口，而不是让任意一块工作集持续膨胀。这里的“驻留缓存”是设计意图，不是对所有 M/N/K 和所有微架构都绝对成立。

- **`Nc`（`nb`，128 列）**：对固定的 N 列宏块先完成全部 K 面板，再推进到下一个宏块。因为 K 被切成面板，C 在 `kb == 0` 覆盖写、后续面板通过 `accumulate` 读改写累加；跨 K 面板重访的 C 工作集是 `M × NC`。当前 WSL2 测试机每核实测为 L1d 48 KiB、L2 3 MiB、共享 L3 24 MiB；例如 `M=512` 时 C 宏块为 256 KiB，`M=4096` 时为 2 MiB，可放在 3 MiB L2。`Mc` 在 `Kc` 内部，不能限制这个跨 K 的工作集；M 很大时 `M × NC` 仍可能超过 L2。`Nc` 外置的代价是 A 按 `N/NC` 次重访，用于换取避免整个 `M × N` C 矩阵在每个 K 面板反复读写。
- **`Kc`（`kb`，128 深度）**：控制 B 面板深度、A 切片深度和 C 的读改写次数。逻辑 B 面板为 `NC × KC × 4 = 64 KiB`，开启临时打包时正好对应 64 KiB 栈缓冲 `packed_b`；A 切片为 `MC × KC × 4 = 48 KiB`。`KC` 过大（例如 512）会把 A 切片推进到约 192 KiB，`KC` 过小则会增加 C 读改写遍数和微核调用次数；`KC=128` 是当前实测保留的折中值。
- **`Mc`（`mb`，96 行）**在 `Kc` 内部、`Nr` 外部切行块，把跨 `Nr` 复用的 A 工作集控制在 `MC × KC = 48 KiB`，同时让固定 `(Nc, Kc)` 的 B 面板被多个行宏块重复读取。`MC=96` 是 `MR=6` 的倍数，4/3/2/1 行尾出现在最后一个不足 96 行的块。打包实例在每个 `(Nc, Kc)` 进入 `Mc` 前调用一次 `PackBPanelAvx2`，打包成本由全部 M 行摊薄。
- **`Nr`（`col_offset`，16 列）**在固定 `mc` 行段内以 16 列为步长遍历，满宏块有 8 个列块。同一个 `mc × kc` A 切片会被多个 `Nr` 列块重复读取。48 KiB 已等于整个 L1d 容量，加上 B 和 C 后，A 的跨 `Nr` 复用主要依靠 L2。固定一个 16 列块时，内层连续执行最多 `96/6 = 16` 个 6 行微核。该 B 块大小为 `128 × 16 × 4 = 8 KiB`，可在 L1 中复用，也可能随 A 的访问被挤出。若交换 `Mc` 与 `Nr`，跨列块复用的 A 工作集会扩大到整个 `M × KC`，更难留在缓存中。
- **`Mr`（`row`，6/4/3/2/1 行块）**由 `AccumulateF32PanelNx16Avx2` 分解当前行段。6×16 微核使用 `6 × 2 = 12` 个 YMM 累加器、两个 B 向量和一个 A 广播寄存器，共约 15 个 YMM。C 的累加器留在寄存器中直至 `kc` 循环完成。4/3/2/1 行实例覆盖 M 尾块，首个 K 面板覆盖写，后续面板读改写累加。

`M<=3` 的 `kTinyM` 同样使用 `KC=64`，`K>64` 时也会通过 `accumulate` 对 C 做跨 K 面板读改写，并不是“不需要跨 K 面板累加 C”。它不套 `Nc/Mc` 的原因是：`M<=3` 时 B 的复用次数最多只有 3 次，`M × N` 输出条带很小，C 跨 K 面板重访代价低；K 外层让每个 64-K 的 A 片段在所有 N 块之间保持热缓存，同时让 B 顺序流过。历史 A/B 中 `M=512` 形状五层路径有约 20% 收益，而 `M=16` 全局强开五层曾出现约 61% 回退；临时 B 打包也只在 `M>=8, K>=2048, N>=3072` 等大 K、大 N 且行距满足条件时开启。

**章节来源**
- [gemm_a32_b32_policy.h:19-175](../../../../src/backend/cpu/kernels/gemm/gemm_a32_b32_policy.h#L19-L175)
- [gemm_avx2_internal.h:642-824](../../../../src/backend/cpu/kernels/gemm/gemm_avx2_internal.h#L642-L824)
- [gemm_avx2_internal.h:467-971](../../../../src/backend/cpu/kernels/gemm/gemm_avx2_internal.h#L467-L971)
- [共享五层驱动](../../../../src/backend/cpu/kernels/gemm/gemm_a32_b32_avx2.cpp#L179-L223)
- [N 连续余列和分派](../../../../src/backend/cpu/kernels/gemm/gemm_a32_b32_avx2.cpp#L519-L607)
- [linear_entry.cpp:24-51](../../../../src/backend/cpu/kernels/linear/linear_entry.cpp#L24-L51)

### F32 packed-B

packed artifact 的物理轴顺序是 `[K-panel][N-block][K-row][N-lane]`，形状为 `[ceil(K/512), ceil(N/16), 512, 16]`。N lane 连续；超出逻辑 K/N 的槽位填 `+0.0F`；每个 panel block 64 字节对齐。

三个 packed-B 入口共用 `RunPackedBChecked`。入口先校验一次 artifact，再按 `PlanPackedB` 选择已校验的 scan、blocked 或 reference。K 为零及非单位输出 N stride 走 reference。校验函数 `ValidatePackedBArgs` 为 ISA 中立共享实现，checked 入口与 `RunGemmA32B32PackedBReference` 使用同一份规则。

`RunPackedBScanValidated`：

- 处理可沿 N 向量化、但形状、输入 stride 或切片起点属于 scan 的调用。显式 scan 入口也使用此 driver。
- 每行先处理直到下一处 16 列对齐前的有效列，再处理完整 16 列块，最后处理尾部。
- 前导/尾部列不是完整的 16 lane 块，走逐元素 `double` 路径；完整块才用 AVX2。
- 完整 16 列块用两个 YMM 累加器沿 K 面板推进。

`RunPackedBBlockedValidated`：

- `PlanPackedB` 在 `M>=9`、`N>=16`、`a_k_stride==1`、`c_n_stride==1` 且 `weight_n_offset%16==0` 时选择 blocked。
- `m_full = m - m%2`，`n_full = n - n%16`；首个 K panel 覆盖写核心，后续 panel 累加。
- 循环顺序是 `kb → mb(48 行) → nb(16 列)`：A 面板 48×512（96 KiB）每个 `(kb, mb)` 打包一次，然后在 `nb` 方向复用；B 直接读 artifact。
- 行循环使用共享 6/4/2 行块（6 行 K2，4/2 行 K4）。N 尾和 M 尾直接调用已校验的 scan，子切片继承父调用的 artifact。
- 与 F32 direct-A 相反：direct-A 让 B panel 跨全部 M 复用，packed-B 让 A panel 跨全部 N 复用，因为 B 已经是不可变 artifact，重复读它比重复打包 A 便宜。

packed-B 目前是 candidate。CPU-03 的全局 promotion 被拒绝：compute-only Prefill 的局部收益不能抵消 Decode 回退、准备期打包成本和常驻内存放大。

**章节来源**
- [cpu_packed_weight_layout.h:26-55](../../../../include/aethermind/backend/cpu/cpu_packed_weight_layout.h#L26-L55)
- [gemm_a32_b32_packed_b_avx2.cpp:60-196](../../../../src/backend/cpu/kernels/gemm/gemm_a32_b32_packed_b_avx2.cpp#L60-L196)
- [gemm_a32_b32_packed_b_avx2.cpp:200-242](../../../../src/backend/cpu/kernels/gemm/gemm_a32_b32_packed_b_avx2.cpp#L200-L242)
- [cpu-gemm-packed-weight.md](../../../operators/gemm/cpu-gemm-packed-weight.md)

### F32 × B16（A32×BF16/F16）

B16 操作数通过 byte 指针读取，按 dtype widening 到 F32：

- BF16：`_mm256_cvtepu16_epi32` 后左移 16 位，保留 BF16 subnormal 的位模式。
- F16：`_mm256_cvtph_ps`，需要 F16C。

**小 M（`M<=8`）direct 路径**：

- 2 行 direct：2 行共享 4 列权重；2 × 4 = 8 个 sum，另用 1 条 magnitude chain 合并两行的最大幅值。
- 单行 direct：4 列各自一个累加器，共 4 个 sum；另用 4 条独立 magnitude chain 记录每列最大幅值，避免一条串行 max 链。
- K 每步 8 个元素；尾部标量读取并继续累积。
- 每个 4 列 tile 结束后用 `GemmReductionMagnitudeIsSafe(max_input, max_weight, k)` 检查；不安全或结果非有限时返回 false，由上层调用 reference 全量重算。

**blocked 路径（`M>8`）**：

- `m_full` 取偶数，`n_full` 取 16 的倍数；先清零核心。
- `reuse_b = m_full > 48 && k >= 512`：长 Prefill 直接读 A，每个 B panel 服务最多 252 行；252 是 512 KiB A 足迹上限内最大的 6 的倍数。
- 否则打包 A（48 × 512，96 KiB），降低短 K/窄 K 的 C 工作集。
- 每个 `(kb, mb, nb)` 都重新打包 B panel 并做幅值门；完整核心计算后扫描所有输出是否有限。
- N 尾和 M 尾用 direct 路径覆盖写。
- 任意 gate 失败 → 返回 false → full reference。原因是已经写出的部分结果必须由一次完整覆盖重算替换。

B16 blocked 的 6/4/2 主循环调用共享模板 `AccumulateF32TileNx16Avx2<6/4/2>`（6 行 K 展开 2，4/2 行默认 K 展开 4）；与 F32 6 行的 `<6, 1>` 同属一个模板，只是编译期展开参数不同。

栈预算：direct-A 只需 32 KiB B panel；packed-A 需要 96 KiB A + 32 KiB B = 128 KiB。

**章节来源**
- [gemm_b16_avx2_internal.h:20-55](../../../../src/backend/cpu/kernels/gemm/gemm_b16_avx2_internal.h#L20-L55)
- [gemm_a32_b16_avx2_internal.h:23-138](../../../../src/backend/cpu/kernels/gemm/gemm_a32_b16_avx2_internal.h#L23-L138)
- [gemm_a32_b16_avx2_internal.h:140-269](../../../../src/backend/cpu/kernels/gemm/gemm_a32_b16_avx2_internal.h#L140-L269)

### 同型 A16/B16

reference 逐元素 byte-safe widening，按升序 K 做 F32 独立乘加；零 K 按输出 dtype 写正零（16-bit 位零或 F32 `+0.0F`）。

AVX2 driver：

- 若 `a_k_stride != 1`、`b_k_stride != 1` 或任一维为 0，直接委托 A16 reference。
- `M<=8`、`K<8`、`N<16` 或 `c_n_stride != 1` 时，按输出元素逐个调用 8-lane widening 点积。
- 否则进入 blocked：`MB=48`、`NC=128`、`KC=512`。
- 对每个 `(mb, nb)` 输出块，先把 `48 × 128` FP32 sums 清零；然后在 K 面板循环里打包 A（48×512，96 KiB）、打包 B（512×16，32 KiB，N 尾补零）、做幅值门，并用 6/4/2 tile 累加到 sums。
- 全部 K 面板结束后才把 sums 一次性舍入到输出 dtype。这是与其它路径最关键的差异：A16 不允许每个 K 面板都读写输出，否则 16-bit 舍入会累积。
- 行数向上补齐到偶数，列数向上补齐到 16；`PackActivationRows` 把补齐行清零。
- A 按每个 N 块重新打包，B 按每个 M 块重新打包；这是用重复打包换取 24 KiB sums 驻留和单次舍入。
- 非有限结果或幅值门失败 → reference 全量重算。

A16 blocked 同样使用共享模板（6 行 K2，4/2 行默认 K4）；48×128 sums 跨 K 面板保留，与 F32 6 行 `<6, 1>` 的逐 K 推进不同。

AVX-512：

- BF16：`_mm512_dpbf16_ps` 每次处理 32 个 BF16 元素（16 对）；调用前对每个输出行/列做 `IsBf16NativeDotProductSafe` 扫描，失败则整体 reference。
- FP16：`_mm512_cvtph_ps` widening 后 F32 FMA，每次 16 个元素；FP16 乘积在 F32 中精确，因此不需要 BF16 的指数门。
- 两者都是逐输出点积，不做 panel blocking；priority 30，只有 effective feature set 同时包含 AVX-512F 与对应扩展时才参与选择。

**章节来源**
- [gemm_a16_b16_reference.cpp:42-96](../../../../src/backend/cpu/kernels/gemm/gemm_a16_b16_reference.cpp#L42-L96)
- [gemm_a16_b16_avx2.cpp:17-151](../../../../src/backend/cpu/kernels/gemm/gemm_a16_b16_avx2.cpp#L17-L151)
- [gemm_a16_b16_avx512bf16.cpp:17-78](../../../../src/backend/cpu/kernels/gemm/gemm_a16_b16_avx512bf16.cpp#L17-L78)
- [gemm_a16_b16_avx512fp16.cpp:18-73](../../../../src/backend/cpu/kernels/gemm/gemm_a16_b16_avx512fp16.cpp#L18-L73)

## 优化手段与取舍

### 总表

| # | 优化 | 机制 | 适用场景 | 已测收益 | Trade-off | 状态 |
|---|---|---|---|---|---|---|
| 1 | 6×16 微内核（统一模板 `<Rows, KUnroll>`） | F32 6 行实例化 `<6, 1>` 逐 K 推进；B16/A16/packed-B 的 6 行使用 `<6, 2>`，F32 4/2/1 尾及上述路径 4/2 行使用默认 K4 | F32 Prefill；B16/A16 blocked | F32 长 Prefill prepared Linear M=128/4096/4096 47.702→41.613 ms；B16/A16 以正确性门禁为主 | 12 acc + 2 B + 1 A = 15 YMM；Rows=6 的 K4 会超出 16 YMM 预算而 spill，契约限制为 KUnroll≤2 | 生产 |
| 2 | 4×16 / 2×16 变体 + 6/4/2 贪心 | 同一 panel 流覆盖偶数行 | M 尾、M=16/48/64/128 | M=16 1.01×、M=64 1.04×，8 个 Prefill 形状 ≥1.00× | 多两个模板实例，代码体积增加；仅尾部受益 | 生产 |
| 3 | 奇数尾行并入 blocked + N 尾直连微核 | 整 16 列进入 6×16，blocked 覆盖全部 M 行；奇数 M 最后一行用 1×16 core；N 尾最多 15 列走直连微核 | 任意 M/N | 消除越界写；避免为最后一行重新读完整 RHS | 所有奇数 M 都经过 1×16 core | 生产 |
| 4 | direct-A blocked | A 不打包，`broadcast_ss` 直接读行；F32 6 行使用 direct K1 | F32 Prefill | 省一次 A 打包遍历；不需要 A panel（对比 DupA 的 384 KiB） | 每个 K 每行一条 broadcast，占用 shuffle 端口；A 行按 N 块重复读 | 生产 |
| 5 | B panel k-major 打包 | 8×8 寄存器转置，`[kc][16]` 连续 N lane | 所有 blocked | B 加载变成两条连续 32B load | 每个 `(kb,nb)` 一次完整 B 遍历；32 KiB 栈 | 生产 |
| 6 | 8 行一组打包 | 限制同时活跃的源 cache line | 2 的幂 row stride | 降低同一 L1 set 冲突 | 组内仍有 8 行流式读取；组间不能复用 | 生产 |
| 7 | 3×4 直连微核 + 2/1 行余数 + K 连续 16 列复用 | 3 行共享权重流；`3<=M<=9,K>=128,N>16` 时每组 16 列权重服务全部 3/2/1 行块；M 按 3 行分块，2/1 行余数走专用 kernel | Decode / `M<=9` | desktop-qhihogq 生产路径 A/B：M=4..8 小形状与 M=7/8 大形状配对中位改善或持平，见机器记录 | 16 列路径只适用于 K 连续；短 K/窄 N 仍走 full-N 直连 | 生产 |
| 8 | N 余数 2/1 列直连 kernel | 1/2 列余数模板 kernel 覆盖 N 尾 | N 尾 | 取代逐列单目标点积回退 | 低寄存器占用，不做独立打包 | 生产 |
| 9 | scalar 4 列 K-contiguous | 4 列权重行指针复用，K 展开 2 | M=1/2、N 尾、panel 不适用 | M=1 6.78 GF（约 AVX2 的 56%） | 标量乘加，无 FMA；每块 4 个 `shufps`；ILP 有限 | 生产 |
| 10 | scalar 32×128 转置 panel | 一次转置，全部 M 行复用 | `M>=3,N>=32,K>=32` | M=4/8/16 分别 1.62×/2.31×/2.76× | 16 KiB 栈；一次额外 B 遍历；M=2 反而更慢 | 生产 |
| 11 | scalar N-contiguous NC=128/KC=128 | 相邻 N tile 在 K 推进前复用 B 页 | B 的 N 连续 | M=1/4/8/16 约 6.8/11.0/11.4/18.4 GF | 4×128 sums = 2 KiB；大 stride 不能走 tiny 路径 | 生产 |
| 12 | packed-B artifact | 准备期固化 k-major panel | 大 N/K、重复调用 | 对 reference 大幅领先，cold packing 66.8 ms/64 MiB | Decode 回退、常驻内存、K=768 放大 1.33×；未通过全局 promotion | candidate |
| 13 | B16 widening + 幅值分链 | F16C / 整数移位；单行多链 max | A32×B16 | 正确性门禁通过；未单独采集 6×16 前后对照 | 幅值扫描增加工作；不安全域全量回退 | 生产 |
| 14 | B16 direct-A 252 / packed-A 48 | 长 Prefill 复用 B panel，短 K 缩小 C 工作集 | B16 Prefill | 机器记录中的 direct-A 相对 panel 版本为方向性收益 | 252×512×4B = 504 KiB A 足迹；packed-A 占 128 KiB 栈 | 生产 |
| 15 | A16 48×128 FP32 输出块 | sums 跨 K 面板保留，最后一次性舍入 | 同型 A16 Prefill | 逻辑上避免每面板舍入误差累积 | 152 KiB 栈；A/B 按输出块重复打包 | 生产 |
| 16 | AVX-512 原生 A16 点积 | `VDPBF16PS` / FP16 widening FMA | 支持 AVX-512 的同型 A16 | 未在本机采集（285H 无 AVX-512） | 逐输出点积，无 panel 复用；BF16 安全扫描可能成为主成本 | 条件启用 |
| 17 | binding 期冻结 driver | cold path 选 scalar / AVX2 K 连续 / AVX2 N 连续 / reference | 所有 Linear | 热路径无 registry 查找、无 shape 分类 | 不在运行期 autotune；分类规则是静态的 | 生产 |
| 18 | 统一数值门 + reference fallback | 幅值、非有限、BF16 域检查 | B16/A16/AVX-512 | 保持 IEEE 语义与异常传播 | 失败时全量重算，最坏情况做两次工作 | 生产 |
| 19 | 固定栈 scratch + 零堆 | 编译期常量 panel | 所有路径 | 热路径无 malloc；容量可预测 | 大模型线程栈需 ≥152 KiB；不能按 shape 动态扩展 | 生产 |
| 20 | A 广播面板（DupA） | 每个 A 标量复制 8 份 | F32 Prefill | 相对 6×16 慢 5.5%–31.5% | 384 KiB A + 128 KiB B 栈；A 打包放大 8× | 否决 |
| 21 | 8/16 列窄 panel | 缩小 scalar 转置 panel | M=1/2 | M=1 −44.7%/−51.9%；M=2 −38.7%/−46.2% | 转置是完整 B 遍历，M 太小无法摊薄 | 否决 |
| 22 | 全局 `-fno-tree-slp-vectorize` | 禁止 SLP 生成 shuffle 网络 | scalar TU | K-contiguous +13%–16% | N-contiguous M=8 −18.6%，全局 flag 不可接受 | 否决 |
| 23 | 旧小 M 路径 K-panel 分块 | 在小 M 直连路径内切 K 面板 | `M<=8` | 无稳定收益 | 面板级归约/累加器重建成本大于缓存收益 | 已移除 |
| 24 | B-panel 全局 promotion | 用 packed-B 替代 identity | 全模型 | Prefill 局部收益 | Decode 回退与准备成本未通过门禁 | 拒绝 |
| 25 | F32 N 连续 direct AVX2 | RHS `[K,N]` 行主序；`kBlockedPanel` 16 列 × 6/4/2/1 行，6/4 行 K2、2/1 行 K4，KC=128；N 尾 8 列 masked | `M>=4,N>=16` 且满足 `CanUseF32NContigAvx2` | 历史 prepared Linear N 连续 A/B：M=6/7/16/64 的代表形状快约 9%–27%；N 尾 masked 8 列在 N%16!=0 代表形状快约 10%–41%，大 N 尾列约 −1%～−2% | 仅 N 连续；每 K panel 读改写 C；尾块独立 kb 循环；若干行组合 K4 会引入累加器溢写与步长相关回退 | 生产 |
| 26 | 奇数尾行并入 blocked | blocked 覆盖全部 M 行，奇数 M 最后一行用 1×16 core；已删除 `K/N` 阈值与 `m_full` 字段 | 任意奇数 M（`M>=10` 进入 packed） | 奇数 M 基准：11×4096×4096 快 10%–15%，11×1024×4096 快约 11%；仅 K/N 均 ≤512 的小形状 no-fold 略快 4%–6%（绝对差数微秒） | 小形状不再单独分支 | 生产 |
| 27 | F32 N 连续 plan 与小 M 策略 | `PlanF32NContigAvx2` 选择 `kTinyM`（32 列、精确 1/2/3 行、KC=64）、`kBlockedPanel` 或 `kMaskedTailOnly`；选核谓词收紧到 `K>=8`、`M=1?N>=64:N>=8` | `b_n_stride==1` 的 F32 N 连续形状 | 本机 prepared Linear 大形状：M=1 −42%/-44%、M=2 −33%/-36%、M=3 −67%/-70%（K=N=4096）；M=3 K512/N512 −61%，M=2 512/N79 −48%；多行/窄 N 形状 M=3 129/31 −19%、M=3 65/15 −35%、M=4 33/15 −66%、M=4 64/65 −60%；`kTinyM` 1/2/3 行 tile 全热循环 0 YMM 栈访问 | 小 M 策略每 KC=64 panel 读改写 C；余下 <32 列需独立 16 列块 + masked 尾块；blocked 控制大形状在 WSL2 噪声内（A/A 可达 30%+），仍需裸机复核 | 生产 |

表内 F32 的 11-26 数字来自 prepared Linear 对照，不是 direct microbench；11-24 的旧 M sweep 数字只作历史基线。

### 指令级并行与寄存器分块

GEMM 的吞吐首先取决于“同时有多少条独立 FMA 链”。AVX2 只有 16 个 YMM，因此 tile 形状不是越大越好：

- 3×4 直连主微核：12 条链，K 展开 8；每条链在每个 K 步只做一次 FMA，12 个累加器打满两个 FMA 端口。
- 2×4 余数 kernel：8 条链，K 展开 8；1×4 余数 kernel：4 个输出各两条 8 宽 K 累加链，K 展开 16。
- 6×16：Rows=6/4/3 单组为 12/8/6 条链；F32 6 行使用 `AccumulateF32TileNx16Avx2<6, 1>` 逐 K 推进（K 展开 1），B16/A16/packed-B 的 6 行使用 `<6, 2>`，F32 的 4/3/2/1 行尾使用默认 K4；Rows=6 契约限制 KUnroll≤2（K4 超出 16 YMM 预算并 spill）。Rows=1 按模 4 使用四组交错链（8 个累加器），Rows=2 使用偶奇两组链（8 个累加器），均要求 KUnroll=4 并在写回前合并；每个 K 步每行 2 条 FMA，6 行共 12 条。
- 4×16 / 2×16：8 / 4 条链，只用于 M 尾；用同一份 B panel，不再单独打包。
- F32 直连 N 余数：1/2 列模板 kernel，按 Rows 复用 A/B 向量，不再使用单目标点积回退。
- scalar 4 列：`Rows × 4` 个标量链，K 展开 2；编译器可以把它 SLP 成 128-bit 向量，但不会生成 256-bit FMA。

6 行而不是 8 行的原因：8 行需要 16 个累加器，加上 2 个 B 向量和 1 个 A 广播就是 19 个 YMM，必然 spill。6 行用 15 个 YMM，留 1 个给循环/地址计算。若未来有 32 个向量寄存器的 AVX-512F，8×32 或 12×16 才有意义。

**章节来源**
- [gemm_avx2_internal.h:642-824](../../../../src/backend/cpu/kernels/gemm/gemm_avx2_internal.h#L642-L824)
- [gemm_a32_b32_avx2.cpp:179-583](../../../../src/backend/cpu/kernels/gemm/gemm_a32_b32_avx2.cpp#L179-L583)
- [gemm_a32_b32_avx2.cpp:44-309](../../../../src/backend/cpu/kernels/gemm/gemm_a32_b32_avx2.cpp#L44-L309)

### 分块与缓存

| 参数 | 值 | 作用 | 代价 |
|---|---:|---|---|
| `kGemmAvx2PanelKC` | 512 | K panel 深度；B panel 32 KiB | 每个 K panel 一次输出读改写 |
| `kGemmAvx2NR` | 16 | 微内核 N 宽；两个 8 宽向量 | N 尾最多 15 列走 8 列 masked 尾块 |
| `kGemmAvx2MR6` | 6 | 满 tile 行数 | 需要 4/2 尾变体 |
| `kGemmAvx2MB` | 48 | B16 packed-A / A16 的 M block；packed-B 另有同值 `kPackedBMB` | B 按 M block 重复读 |
| B16 direct rows | 252 | 长 Prefill 的 B 复用范围 | 每 K panel 最多 504 KiB A 足迹 |
| A16 NC | 128 | 48×128 FP32 sums 块 | A/B 按输出块重复打包 |
| scalar panel | 32×128 | 16 KiB 转置 panel | 一次额外 B 遍历 |
| scalar NC/KC | 128/128 | N-contiguous 的 B 页复用 | 4×128 sums = 2 KiB |
| `kGemmAvx2NContigKC` | 128 | N 连续 blocked/masked 的 K panel | 每 panel 读改写 C；N 尾 masked AVX2 |
| `kNContigTinyMKC` | 64 | N 连续小 M 策略的 K panel（文件内常量） | 每 KC=64 panel 读改写 C；32 列 B 面板 8 KiB |
| `kF32Avx2TinyMNBlock` | 32 | 小 M 策略的 N block 与 `n_full` 对齐 | 余下 <32 列走 16 列块 + masked 尾块 |
| `kF32Avx2TinyMaxM` | 3 | `kTinyM` 覆盖的最大 M（精确 1/2/3 行） | M>=4 走 `kBlockedPanel` |
| F32 N 连续选核谓词 | `K>=8`、单行 `N>=64`、一般多行 `N>=8`，另有[高 M 窄列规则](../../../operators/gemm/cpu-gemm-optimization.md#fp32-avx2-n-连续高-m-窄列分派) | `CanUseF32NContigAvx2` | 不满足时回退 scalar |
| `kGemmAvx2NR` | 16 | 微内核 N 宽；两个 8 宽向量 | N 尾最多 15 列走 8 列 masked 尾块 |
| K 连续 16 列组 | 16 | `3<=M<=9` 的权重复用宽度 | 短 K/窄 N 不走；组循环增加调用开销 |

KC=512 是 blocked layout 常量，不是跨平台最优值。把 KC 减半会让 panel 从 32 KiB 降到 16 KiB，但 K panel 数翻倍，输出读改写次数和微内核调用次数也翻倍；KC=256 尚未在本机做正式对照，因此文档不宣称 KC=512 最优。F32 N 连续路径使用独立的 KC=128，不共享该布局常量。

**章节来源**
- [gemm_avx2_internal.h:23-29](../../../../src/backend/cpu/kernels/gemm/gemm_avx2_internal.h#L23-L29)
- [gemm_a32_b16_avx2_internal.h:140-160](../../../../src/backend/cpu/kernels/gemm/gemm_a32_b16_avx2_internal.h#L140-L160)
- [cpu-gemm-packed-weight.md](../../../operators/gemm/cpu-gemm-packed-weight.md)

### 数据重排

B panel 的转置不是“为了好看”，而是把 N 方向变成连续 16 lane，使微内核每个 K 步只需两条连续 32B load。`TransposeGemmBBlock8x8Avx2` 用 8 条 `unpack`、8 条 `shuffle`、8 条 `permute2f128` 把 8 行 × 8 K 的源块变成 8 个 K 行 × 8 N lane，再顺序写出。

打包按 8 个权重行一组，而不是一次 16 行：当权重 row stride 是 2 的幂时，16 行容易映射到相同的 L1 set；8 行一组可以降低同时活跃的源 line 数。K 尾部不足 8 时走标量，仍然写满 `[kc][16]` 的有效区域。

scalar 的 32×128 panel 是同一思想的标量版本：把 32 个输出列转成连续行，使内层列循环可以 SLP 成 128-bit 乘加。16 列 panel 曾实测触发更慢的 shuffle-heavy lowering，因此固定为 32 列。

**章节来源**
- [gemm_avx2_internal.h:32-127](../../../../src/backend/cpu/kernels/gemm/gemm_avx2_internal.h#L32-L127)
- [gemm_a32_b32_scalar.cpp:10-22](../../../../src/backend/cpu/kernels/gemm/gemm_a32_b32_scalar.cpp#L10-L22)

### 内存访问模式

| 访问 | 指令/模式 | 原因 | 代价 |
|---|---|---|---|
| A 行 | `_mm256_loadu_ps`（F32 K 连续直连 / B16 小 M）或 `broadcast_ss`（blocked） | A 的 row stride 可能不是 32B 对齐 | blocked 每 K 每行一次广播 |
| B panel | `_mm256_loadu_ps`，两条 32B load | panel N 连续；panel 仍保持 32B 对齐 | panel 本身需要一次打包遍历 |
| 输出 C | 首 panel `storeu` 覆盖；后续 panel `loadu` → add → `storeu` | 跨 K 面板保留 FP32 部分和 | C 的读改写流量随 K panel 数增加；首 panel 省一次读 |
| 权重流 | 顺序读取，M=1 时每个权重只读一次 | 充分利用硬件预取 | M=1 受 DRAM 带宽限制 |
| B16/A16 转换 | 打包时 widening，panel 内已是 F32 | 内层只做 FMA | 增加一次 widening/转置遍历 |
| packed-B | 直接顺序消费 artifact | 准备期已完成重排 | 常驻内存与准备延迟 |

当前没有使用 non-temporal store：输出可能是小张量、可能被后续层立即读取，且 alias 合同要求覆盖写语义；NT store 需要额外的可见性/顺序论证。也没有手工 prefetch：AVX2 只有 16 个 YMM，prefetch distance 尚未在目标机上测量，贸然加入会增加前端压力。

**章节来源**
- [gemm_avx2_internal.h:46-127](../../../../src/backend/cpu/kernels/gemm/gemm_avx2_internal.h#L46-L127)
- [gemm_a32_b32_avx2.cpp:179-583](../../../../src/backend/cpu/kernels/gemm/gemm_a32_b32_avx2.cpp#L179-L583)
- [cpu-gemm-optimization.md](../../../operators/gemm/cpu-gemm-optimization.md)

### 指令集利用与门控

| ISA | 使用位置 | 编译期门控 | 运行期门控 |
|---|---|---|---|
| AVX2 + FMA | 直连 3×4/2×4/1×4、K 连续 16 列复用、N 连续 direct、6×16 blocked、B16 blocked | `-mavx2 -mfma` 翻译单元；`GEMM_HAS_AVX2_FMA_KERNEL` | descriptor 要求 `kAvx2 + kFma` |
| F16C | F16 widening | `-mf16c`；`GEMM_HAS_A32_F16_AVX2_FMA_KERNEL` / `A16_HAS_AVX2_FMA_KERNEL` | descriptor 追加 `kF16c` |
| AVX-512 BF16 | 同型 BF16 原生点积 | `-mavx512f -mavx512bf16`；`A16_HAS_AVX512BF16_KERNEL` | descriptor 要求 `kAvx512F + kAvx512Bf16`，priority 30 |
| AVX-512 FP16 | 同型 FP16 widening + FMA | `-mavx512f -mavx512fp16`；`A16_HAS_AVX512FP16_KERNEL` | descriptor 要求 `kAvx512F + kAvx512Fp16`，priority 30 |

构建期检测的是“工具链能否生成该指令”，不是宿主 CPU 是否支持；运行期由 `CpuCapabilities` 的 effective feature set 决定 descriptor 是否参与选择。AVX-512F 的 32 个向量寄存器目前只用于 A16 原生点积，尚未用于 F32 blocked 的更大 tile。F32 N 连续 direct 只需要 AVX2+FMA，不要求 F16C。

**章节来源**
- [src/CMakeLists.txt:150-193](../../../../src/CMakeLists.txt#L150-L193)
- [gemm_internal.h:181-225](../../../../src/backend/cpu/kernels/gemm/gemm_internal.h#L181-L225)
- [linear_entry.cpp:1263-1458](../../../../src/backend/cpu/kernels/linear/linear_entry.cpp#L1263-L1458)

### 循环顺序与并行调度

当前产品边界是单请求、单线程，GEMM 内部不创建线程，也不使用 OpenMP。并行只发生在指令级（SIMD lane / FMA port）和数据复用层面。循环顺序就是“调度策略”：

| 路径 | 循环顺序 | 优先复用 | 代价 |
|---|---|---|---|
| F32 K 连续 16 列复用 | `col(16) → row(3/2/1) → col(4/2/1) → K` | 每组 16 个权重行跨全部 3/2/1 行块 | 无 B panel；短 K/窄 N 不走 |
| F32 N 连续 `kTinyM` | `kb(64) → col(32) → exact row(1/2/3) → K` | 同一 32 列权重在精确 M 行间复用 | 余下 <32 列走独立 16 列块 + masked 尾块；每 KC=64 panel 读改写 C |
| F32 N 连续 `kBlockedPanel` | `Nc(128) → Kc(128) → Mc(96) → Nr(16) → Mr(6/4/2/1) → K` | 在推进 N 宏块前完成同一 C 列块的全部 K 面板 | 每个 K 面板读改写 C，N 尾走独立 AVX2 驱动，性能对形状和步幅敏感 |
| F32 direct-A blocked | `nb(16) → kb → 6/4/3/2/1 行` | 16 列 B 行跨整个 K 顺序读取，C 的 M×16 切片跨 K panel 复用 | A 行按 N 块重复读 |
| F32 packed-B blocked | `kb → mb(48) → nb(16)` | A panel 跨全部 N | B artifact 按 M 块重复读 |
| B16 direct-A | `kb → mb(252) → nb` | B panel 跨 252 行 | A 足迹最多 504 KiB |
| B16 packed-A | `kb → mb(48) → nb` | B panel 跨 48 行 | A 打包 + C 工作集 |
| A16 blocked | `mb → nb → kb` | 48×128 sums 跨 K 常驻 | A/B 按输出块重复打包 |
| scalar panel | `col → kb → row` | 32 列 panel 跨全部 M | 一次 B 转置 |
| scalar N-contig | `kb → col → row → K` | 相邻 N 块复用 B 页 | 2 KiB sums |

未来引入 runtime-owned thread pool 时：Decode `M=1` 优先按 N 输出 tile 切分；Prefill 按 M/N 输出 tile 切分；默认不做 K-split，除非极端 skinny 形状的 reduction 成本有测量收益。一个 output tile 只由一个 worker 写，避免 false sharing；kernel 内不得创建线程或进入嵌套并行区。

**章节来源**
- [cpu-gemm-optimization.md](../../../operators/gemm/cpu-gemm-optimization.md)
- [gemm_a32_b32_avx2.cpp:179-583](../../../../src/backend/cpu/kernels/gemm/gemm_a32_b32_avx2.cpp#L179-L583)
- [gemm_a32_b32_avx2.cpp:585-607](../../../../src/backend/cpu/kernels/gemm/gemm_a32_b32_avx2.cpp#L585-L607)
- [gemm_a32_b32_packed_b_avx2.cpp:200-242](../../../../src/backend/cpu/kernels/gemm/gemm_a32_b32_packed_b_avx2.cpp#L200-L242)

### 尾部分解

GEMM 的性能回归通常发生在尾块，而不是主块：

- 奇数 M 的最后一行由 blocked 内的 6/4/3/2 贪心分解加 1×16 core 覆盖，不再保留 M 尾。
- `n_full = n - n%16` 保证 blocked 内核不会写越界；最多 15 列给 `RunKContigRawRowsAvx2`（4/2/1 列余数 kernel）。
- M=9 在 `K>=128,N>16` 时走 16 列分组直连微核，不进入 blocked；只有 `N==16`，或 `N>16 && K<128` 的 M=9 才按 8 行 blocked + 1 行尾处理；`M=9,N<16` 仍走 full-N 直连微核。
- 当 `N=17` 时，16 列走 blocked（M>8）或直连分组（M<=9），1 列走 2/1 列余数 kernel；此时尾列占比虽小，但仍会拉低总吞吐。
- F32 N 连续路径：`kBlockedPanel` 的 N 尾不足 16 列由独立函数中的 8 列 masked AVX2 尾块覆盖；`kTinyM` 的余列不足 32 列，先由独立的 16 列共享 Nx16 块覆盖前 16 列（若存在），余下不足 16 列再走 masked 尾块；`kMaskedTailOnly` 直接覆盖全部 N<16 列。它不使用 blocked 的 `n_full` 语义。
- A16 把行补齐到偶数、列补齐到 16，只对 scratch 的无效 lane 补零，写回限制在实际 shape。

**章节来源**
- [gemm_a32_b32_avx2.cpp:179-223](../../../../src/backend/cpu/kernels/gemm/gemm_a32_b32_avx2.cpp#L179-L223)
- [gemm_a32_b32_avx2.cpp:280-309](../../../../src/backend/cpu/kernels/gemm/gemm_a32_b32_avx2.cpp#L280-L309)
- [gemm_a32_b32_avx2.cpp:585-607](../../../../src/backend/cpu/kernels/gemm/gemm_a32_b32_avx2.cpp#L585-L607)
- [gemm_a16_b16_avx2.cpp:94-149](../../../../src/backend/cpu/kernels/gemm/gemm_a16_b16_avx2.cpp#L94-L149)

### 调度与绑定期特化

CPU 后端在 `PrepareKernel` 时只能看到 dtype、weight format、phase 和 CPU feature，看不到 concrete `M/N/K`。因此 GEMM 的选择分成两层：

- registry 层：按 dtype/format/ISA 选 descriptor；
- binding 层：`params_builder` 看到 concrete shape 后冻结 driver 与参数。

热路径 `Execute` 直接调用 `LinearA32W32PreparedArgs::driver`，不查 registry、不做 shape 分类、不分配内存。代价是不能在运行期 autotune；所有阈值都必须在 binding 或编译期确定。

**章节来源**
- [linear_entry.cpp:24-51](../../../../src/backend/cpu/kernels/linear/linear_entry.cpp#L24-L51)
- [cpu-gemm-optimization.md](../../../operators/gemm/cpu-gemm-optimization.md)

### 数值安全与回退

optimized 路径只在能证明数值语义不受损的域内运行：

- F32：没有幅值门，依赖 FP32 FMA 的正常溢出/NaN 语义。
- B16：先算 `max|A|` 与 `max|W|`，再用 `|A|·|W|·K <= FLT_MAX/2` 证明部分和不会溢出；结果非有限也回退。
- A16：每个 K panel 都做同样的幅值门；最后检查输出块是否有限。
- AVX-512 BF16：逐元素检查指数，排除非有限、subnormal 和接近 F32 上界的乘积；FP16 不需要，因为 FP16 乘积在 F32 中精确。
- 所有 fallback 都是“完整 reference 重算”，不是“只补尾块”。这要求 output 与 input/weight 可证明 disjoint，否则重算会破坏调用方数据。

**章节来源**
- [gemm_internal.h:105-143](../../../../src/backend/cpu/kernels/gemm/gemm_internal.h#L105-L143)
- [gemm_a16_b16_reference.cpp:8-40](../../../../src/backend/cpu/kernels/gemm/gemm_a16_b16_reference.cpp#L8-L40)

### 栈预算与零堆

| 路径 | scratch | 说明 |
|---|---:|---|
| F32 blocked | 32 KiB | B panel `[512][16]`；三层 K 连续 `kPackBMicroPanel` 使用 |
| F32 K 连续 splitNKBlocked 临时 B | 128 KiB | 宏面板 `[4][512][16]`；实际 `nc/16` 与 `kc` 紧凑排列 |
| F32 N 连续临时 B 打包 | 64 KiB | B panel `[8][128][16]`，实际 K 面板按有效深度紧凑排列 |
| F32 packed-B blocked | 96 KiB | A panel `[48][512]` |
| scalar K-contiguous panel | 16 KiB | `[128][32]`；`-fstack-usage` 实测 TU 栈帧 16,832 B |
| scalar N-contiguous | 2 KiB | `4 × 128` sums |
| B16 direct-A | 32 KiB | B panel |
| B16 packed-A | 128 KiB | A 96 KiB + B 32 KiB |
| A16 AVX2 blocked | 152 KiB | A 96 + B 32 + sums 24 |
| Tile6DupA candidate | 512 KiB | A 384 + B 128；已否决 |

这些缓冲都在栈上，容量由编译期常量决定。热路径没有 heap allocation，也没有 workspace 依赖。代价是线程栈必须足够大；在把 GEMM 放进自定义线程池前，必须先确认 worker 栈预算。

**章节来源**
- [gemm_a32_b32_avx2.cpp:179-583](../../../../src/backend/cpu/kernels/gemm/gemm_a32_b32_avx2.cpp#L179-L583)
- [gemm_a32_b32_packed_b_avx2.cpp:200-242](../../../../src/backend/cpu/kernels/gemm/gemm_a32_b32_packed_b_avx2.cpp#L200-L242)
- [gemm_a32_b16_avx2_internal.h:148-154](../../../../src/backend/cpu/kernels/gemm/gemm_a32_b16_avx2_internal.h#L148-L154)
- [gemm_a16_b16_avx2.cpp:84-90](../../../../src/backend/cpu/kernels/gemm/gemm_a16_b16_avx2.cpp#L84-L90)

### 被否决或被移除的优化

**A 广播面板（Tile6DupA）**（候选代码已删除，仅保留测量结论）：把 A 的每个标量复制 8 份，内层循环只做对齐 load + FMA，理论上消除 broadcast/shuffle 端口压力。实测 KC=256、MC=48、NC=128 下，A 面板 384 KiB、B 面板 128 KiB，M=16..2048 全部慢于 direct-A 6×16：

| M | DupA / 6×16 |
|---:|---:|
| 16 | 1.055 |
| 48 | 1.135 |
| 64 | 1.233 |
| 96 | 1.199 |
| 128 | 1.294 |
| 192 | 1.274 |
| 512 | 1.315 |
| 2048 | 1.122 |

原因是 8× A 放大和额外打包遍历的成本超过了消除 shuffle 的收益，且 A 面板增大了 L2 压力。

**窄 scalar panel（8/16 列）**：M=1/2 时转置是完整 B 遍历，无法摊薄。8 列 panel 让 M=1 慢 44.7%、M=2 慢 38.7%；16 列 panel 让 M=1 慢 51.9%、M=2 慢 46.2%。已完全回退。

**全局 `-fno-tree-slp-vectorize`**：scalar TU 的 SLP 会生成 4×4 transpose 网络（141 `shufps` + 102 `unpcklps`）。关闭 SLP 后 K-contiguous 提升 13%–16%，但 N-contiguous M=8 回退 18.6%，说明瓶颈因布局而异，不能用全局编译选项解决。

**小 M 直连 K-panel 分块**：在 `M<=8` 的小 M 直连路径内切 K 面板，曾被实现并测量；面板级归约和累加器重建成本超过缓存复用收益，已移除。注意这与 blocked 路径的 KC=512 不是同一件事。

**B-panel 全局 promotion**：CPU-03 已拒绝。compute-only Prefill 的局部收益不能抵消 Decode 回退、准备期打包和常驻内存放大；identity descriptor 保持默认，bpanel 保留 candidate 身份。

**旧 4×16 主内核**：6×16 晋升后，原 4×16 blocked 主循环 `RunBlockedGemmAvx2` 已删除；共享模板 `AccumulateF32TileNx16Avx2<Rows>` 的 4/2/1 行实例化仅作为 M 尾包装保留，F32 direct-A blocked 另用 3 行尾块。生产 FP32/B16/A16 三条 blocked 路径统一消费 6/4/2 tile；F32 使用 6/4/3/2 分解，6 行使用模板 `<6, 1>`；B16/A16（及 packed-B）的 6 行使用 `<6, 2>`，F32 4/3/2/1 尾使用默认 K4。

**章节来源**
- [cpu-gemm-optimization.md](../../../operators/gemm/cpu-gemm-optimization.md)

## 性能基准与验证结果

> 2026-11-24 的 M sweep、Tile6 等价性和 Linear prepared 表采集于旧 F32 AVX2 分派（M=9 进 blocked，尚无 16 列复用/N 连续 direct/奇数尾行并入）。2026-11-26 的 `8fddeb87` 改变了这些路径；下列旧表只作为该时点的历史基线，不能当作当前分派结论。11-26 的本机 prepared Linear 对照见 [54h5mmi-gemm.md 的对应小节](../../../operators/gemm/benchmarks/54h5mmi-gemm.md#fp32-avx2-权重复用与-n-连续路径)。

### 测量环境与方法

机器记录中的采集机为 Intel Core Ultra 9 285H（Arrow Lake-H，16 核，SMT off，AVX2+FMA+AVX-VNNI，无 AVX-512/AMX），WSL2，GCC 14.2.0，Release `-O3`。同机 `cpufp` FMA f32 实测上限为 123.74 GFLOP/s，STREAM 单线程 Triad 为 22.11 GB/s。

WSL2 下 `taskset` 只是咨询性绑定，且 CPU 频率会在持续负载下从约 2.92 GHz 爬升到约 3.3 GHz。因此：

- 同一实现的顺序 A/B 会伪造出“后跑者更快”；
- 必须使用 `--benchmark_enable_random_interleaving=true` 或独立进程交错；
- 候选 vs 基线优先引用交错结果；scalar 与 Linear 的顺序前后对照已明确标注为方向性证据，不作为 promotion 结论。

**章节来源**
- [54h5mmi-gemm.md](../../../operators/gemm/benchmarks/54h5mmi-gemm.md)
- [cpu-gemm-optimization.md](../../../operators/gemm/cpu-gemm-optimization.md)

### F32 AVX2 生产路径 M sweep（2026-11-24 旧分派，历史基线）

`N=K=4096`，单线程，median of 10。旧分派中 `M<=8` 来自一轮 M sweep，`M>=9` 来自交错 A/B 的 production 列；两组都在同一会话、同一构建配置下采集。

| M | 路径 | GFLOP/s | 相对 123.74 GF 上限 |
|---:|---|---:|---:|
| 1 | 旧 2×4 微核 | 12.1 | 9.8% |
| 2 | 旧 2×4 微核 | 23.8 | 19.2% |
| 4 | 旧 2 行微核 × 2 | 23.6 | 19.1% |
| 7 | 旧 3 个 2 行微核 + 1 行点积 | 20.7 | 16.7% |
| 8 | 旧 2 行微核 × 4 | 24.0 | 19.4% |
| 9 | 6+2 blocked + 1 行点积 | 30.3 | 24.5% |
| 16 | 6+6+4 | 57.8 | 46.7% |
| 48 | 8×6 | 87.3 | 70.6% |
| 64 | 10×6+4 | 91.4 | 73.8% |
| 96 | 16×6 | 96.6 | 78.1% |
| 128 | 21×6+2 | 98.0 | 79.2% |
| 192 | 32×6 | 99.8 | 80.7% |
| 512 | 85×6+2 | 97.3 | 78.6% |
| 2048 | 341×6+2 | 89.2 | 72.1% |

该表是旧分派快照：M=9 长形状的“6+2 blocked + 1 行点积”、M=4/8 的 full-N 旧 2 行微核都已不是当前路径；当前 M=3..9 在 K>=128/N>16 时走 16 列分组直连微核。表中 GF 只用于说明旧内核的上限，不应与 11-26 结果混用。

旧分派下的解读：

- `M=1` 主要受权重流带宽限制。每次调用读 64 MiB 权重，12.1 GF 对应约 2.8 ms，折算约 24 GB/s，已达到本机 STREAM Triad 22.1 GB/s 的量级；继续优化算力没有意义，应该减少权重字节或提高复用。
- `M=2` 在旧分派下走 full-N 2 行微核，当前走 full-N 3×4 直连微核；`M=3..8` 在 K>=128/N>16 时走 16 列分组直连，旧 23–24 GF 不再代表当前路径。
- `M=9` 旧 30.3 GF 来自 8+1 blocked；当时同形状走 16 列 2 行微核，现为 3×4 直连微核，旧解释失效。prepared Linear 的 M=9/4096/4096 从 9.621 ms 降到 6.889 ms，但那是不同 harness，不能直接替换本表 GF。
- `M=16..2048` 的旧 blocked 数值只作历史基线；F32 direct K1 后没有完整重做同一 M sweep，不能作为当前结论。

**章节来源**
- [benchmark_cpu_gemm_microkernel.cpp:160-245](../../../../tests/benchmark/cpu_kernels/benchmark_cpu_gemm_microkernel.cpp#L160-L245)
- [54h5mmi-gemm.md](../../../operators/gemm/benchmarks/54h5mmi-gemm.md)

### 2026-11-26 权重复用与 N 连续路径（prepared Linear）

`8fddeb87` 之后，生产路径增加了 K 连续 16 列复用、N 连续 direct 和宽投影奇数尾行并入。下表摘录同机 prepared Linear 的 AB/BA 交错结果（候选 vs 基线，ms；完整表、A/A 对照与原始证据见 operator 文档）：

| 权重布局 | M / K / N | 原实现 ms | 候选 ms |
|---|---|---:|---:|
| K 连续 plain | 4 / 4096 / 4096 | 5.705 | 3.854 |
| K 连续 plain | 8 / 4096 / 4096 | 11.623 | 5.876 |
| K 连续 plain | 9 / 4096 / 4096 | 9.621 | 6.889 |
| K 连续 plain | 13 / 4096 / 4096 | 11.425 | 9.100 |
| N 连续 plain | 8 / 512 / 512 | 0.10672 | 0.04369 |
| N 连续 plain | 9 / 512 / 513，K 行距 526 | 0.13997 | 0.06126 |

这些数字来自 prepared Linear、单线程、285H WSL2，不是 direct GEMM microbench；M=13 行还包含奇数尾行并入 blocked，N 连续行覆盖 direct AVX2。偶数大形状（如 M=64/4096/4096）的 A/A 波动较大，未列入本表结论；扩大适用范围前仍需裸机 AB/BA。

**章节来源**
- [54h5mmi-gemm.md:433-473](../../../operators/gemm/benchmarks/54h5mmi-gemm.md#fp32-avx2-权重复用与-n-连续路径)
- [gemm_a32_b32_avx2.cpp:613-636](../../../../src/backend/cpu/kernels/gemm/gemm_a32_b32_avx2.cpp#L613-L636)
- [linear_entry.cpp:24-51](../../../../src/backend/cpu/kernels/linear/linear_entry.cpp#L24-L51)

### scalar 优化前后

同一 `N=K=4096`、K-contiguous，before/after 为同一会话的两次采集（顺序执行，存在频率爬升，比值仅作方向性证据）。

| M | before GF | after GF | 倍数 | after / AVX2 |
|---:|---:|---:|---:|---:|
| 1 | 6.93 | 6.78 | 0.98× | 56.0% |
| 4 | 7.68 | 12.44 | 1.62× | 52.7% |
| 8 | 7.65 | 17.71 | 2.31× | 73.9% |
| 16 | 8.01 | 22.09 | 2.76× | 38.2% |

`M=16, K=512, N=512` 达到 23.50 GF。scalar 的收益来自 32×128 panel：一次转置让 32 个输出列在每一行内连续累加，编译器把列循环 SLP 成 128-bit 乘加；代价是 16 KiB 栈和一次额外 B 遍历。M=1/2 不适用 panel，所以仍停留在 4 列块，约 6.8 GF。

把 22.09 GF 折算到约 3.3 GHz，约为 6.7 FLOP/cycle，达到 128-bit 乘加端口（4 lane × 2 端口，8 FLOP/cycle）上限的约 84%。要进一步需要 FMA 或更宽的向量，这已属于 AVX2 路径。

**章节来源**
- [gemm_a32_b32_scalar.cpp:281-328](../../../../src/backend/cpu/kernels/gemm/gemm_a32_b32_scalar.cpp#L281-L328)
- [benchmark_cpu_gemm_microkernel.cpp:160-190](../../../../tests/benchmark/cpu_kernels/benchmark_cpu_gemm_microkernel.cpp#L160-L190)

### 生产入口与已移除 Tile6 钩子的历史交错等价性（仅仍走 blocked 的形状）

`RunGemmA32B32Avx2FmaTile6` 已随测量入口清理移除；下表为 2026-11-24 历史基线，不再由当前代码复现，删除影响见 [54h5mmi-gemm.md 的移除记录](../../../operators/gemm/benchmarks/54h5mmi-gemm.md#移除-fp32-avx2-的强制-tile6-测量入口)。

6×16 晋升后的等价性只对仍进入 blocked 的形状成立：`M>=10`，或 `M=9` 且 `N==16`，或 `M=9` 且 `K<128 && N>16`。M=9 的 `K>=128,N>16` 形状当时走 16 列 2 行微核，`N<16` 走 full-N 2 行微核，旧 Tile6 钩子仍走 blocked，两者不是同一内核。下表是 2026-11-24 旧分派对仍走 blocked 的形状的测量：

| shape | 旧 Tile6 / production |
|---|---:|
| M=9, K=32, N=33（短 K，仍 blocked） | 0.986 |
| M=15, K=33, N=31 | 0.988 |
| M=16, K=4096, N=4096 | 1.009 |
| M=48, K=4096, N=4096 | 1.002 |
| M=64, K=4096, N=4096 | 0.996 |
| M=96, K=4096, N=4096 | 1.004 |
| M=128, K=4096, N=4096 | 1.017 |
| M=192, K=4096, N=4096 | 0.994 |
| M=512, K=4096, N=4096 | 0.997 |
| M=2048, K=4096, N=4096 | 1.003 |

这些值只说明旧分派下仍走 blocked 的形状；旧 Tile6 钩子已移除，M=9 长形状的旧 2 行微核 vs 固定 blocked 对拍需要另行建立基准，不能引用本表。顺序 A/B 曾经显示的“12% 提升”主要是频率漂移，不能作为收益证据。

**章节来源**
- [gemm_a32_b32_avx2.cpp:179-223](../../../../src/backend/cpu/kernels/gemm/gemm_a32_b32_avx2.cpp#L179-L223)
- [gemm_a32_b32_avx2.cpp:280-309](../../../../src/backend/cpu/kernels/gemm/gemm_a32_b32_avx2.cpp#L280-L309)
- [54h5mmi-gemm.md:501-506](../../../operators/gemm/benchmarks/54h5mmi-gemm.md#移除-fp32-avx2-的强制-tile6-测量入口)

### Linear prepared 前后（2026-11-24 旧分派）

`BM_LinearPreparedHot`，同一构建配置，before/after 为顺序采集。该表早于 16 列复用，不能用于推断当前 F32 路径收益：

| shape | before | after | 倍数 |
|---|---:|---:|---:|
| M=1, K=4096, N=4096 | 2.736 ms | 2.768 ms | 0.99× |
| M=16, K=4096, N=4096 | 9.294 ms | 9.000 ms | 1.03× |
| M=64, K=4096, N=4096 | 24.514 ms | 22.615 ms | 1.08× |
| M=128, K=512, N=512 | 0.624 ms | 0.570 ms | 1.10× |
| M=512, K=512, N=512 | 2.458 ms | 2.236 ms | 1.10× |
| M=8, K=512, N=512 | 52.20 µs | 46.38 µs | 1.13× |

在旧分派中 `M=8` 不走 6×16，却显示 13% 提升，说明该轮顺序采集存在系统漂移；该结论只适用于旧分派。11-26 后 `M=8` 在 K>=128/N>16 时走 16 列复用，必须用新的 AB/BA 数据判断，不能再用这张表解释当前收益。

**章节来源**
- [linear_entry.cpp:1418-1458](../../../../src/backend/cpu/kernels/linear/linear_entry.cpp#L1418-L1458)
- [benchmark_cpu_linear.cpp:1-200](../../../../tests/benchmark/cpu_kernels/benchmark_cpu_linear.cpp#L1-L200)

### 测试与门禁

2026-11-28 在当前构建上重新运行（Release，`build-release/tests/unit/aethermind_unit_tests`）：

| 门禁 | 结果 |
|---|---|
| `--gtest_filter='*Gemm*'` | 167/167 |
| `--gtest_filter='*Gemm*:*Linear*'` | 672/672 |
| `--gtest_filter='*CpuLinearOptimized*'` | 269/269 |
| `--gtest_filter='*LinearA16Kernel*'` | 16/16 |
| `--gtest_filter='*GemmScalar*'` | 70/70 |
| `--gtest_filter='*PackedB*'` | 21/21 |
| ASan+UBSan `*CPUKernelGemmPackedB*:*CPUKernelGemmAvx2Blocked*:*LinearA16Kernel*` | 52/52 |
| Debug 全量可用单测（排除环境/资产门禁） | 5211/5211 |
| `tools/check_docs_links.py` | 164 文件，0 broken links |

覆盖重点：

- `test_cpu_gemm_avx2.cpp`（`CPUKernelGemmAvx2BlockedTest` / `CPUKernelGemmAvx2Blocked`）：参数化覆盖生产入口的 M=9..129、K/N 边界（含 K=511/512/513/1024/1025 与 N=129/264 等），NaN 预填输出覆盖，跨 K 面板抵消（M=12/N=16，交替 ±1 必须得到精确 `+0.0`），小 M/非单位 stride 回退，零维与 overwrite 语义。
- B16 边界：M=15/17/47/48/63/65/255。
- A16 blocked 边界：M=9/15/17/47/48/49/63/65。
- packed-B blocked 边界：M=9/15/17/47/48/49/63/65，`weight_n_offset=16`。
- packed-B reference 入口：`CPUKernelGemmPackedB.ReferenceEntryMatchesUnpackedReference` 直接对比未打包 reference（M=9、N=16、K=513，`weight_n_offset=16`）。
- scalar：NC/KC 边界、guard、NaN 原输出、跨 panel 抵消、稳态零 malloc。
- F32 16 列复用/N 连续/奇数尾行：由 `test_cpu_gemm_avx2.cpp` 与 `test_cpu_linear_kernel.cpp` 覆盖；包含带 padding 的奇数尾行/尾列、NaN 覆盖、空输出和 scalar 回退。

ASan+UBSan 本轮聚焦 packed-B、Tile6 与 A16 blocked 路径，未覆盖 `CPUKernelGemmScalar.NContigBlockedSteadyStateDoesNotAllocate`：ASan 的 allocator interposition 会使“零分配”计数不成立。当前结论基于上述 Release 门禁、Debug 全量可用单测与 ASan 聚焦回归。

**章节来源**
- [test_cpu_gemm_helpers.h](../../../../tests/unit/backend/cpu/kernels/test_cpu_gemm_helpers.h)
- [test_cpu_gemm_avx2.cpp](../../../../tests/unit/backend/cpu/kernels/test_cpu_gemm_avx2.cpp)
- [test_cpu_linear_kernel.cpp](../../../../tests/unit/backend/cpu/kernels/test_cpu_linear_kernel.cpp)
- [test_cpu_gemm_scalar.cpp](../../../../tests/unit/backend/cpu/kernels/test_cpu_gemm_scalar.cpp)

## 依赖关系与模块边界

```mermaid
graph LR
    Semantic["operators<br/>Linear / QKV / GateUp 语义"] --> Adapter["backend/cpu/kernels/linear<br/>校验 + prepared args"]
    Adapter --> Gemm["backend/cpu/kernels/gemm<br/>GemmArgs + driver"]
    Recipe["PackingRecipe<br/>cpu_bpanel_f32_kc512_nr16"] --> Layout["cpu_packed_weight_layout"]
    Layout --> Packer["CpuBackend::PackWeights"]
    Packer --> Artifact["PackedWeightCollection"]
    Artifact --> PackedArgs["PackedGemmF32Args"]
    PackedArgs --> Gemm
    Registry["KernelRegistry + CpuCapabilities"] --> Adapter
    Gemm --> Micro["AVX2 / AVX-512 / scalar microkernel"]
```

边界规则：

- `operators/` 不出现 ISA、tile、packing 或 workspace 细节。
- `gemm/` 拥有 GEMM problem、driver、packing layout 和微内核；`linear/` 只做语义适配与 binding。
- `PackingLayout` 是 producer 与 consumer 共享的不可变布局身份；改变 tile、panel 顺序或 padding 必须新增 ID。
- `CpuBackend::PrepareKernel` 按 selector、feature 和 priority 选 descriptor；具体 M/N/K 的选择在 `params_builder` 里完成。
- `Execute` 只消费已冻结的 driver、参数和 workspace，不做 registry 查找或形状分类。

**章节来源**
- [cpu_packed_weight_layout.h:1-66](../../../../include/aethermind/backend/cpu/cpu_packed_weight_layout.h#L1-L66)
- [linear_entry.cpp:848-907](../../../../src/backend/cpu/kernels/linear/linear_entry.cpp#L848-L907)
- [cpu-gemm-optimization.md](../../../operators/gemm/cpu-gemm-optimization.md)

## 故障排查

| 现象 | 可能原因 | 处理 |
|---|---|---|
| `K=0` 输出全零 | 这是合同：写 `+0.0F`，不读 A/B | 不需要处理 |
| M=1 的 GFLOP/s 只有峰值的约一成 | 权重流带宽限制：每次调用读 64 MiB 权重 | 这是 M=1 的主要上限；优先减少权重字节或提高 batch |
| M=8/M=9 性能关系变化 | K 连续且 `K>=128,N>16` 时 M=3..9 都走 16 列分组直连微核，M=9 不再默认进 blocked；只有 `N==16`，或 `N>16 && K<128` 的 M=9 才走 blocked；`M=9,N<16` 仍走 full-N 直连 | 先看 K/N 条件，再用 M=10/16 作为 blocked 起点评估 |
| M=7 比 M=4/8 慢 | 3×4 主微核之后余 2/1 行，由 2/1 行余数 kernel 处理 | 若业务固定为奇数 M，考虑补齐到 3 的倍数 |
| N=17 时吞吐明显下降 | 16 列算法主体 + 1 列直连余数 kernel | 这是 N 尾成本；关注真实 N 分布 |
| N 连续形状没有命中 AVX2 | 核对 `b_n_stride==1`、`K>=8` 和按行数区分的 N 门槛，见[高 M 窄列规则](../../../operators/gemm/cpu-gemm-optimization.md#fp32-avx2-n-连续高-m-窄列分派) | 检查 Linear 权重布局与阈值；命中后由 `PlanF32NContigAvx2` 选择 wide/blocked/masked 策略；scalar 可能仍走 N 连续路径 |
| B16 结果走 reference | 幅值门失败、非有限输出、非单位 stride | 检查输入幅值、stride 与 dtype；参考实现是安全结果 |
| A16 结果走 reference | 幅值门失败、输出非有限、形状不满足 blocked | 检查 K>=8、N>=16、c_n_stride==1 |
| packed-B 返回 `InvalidArgument` | `n_blocks`、字节数、对齐或 slice 越界不匹配 | 用 `CpuBPanelF32Kc512Nr16PackedByteSize` 与 recipe 核对 |
| 线程栈溢出 | A16 需要约 152 KiB，B16 packed-A 需要 128 KiB | 增大 worker 栈或改回 direct-A/较小 tile |
| 性能数字与文档不符 | 机器不同、频率漂移、未交错 | 按目标机、同构建、随机交错重新采集 |
| ASan 下零分配测试被跳过 | sanitizer allocator interposition | 预期行为；在 Release 下单独验证 |

**章节来源**
- [gemm_internal.h:145-225](../../../../src/backend/cpu/kernels/gemm/gemm_internal.h#L145-L225)
- [gemm_a32_b32_avx2.cpp:613-636](../../../../src/backend/cpu/kernels/gemm/gemm_a32_b32_avx2.cpp#L613-L636)
- [gemm_a32_b32_packed_b_reference.cpp:11-41](../../../../src/backend/cpu/kernels/gemm/gemm_a32_b32_packed_b_reference.cpp#L11-L41)
- [gemm_a16_b16_avx2.cpp:153-190](../../../../src/backend/cpu/kernels/gemm/gemm_a16_b16_avx2.cpp#L153-L190)

## 后续优化方向

| 优先级 | 方向 | 依据 | 退出条件 |
|---|---|---|---|
| P0 | 在 285H 裸机上重测 F32 direct K1、16 列复用、N 连续 direct、奇数尾行、B16/A16 follow 与 Linear prepared | 当前数据来自 WSL2，频率漂移和 `taskset` 咨询性绑定使百分比不可跨机复用；11-26 新路径的完整 M sweep 尚未重做 | 交错 A/B 的置信区间稳定；同实现自比不误判；raw artifact 归档 |
| P1 | KC=256 vs KC=512 对照 | packed layout 常量尚未做过性能选择；KC 减半会翻倍 C 读写 | 至少覆盖 Decode/Prefill、hot/streaming、packing-inclusive |
| P1 | N 连续 direct 的裸机复核与筛选阈值终审 | KC 128/256/512 已在本机 A/B 扫描并保留 128；N 尾已由 8 列 masked AVX2 尾块覆盖；小 M 已加入 `kTinyM`（32 列、精确 1/2/3 行、KC=64）和 `PlanF32NContigAvx2`，选核谓词收紧到 `K>=8`、`M==1?N>=64:N>=8`；WSL2 上 blocked 控制组 A/A 仍可达 30%+ | 裸机复核小 M、宽/窄 N 与 blocked 控制组；确认阈值在目标核类型上稳定 |
| P1 | packed-B 重新评估 promotion | CPU-03 的拒绝基于 Decode 回退与准备成本；若 Decode 路径改善可重开 | 全边界比较通过；常驻内存与 break-even 可接受 |
| P2 | M=1/M=2 scalar 非转置 8 列直接块 | 窄 panel 已否决，但 8 列直接块不需要额外 B 遍历 | 相对当前 4 列块稳定 > 噪声；不劣化 N-contiguous |
| P2 | AVX-512F F32 8×32 / 12×16 blocked | 32 个向量寄存器可容纳更大的 tile | 目标机实测；与 AVX2 同合同对拍 |
| P3 | runtime 线程池下的 M/N 分片 | 当前产品边界是单线程；kernel 内不建线程 | 单线程不回退；无 false sharing；worker 栈预算满足 |
| P3 | QKV/GateUp 跨 projection 共享 A panel | 目前逐 projection 调用，A 被重复读取 | fused/unfused 与 streaming 证据；输出 split 不变 |
| P3 | MatMul optimized | 默认仍为 reference；A32 scalar/AVX2 已有内部候选但未注册 | 真实 consumer 出现后再复用同一 engine |
| P3 | B16/A16 的 6×16 专项 benchmark，以及 F32 `<6, 1>` vs `<6, 4>` | B16/A16 目前只有正确性门禁；K1/K4 是同一模板的不同展开实例 | 与 F32 相同的 shape 矩阵和噪声门禁 |

优先级原则：先补齐裸机证据，再做布局/ISA 变更；没有 production-path 证据的 microbenchmark 不作为 promotion 依据。

**章节来源**
- [cpu-gemm-optimization.md](../../../operators/gemm/cpu-gemm-optimization.md)
- [54h5mmi-gemm.md](../../../operators/gemm/benchmarks/54h5mmi-gemm.md)

## 结论

AetherMind 的 GEMM 内核以 `GemmArgs` 为统一边界，把 F32 plain/identity、packed-B、A32×B16 与同型 A16×B16 收敛到同一套参数合同和 reference fallback。生产路径的核心是：

- K 连续时，M 按 3 行分块，走 3×4 直连主微核，余数 2/1 行走 2×4/1×4 余数 kernel；`3<=M<=9,K>=128,N>16` 用 16 列分组复用，其余 M<=8 或 N<16 走 full-N 直连；`M>=10`，以及 M=9 的 `N==16` 或 `K<128,N>16`，用 6/4/3/2 × 16 blocked；
- F32 blocked 的 6 行使用 `AccumulateF32TileNx16Avx2<6, 1>`（K 展开 1），B16/A16（及 packed-B）的 6 行使用 `<6, 2>`，F32 4/3/2/1 尾使用默认 K4；Rows=6 仅允许 KUnroll≤2；所有奇数 M 的尾行都并入 blocked；
- RHS N 连续且满足 `CanUseF32NContigAvx2` 时走 N AVX2 plan：`M<=3` 用 `kTinyM`（32 列、精确 1/2/3 行、KC=64），`M>=4` 用 `kBlockedPanel`（KC=128、6/4/2/1 行、16 列），`N<16` 用 masked 8 列尾块；`kTinyM` 的 <32 列余列由 16 列块 + masked 尾块覆盖；
- 所有尾块都有显式的 6/4/2、直连 3/2/1 行块与 4/2/1 列余数 kernel 覆盖，不依赖越界写；
- B16/A16 跟随同一 tile 结构，但按各自数值合同保留 widening、幅值门和 FP32 输出块；
- packed-B 是 candidate，不改变 identity 默认路径。

2026-11-24 旧分派在 285H/WSL2 上，F32 blocked 在 M=128..512 达到约 97–100 GF，约为同机 cpufp FMA 上限的 79%–81%；M=1 约 12.1 GF，已接近权重流带宽上限。该快照早于 11-26 的 16 列复用/N 连续 direct/direct K1，不能作为当前分派结论。11-26 prepared Linear 对照中，M=9/4096/4096 从 9.621 ms 降到 6.889 ms，N 连续 64/4096/4096 从 88.646 ms 降到 46.441 ms（该组 A/A 波动较大，仅作观察）；完整数据见 [54h5mmi-gemm.md](../../../operators/gemm/benchmarks/54h5mmi-gemm.md#fp32-avx2-权重复用与-n-连续路径)。scalar 优化在 M=4/8/16 提升 1.62×/2.31×/2.76×，M=1 基本持平。所有 promotion 结论都需要在裸机上用交错 A/B 复测后才能跨机引用。

**章节来源**
- [gemm_a32_b32_avx2.cpp:613-636](../../../../src/backend/cpu/kernels/gemm/gemm_a32_b32_avx2.cpp#L613-L636)
- [gemm_a32_b32_avx2.cpp:179-583](../../../../src/backend/cpu/kernels/gemm/gemm_a32_b32_avx2.cpp#L179-L583)
- [gemm_a32_b32_scalar.cpp:332-368](../../../../src/backend/cpu/kernels/gemm/gemm_a32_b32_scalar.cpp#L332-L368)
- [54h5mmi-gemm.md](../../../operators/gemm/benchmarks/54h5mmi-gemm.md)

## 附录

### A. 常量

| 常量 | 值 | 所属 |
|---|---:|---|
| `kGemmAvx2PanelKC` | 512 | 所有 AVX2 F32/B16/A16 blocked 的 K panel |
| `kGemmAvx2NR` | 16 | 微内核 N 宽、B panel 行宽 |
| `kGemmAvx2MR6` | 6 | 满 tile 行数 |
| `kGemmAvx2MB` | 48 | B16 packed-A / A16 的 M block；packed-B 另有同值 `kPackedBMB` |
| `kPackedBMB` | 48 | packed-B blocked 的 A block |
| `kPackedBNR` | 16 | packed-B 的 N block |
| `kPackedBKC` | 512 | packed-B 的 K panel |
| packed-B blocked 最小 M | 9 | `PlanPackedB` |
| `kGemmAvx2NContigKC` | 128 | `RunF32MacroPanelDriverAvx2` 的 N 连续实例及 `RunNContigRemainderAvx2` 的 K panel |
| `kNContigTinyMKC` | 64 | `RunNContigTinyMDriverAvx2` 的 K panel（文件内常量） |
| F32 N 连续阈值 | `K>=8`、单行 `N>=64`、一般多行 `N>=8`，另有[高 M 窄列规则](../../../operators/gemm/cpu-gemm-optimization.md#fp32-avx2-n-连续高-m-窄列分派) | `CanUseF32NContigAvx2` |
| F32 N 连续策略 | `kMaskedTailOnly`/`kTinyM`/`kBlockedPanel` | `PlanF32NContigAvx2` |
| K 连续 16 列组 | `3<=M<=9,K>=128,N>16` | `PlanF32KContigAvx2` 的 `kRawRowsBlockedN` |
| K 连续 full-N | `M<=8` 或 `N<16` | `PlanF32KContigAvx2` 的 `kRawRowsFullN` |
| B16 `kDirectRows` | 252 | direct-A 的行 block 上限 |
| A16 `kOutputColumns` | 128 | FP32 sums 的 N block |
| scalar `kScalarKContigOutputBlock` | 4 | K-contiguous 列块 |
| scalar `kScalarKContigPanelColumns` | 32 | 转置 panel 列数 |
| scalar `kScalarKContigPanelDepth` | 128 | 转置 panel K 深度 |
| scalar `kScalarKContigPanelMinK` | 32 | panel 最小 K |
| scalar `kScalarKContigPanelMinM` | 3 | panel 最小 M |
| scalar `kScalarNContigBlock` | 128 | N 遍历块 |
| scalar `kScalarNContigKBlock` | 128 | N-contiguous 的 K panel |
| scalar `kScalarSmallMMax` | 8 | 保守 small-M 分界 |

**章节来源**
- [gemm_avx2_internal.h:23-29](../../../../src/backend/cpu/kernels/gemm/gemm_avx2_internal.h#L23-L29)
- [gemm_a32_b32_policy.h:19-36](../../../../src/backend/cpu/kernels/gemm/gemm_a32_b32_policy.h#L19-L36)
- [gemm_a32_b32_policy.h:154-175](../../../../src/backend/cpu/kernels/gemm/gemm_a32_b32_policy.h#L154-L175)
- [gemm_avx2_internal.h:23-29](../../../../src/backend/cpu/kernels/gemm/gemm_avx2_internal.h#L23-L29)
- [gemm_a32_b32_scalar.cpp:10-28](../../../../src/backend/cpu/kernels/gemm/gemm_a32_b32_scalar.cpp#L10-L28)
- [gemm_a32_b32_packed_b_avx2.cpp:26-28](../../../../src/backend/cpu/kernels/gemm/gemm_a32_b32_packed_b_avx2.cpp#L26-L28)

### B. 分派矩阵

| 形状/布局 | F32 plain | F32 packed-B | A32×B16 | A16×B16 |
|---|---|---|---|---|
| `M=0` 或 `N=0` | no-op | no-op | reference | reference |
| `K=0` | reference `+0` | reference `+0` | reference `+0` | reference `+0` |
| F32：`M=1`，K 连续 | `ComputeF32KContigTileAvx2<1, Cols>` | scan | — | — |
| F32：`M=2`，K 连续 | `ComputeF32KContigTileAvx2<2, Cols>` | scan | — | — |
| F32：`M=3..9`，K 连续，`K>=128,N>16` | 16 列分组直连：3×4 主微核 + 2/1 行余数 | scan | — | — |
| F32：`M=3..9`，`N<16` | full-N 直连：3×4 主微核 + 2/1 行余数 | scan | — | — |
| F32：`M=9`（`N==16`，或 `K<128 && N>16`）或 `M>=10`，K/N 单位 stride | 6/4/3/2 blocked；宽形状含 1×16 奇数尾行 | blocked（对齐时），否则 scan | — | — |
| F32：RHS N 连续，满足 `CanUseF32NContigAvx2` | N 连续 AVX2 plan：`kTinyM`/`kBlockedPanel`/`kMaskedTailOnly` | 不适用 | — | — |
| RHS N 连续但 K 不连续 | N 连续 AVX2（仅 F32 阈值内） | 不适用 | reference | reference |
| A32×B16：`M<=8` | — | — | direct 2×4 | — |
| A32×B16：`M>8` | — | — | blocked 6/4/2 | — |
| A16×B16：`M>8,K>=8,N>=16,c_n_stride==1` | — | — | — | blocked 6/4/2 |
| A16×B16：其余单位 stride 形状 | — | — | — | 逐输出 dot |
| 非单位 lhs K / output N | scalar/reference | reference | reference | reference |
| 非单位 rhs K/N 且都非连续 | reference | 不适用 | reference | reference |
| 安全域失败 | 不适用 | 不适用 | reference | reference |

### C. 复现命令

```bash
# 构建
cmake -S . -B build-release -DCMAKE_BUILD_TYPE=Release -DBUILD_TESTS=ON -DBUILD_BENCHMARKS=ON
cmake --build build-release --target aethermind_unit_tests aethermind_benchmark -j

# GEMM 正确性
./build-release/tests/unit/aethermind_unit_tests --gtest_filter='*Gemm*'

# 生产路径性能（必须交错）
taskset -c 2 ./build-release/tests/benchmark/aethermind_benchmark \
  --benchmark_filter='BM_(GemmF32|LinearPrepared)' \
  --benchmark_min_time=1s \
  --benchmark_repetitions=10 \
  --benchmark_enable_random_interleaving=true \
  --benchmark_out=/tmp/gemm.json \
  --benchmark_out_format=json

# 文档链接
python3 tools/check_docs_links.py
```

**章节来源**
- [benchmark_cpu_gemm_microkernel.cpp:160-245](../../../../tests/benchmark/cpu_kernels/benchmark_cpu_gemm_microkernel.cpp#L160-L245)
- [benchmark_cpu_linear.cpp:1-200](../../../../tests/benchmark/cpu_kernels/benchmark_cpu_linear.cpp#L1-L200)
