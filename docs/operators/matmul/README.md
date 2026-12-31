# MatMul

CPU plain MatMul 支持三种同类型组合，两个输入和输出均为 FP32、FP16 或 BF16。绑定阶段校验 TensorView、批维广播、输出布局和别名，将 `transpose_rhs` 归一化到 B 的 K/N 步幅，并统一保存为 `MatMulPreparedArgs`。各实现共享批矩阵遍历。

| 实现 | 状态 | 数值与布局 |
| --- | --- | --- |
| [A32/B32 reference](../../../src/backend/cpu/kernels/matmul/matmul_internal.h) | FP32 数值对照 | Double 累加，写回 FP32。 |
| [A16/B16 reference](../../../src/backend/cpu/kernels/matmul/matmul_internal.h) | FP16 和 BF16 默认入口 | 复用 GEMM A16/W16，按 K 升序分别执行 FP32 乘法和加法，归约结束后以 RNE 写回输入类型。零 K 写入正零。 |
| [Scalar](../../../src/backend/cpu/kernels/matmul/matmul_internal.h) | FP32 基线路径 | 绑定时保存 `RunGemmA32B32Scalar`，执行时与 AVX2 路径共用入口。A 的 K 步幅和输出的 N 步幅均为 1、B 的 K 或 N 步幅为 1 时使用 FP32 累加。零 K 与其他步幅由 GEMM reference 处理。 |
| [AVX2/FMA](../../../src/backend/cpu/kernels/matmul/matmul_internal.h) | 满足 AVX2 和 FMA 时优先选用 | 参数绑定时按形状和步幅选择 K 连续、N 连续或 scalar GEMM，并将入口与 `MatMulArgs` 一起保存。所有 batch 共用该入口。 |

A32/B32 执行路径沿用对应 GEMM 入口的数值合同。FP32 归约中的舍入、消去和溢出可能与 double reference 产生不同结果。各实现都支持空输出和批维广播。

基准通过 `CpuBackend::PrepareKernel` 与同一 params builder 准备参数，计时覆盖稳态内核执行。过滤 `BM_MatMulA32B32Prepared` 可运行矩阵形状、批量和 B 布局的对照。

[QHIHOGQ 单机验证记录](benchmarks/qhihogq-matmul.md) · [DESKTOP-54H5MMI 单机验证记录](benchmarks/desktop-54h5mmi-matmul.md)
