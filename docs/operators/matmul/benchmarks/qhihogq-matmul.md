# MatMul 基准记录 — QHIHOGQ

| 项 | 值 |
| --- | --- |
| CPU | Intel Core i9-12900H，WSL2 暴露 10 核 20 线程。 |
| 系统 | Ubuntu 24.04，`6.18.58.1-microsoft-standard-WSL2`。 |
| 构建 | GCC 14.2.0，Release `-O3 -DNDEBUG`，C++20。两条路径均为 portable CPU 实现。 |
| 执行 | 单线程，`taskset -c 4`，重复使用同一组已绑定视图。 |

## A32/B32 scalar 复用 GEMM

- 范围覆盖 FP32 plain MatMul 的 B 按 K 连续和按 N 连续布局。候选复用 GEMM 的分块，在两种布局下测量单批、多批、单行和多行形状。
- 两条路径使用 `8dce747cacd3` 加同一工作树快照构建。CPU 入口解析为 `cpu::matmul_f32_reference`。候选在相同 selector 和 params builder 生成的参数上执行 `RunMatMulA32B32Scalar`。
- 132 项 MatMul 和 GEMM scalar 定向测试通过，涵盖默认入口的 ExecutionPlan 执行、候选与 double reference 的数值对照、广播、转置、步幅回退和空维度。基准在计时前按 `1e-4 × max(1, abs(reference))` 检查候选输出。
- 仅计入稳态执行。数据构造、解析、绑定和数值检查均在计时区间外。各进程运行 5 次，先取进程内 CPU 耗时中位数，再计算 4 组交错 A/B 的配对差值。A/A 噪声列是 3 组 reference 自比的最大绝对差值。

```bash
cmake-build-release/tests/unit/aethermind_unit_tests \
  --gtest_filter='CPUKernelMatMul*.*:MatMulInference.*:*CPUKernelGemmScalar*.*'
taskset -c 4 cmake-build-release/tests/benchmark/aethermind_benchmark \
  --benchmark_filter='^BM_MatMulA32B32Prepared/(Reference|Scalar)' \
  --benchmark_min_time=0.020s --benchmark_repetitions=5
```

原始数据目录中的 `commands.txt` 记录独立进程顺序与 JSON 输出路径。

| B 布局 | Batch × M × K × N | Reference（ns） | Scalar（ns） | 配对差值中位数［范围］ | A/A 噪声 |
| --- | --- | ---: | ---: | ---: | ---: |
| N 连续 | 1 × 1 × 3 × 2 | 15.3 | 48.9 | +219.9% ［+194.2%, +228.0%］ | 6.3% |
| N 连续 | 1 × 1 × 64 × 64 | 2,310.3 | 266.6 | −88.3% ［−88.8%, −88.0%］ | 9.5% |
| N 连续 | 8 × 1 × 129 × 129 | 65,970.6 | 10,423.8 | −84.3% ［−84.9%, −83.9%］ | 5.2% |
| N 连续 | 4 × 16 × 129 × 65 | 267,867.5 | 42,011.0 | −84.1% ［−85.7%, −83.9%］ | 6.6% |
| N 连续 | 1 × 64 × 256 × 128 | 1,150,344.7 | 142,368.2 | −87.8% ［−88.0%, −86.8%］ | 33.2% |
| K 连续 | 1 × 1 × 3 × 2 | 14.9 | 15.0 | +0.8% ［−4.0%, +7.6%］ | 36.6% |
| K 连续 | 1 × 1 × 64 × 64 | 1,675.4 | 960.9 | −42.8% ［−44.4%, −40.8%］ | 35.9% |
| K 连续 | 8 × 1 × 129 × 129 | 55,732.0 | 32,098.5 | −41.5% ［−43.8%, −41.0%］ | 18.9% |
| K 连续 | 4 × 16 × 129 × 65 | 223,296.1 | 47,187.3 | −78.8% ［−79.3%, −78.5%］ | 5.6% |
| K 连续 | 1 × 64 × 256 × 128 | 898,699.7 | 147,020.2 | −83.6% ［−84.5%, −83.3%］ | 36.2% |

- 原始 JSON、逐进程命令和可恢复源码快照位于 `benchmark-results/operators/matmul/20261128T080246Z_8dce747cacd3_qhihogq_prepared-scalar/`。
- **Needs More Data**。八个较大形状的耗时下降超过本机 A/A 噪声，`M=1, K=3, N=2` 的 N 连续路径出现显著回退。候选沿用 FP32 累加，默认入口继续使用 double reference。

## A32/B32 AVX2/FMA 复用 GEMM

- 本机有效 CPU features 包含 AVX2 与 FMA。候选沿用 GEMM 的 K 连续 driver、N 连续门槛和 scalar 回退，覆盖正向 B、转置 B、批维广播以及行尾和列尾。
- 三条路径以 `8dce747cacd3` 加同一工作树快照构建。CPU 默认 descriptor 为 `cpu::matmul_f32_reference`。三个实现均使用其 selector 和 params builder 生成的参数，AVX2 和 scalar 通过各自的内部入口执行。
- 启用 AVX2 的 193 项 MatMul 与 A32W32 GEMM 定向测试通过。包含 FMA 门槛的数值区分、双布局数值对照、非连续步幅回退和空维度。禁用 AVX2 的构建通过 ISA 翻译单元检查和 62 项 MatMul 定向测试。
- 沿用本文件的 Release 构建、CPU 亲和性与输入形状。每个基线各运行 3 组 A/A 和 4 组交错 A/B，每个进程 5 次。按进程取 CPU 耗时中位数，再计算配对差值。A/A 噪声取最大绝对差值。解析、绑定和 `1e-4 × max(1, abs(reference))` 的数值检查在计时区间外。

```bash
cmake-build-release/tests/unit/aethermind_unit_tests \
  --gtest_filter='CPUKernelMatMul*.*:MatMulInference.*:*CPUKernelGemmScalar*.*:*CPUKernelGemmAvx2*.*'
taskset -c 4 cmake-build-release/tests/benchmark/aethermind_benchmark \
  --benchmark_filter='^BM_MatMulA32B32Prepared/(Reference|Scalar|Avx2)' \
  --benchmark_min_time=0.020s --benchmark_repetitions=5
```

| B 布局 | Batch × M × K × N | Reference / AVX2（ns） | AVX2 对 reference 的配对差值［范围］ | Reference 自比 | Scalar / AVX2（ns） | AVX2 对 scalar 的配对差值［范围］ | Scalar 自比 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| N 连续 | 1 × 1 × 3 × 2 | 13.7 / 56.3 | +304.8% ［+295.9%, +338.5%］ | 82.4% | 48.1 / 55.4 | +14.8% ［+13.3%, +16.9%］ | 0.9% |
| N 连续 | 1 × 1 × 64 × 64 | 2,240.5 / 266.4 | −88.1% ［−89.1%, −87.7%］ | 14.5% | 257.8 / 261.4 | +2.2% ［−0.9%, +6.0%］ | 4.1% |
| N 连续 | 8 × 1 × 129 × 129 | 67,149.3 / 10,305.6 | −84.7% ［−84.9%, −84.5%］ | 10.9% | 10,399.1 / 10,518.4 | +1.1% ［−5.1%, +21.7%］ | 2.8% |
| N 连续 | 4 × 16 × 129 × 65 | 265,544.7 / 15,352.8 | −94.2% ［−94.3%, −94.2%］ | 3.4% | 39,479.5 / 14,943.3 | −62.0% ［−62.3%, −60.2%］ | 3.3% |
| N 连续 | 1 × 64 × 256 × 128 | 1,103,774.0 / 42,970.2 | −96.1% ［−96.1%, −96.1%］ | 5.7% | 134,146.6 / 43,058.6 | −67.4% ［−68.6%, −66.5%］ | 3.0% |
| K 连续 | 1 × 1 × 3 × 2 | 13.2 / 24.3 | +84.1% ［+71.2%, +98.6%］ | 19.7% | 13.8 / 25.2 | +87.6% ［+77.7%, +107.7%］ | 6.5% |
| K 连续 | 1 × 1 × 64 × 64 | 1,652.9 / 142.8 | −91.4% ［−91.6%, −91.2%］ | 6.6% | 963.1 / 144.3 | −85.1% ［−85.4%, −84.8%］ | 2.2% |
| K 连续 | 8 × 1 × 129 × 129 | 54,146.4 / 6,144.6 | −88.6% ［−88.8%, −88.6%］ | 3.3% | 31,336.2 / 6,095.6 | −80.6% ［−80.9%, −79.5%］ | 3.7% |
| K 连续 | 4 × 16 × 129 × 65 | 220,228.5 / 12,596.1 | −94.3% ［−94.6%, −94.2%］ | 10.1% | 45,477.9 / 12,589.1 | −72.6% ［−72.9%, −71.7%］ | 4.7% |
| K 连续 | 1 × 64 × 256 × 128 | 898,910.6 / 41,719.7 | −95.3% ［−95.4%, −95.3%］ | 4.4% | 145,831.7 / 42,008.6 | −71.1% ［−72.0%, −70.6%］ | 17.7% |

- 原始 JSON、逐进程命令、采集脚本和源码快照位于 `benchmark-results/operators/matmul/20261128T081350Z_8dce747cacd3_qhihogq_prepared-avx2/`。
- **Needs More Data**。六个进入 SIMD 的较大形状比 scalar 快，耗时下降 62%–85%。两个 N 连续的单行形状走 scalar 回退，差异在其自比噪声内。`M=1, K=3, N=2` 的两种布局均出现回退。AVX2/FMA 保持为候选，CPU 默认入口使用 double reference。
