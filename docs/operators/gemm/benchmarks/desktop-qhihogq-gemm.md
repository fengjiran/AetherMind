# GEMM 基准记录 · DESKTOP-QHIHOGQ

| 项 | 值 |
|---|---|
| CPU | Intel Core i9-12900H，WSL2 报告 20 个逻辑 CPU |
| OS / kernel | Ubuntu 24.04 LTS，Linux 6.18.58.1-microsoft-standard-WSL2 |
| Compiler / build | GCC 14.2，Release `-O3 -DNDEBUG`，AVX2 源文件使用 `-mavx2 -mfma -fno-lto` |

## FP32 AVX2 单行内核迁入 GEMM

- 范围：K 连续权重、FP32、单线程。将四列一组的单行内核移入 GEMM，保留累加和归约顺序。检查准备后的 Linear Decode 以及七行 GEMM 的奇数尾行。[实现](../../../../src/backend/cpu/kernels/gemm/gemm_a32_w32_avx2.cpp)
- 基线为 `8c68e6a5` 加迁移前工作树，候选使用相同 Release 配置。两个版本的 Linear 都选中 `cpu::linear_f32_w32_avx2_fma`，计时针对已绑定的调用。
- `cmake --build cmake-build-release --target aethermind_unit_tests aethermind_benchmark -j 12` 构建。运行 `python3 <raw>/collect.py`，固定 guest CPU 2，A/A 和 A/B 各 6 对独立进程，交替顺序。每进程重复 3 次，最短计时 0.025 s。表中耗时为 CPU 时间。
- Release 点积、GEMM 和 prepared Linear 回归通过 509 项。`M=1,K=1000,N=6` 对照双精度参考实现，权重带行间 padding，最后一行仅分配有效元素。ISA 构建检查通过。[GEMM 测试](../../../../tests/unit/backend/cpu/kernels/test_cpu_gemm_avx2.cpp)
- raw 为 `benchmark-results/operators/gemm/20261203T154815Z_8c68e6a5_qhihogq_avx2-single-row-migration/`，包含两侧工作树补丁、二进制、命令、测试日志、JSON 及校验和。

| 路径 | M × K × N | 基线中位数（ns） | 候选中位数（ns） | A/B 配对中位耗时变化 | A/A 绝对变化（中位 / 最大） |
|---|---|---:|---:|---:|---:|
| AVX2 GEMM | 7 × 4096 × 4096 | 5071437.6 | 5229394.2 | +1.7% | 7.5% / 13.8% |
| Linear hot | 1 × 4096 × 4096 | 2598436.9 | 2566066.7 | −1.0% | 5.5% / 11.1% |
| Linear hot | 1 × 4096 × 11008 | 6795015.8 | 6689761.8 | −2.6% | 2.2% / 6.5% |
| Linear hot | 1 × 33 × 31 | 74.0 | 71.0 | −2.8% | 1.1% / 3.9% |
| Linear hot | 1 × 7 × 5 | 20.8 | 20.6 | +0.5% | 1.2% / 3.4% |
| Linear streaming | 1 × 4096 × 4096 | 2459725.4 | 2496694.2 | +1.5% | 2.7% / 21.9% |

Accepted（内核迁移）。六个样本的 A/B 配对中位变化均处于各自的 A/A 波动范围内。
