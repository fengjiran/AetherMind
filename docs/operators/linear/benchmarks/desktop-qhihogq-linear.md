# Linear 基准记录 — desktop-qhihogq

| 项 | 值 |
|---|---|
| CPU | Intel Core i9-12900H，客体可见 20 logical CPU，支持 AVX2、FMA 和 F16C |
| OS / kernel | Ubuntu 24.04 LTS / 6.18.58.1-microsoft-standard-WSL2 |
| Compiler / build | GCC 14.2.0，Release `-O3 -DNDEBUG`，C++20，`AETHERMIND_ENABLE_AVX2=ON`，sanitizer=none |
| 备注 | 单线程，`taskset -c 2` 固定客体逻辑 CPU |

## A32W32 AVX2/FMA 入口拆分

- **范围** 验证独立 ISA 编译单元在 F32 plain 与 identity-packed 的已绑定执行路径上的正确性和本机耗时。比较拆分前后的入口，沿用 GEMM 内核和选核策略。
- **身份** 基线与候选均基于 `8dce747c` 的 dirty 工作树。候选将 Linear A32W32 入口移到 `-mavx2 -mfma` 编译单元。原始数据目录包含两侧的库、构建相关源码补丁、未跟踪文件归档和校验和。所有样本均通过本机 AVX2/FMA 守卫，plain 选中 `cpu::linear_f32_w32_avx2_fma`，identity-packed 选中 `cpu::linear_f32_w32_packed_identity_avx2_fma`。
- **命令与计时** 执行原始数据目录中的 `python3 collect.py`，逐进程命令见 `commands.json`。每组执行 4 对独立 A/A 和 4 对独立 A/B，A/B 交替换序，每进程 3 次 repetitions，预热 0.005 s，最短测量时间 0.02 s。计时使用已绑定参数执行 hot-cache kernel 的 CPU time，准备和权重打包在计时区间外。
- **正确性** 默认 Release 565 项聚焦回归通过，编译关闭 AVX2 后 399 项 Linear 聚焦回归通过。两种构建均通过 `fixture.cpu_isa_build`。全部基准样本通过 GEMM double reference 的数值守卫。

表内耗时是 A/B 两侧各自的进程中位数，差值先在每对进程内计算。负数表示第二侧耗时下降。

| 权重格式 | M/K/N | 基线 | 候选 | A/A 差值范围 | A/B 差值范围 | A/B 差值中位数 |
|---|---|---:|---:|---:|---:|---:|
| plain | 1/33/31 | 74.95 ns | 74.82 ns | −4.87% 至 +3.97% | −3.84% 至 +12.22% | −0.94% |
| plain | 1/4096/4096 | 2.665 ms | 2.586 ms | +0.39% 至 +5.25% | −13.78% 至 +6.17% | −3.39% |
| plain | 16/4096/4096 | 9.651 ms | 9.523 ms | −4.72% 至 +4.56% | −9.91% 至 +3.67% | −1.33% |
| identity-packed | 1/4096/4096 | 2.142 ms | 2.116 ms | −2.61% 至 +4.90% | −3.39% 至 +2.48% | −0.60% |
| identity-packed | 16/4096/4096 | 8.648 ms | 8.704 ms | −0.06% 至 +0.81% | −13.27% 至 +3.53% | +0.83% |

- **原始数据** `benchmark-results/operators/linear/20261128T134731Z_8dce747c_desktop-qhihogq_a32w32-avx2-entry/`
- **结论** Accepted，限入口拆分和 ISA 隔离。各形状的配对差值方向不一致，性能影响归为 Needs More Data。
