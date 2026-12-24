# GEMM 基准记录 — 54H5MMI

| 项 | 值 |
|---|---|
| CPU | Intel Core Ultra 9 285H（Arrow Lake-H，16 核，SMT off，AVX2+FMA+AVX-VNNI，无 AVX-512/AMX） |
| OS / kernel | WSL2，kernel 6.6.87.2-microsoft-standard-WSL2（与宿主共享物理核） |
| Compiler / build | GCC 14.2.0，C++20，Release（-O3） |
| 备注 | WSL2 下 `taskset` 仅咨询性 |

## reference 基线（direct GEMM）

- commit：`5cbd378695bb`、`fc5371323bec`（工作树含未提交改动）
- 命令：
  - `taskset -c 2 ./build-release/tests/benchmark/aethermind_benchmark --benchmark_filter='BM_GemmF32Reference' --benchmark_min_time=1s --benchmark_repetitions=10 --benchmark_report_aggregates_only=true`（单线程，每组独立进程）
  - 同参数，filter 为 `'BM_GemmF32Reference.*(/M:(8|9)/|/M:1/K:11008/|/M:1/K:4096/N:(6144|22016|32000))'`
- correctness：`aethermind_unit_tests` 80/80 通过；框架不变量测试 15/15 通过
- 结果（median of 10；GFLOP/s = 2·M·N·K / t）：

| 组 | case | median | 派生指标 |
|---|---|---|---|
| GEMM · K-contiguous | M=1, K=4096, N=4096 | 10.91 ms | 3.07 GFLOP/s |
| | M=1, K=4096, N=6144 | 16.68 ms | 3.02 GFLOP/s |
| | M=1, K=4096, N=11008 | 27.99 ms | 3.22 GFLOP/s |
| | M=1, K=4096, N=22016 | 60.11 ms | 3.00 GFLOP/s |
| | M=1, K=11008, N=4096 | 30.13 ms | 2.99 GFLOP/s |
| | M=1, K=4096, N=32000 | 87.75 ms | 2.99 GFLOP/s |
| | M=4, K=4096, N=4096 | 41.22 ms | 3.26 GFLOP/s |
| | M=8, K=4096, N=4096 | 88.06 ms | 3.05 GFLOP/s |
| | M=9, K=4096, N=4096 | 99.99 ms | 3.02 GFLOP/s |
| | M=16, K=4096, N=4096 | 165.66 ms | 3.24 GFLOP/s |
| GEMM · N-contiguous（整体比 K-contiguous 慢 10–14×） | M=1, K=4096, N=4096 | 150.04 ms | 0.22 GFLOP/s |
| | M=1, K=4096, N=6144 | 179.46 ms | 0.28 GFLOP/s |
| | M=1, K=4096, N=11008 | 286.01 ms | 0.32 GFLOP/s |
| | M=1, K=4096, N=22016 | 620.50 ms | 0.29 GFLOP/s |
| | M=1, K=11008, N=4096 | 478.64 ms | 0.19 GFLOP/s |
| | M=1, K=4096, N=32000 | 796.74 ms | 0.33 GFLOP/s |
| | M=4, K=4096, N=4096 | 603.64 ms | 0.22 GFLOP/s |
| | M=8, K=4096, N=4096 | 939.26 ms | 0.29 GFLOP/s |
| | M=9, K=4096, N=4096 | 1081.59 ms | 0.28 GFLOP/s |
| | M=16, K=4096, N=4096 | 1970.84 ms | 0.27 GFLOP/s |
| 边界形状 | M=1, K=33, N=31 | — | 4.6–5.5 GFLOP/s（L1 驻留） |
| | M=2, K=32, N=33 | — | 4.7–5.4 GFLOP/s |
| Roofline 上限（本机实测） | cpufp FMA f32；STREAM 单线程 | — | 123.74 GFLOP/s；Triad 22.11 / Copy 37.05 GB/s |
| 重复性检查（同二进制、另一进程） | microkernel | — | 5% 阈值自动判定被误判：9/12 REGRESS（逐 case 见 raw 的 `repeatability-comparison.txt`） |

- raw：
  - `benchmark-results/operators/gemm/20260918T012602Z_5cbd378695bb_DESKTOP-54H5MMI_baseline/`（同一 run 的 Linear 组未收录）
  - `benchmark-results/operators/gemm/20260921T023356Z_fc5371323bec_DESKTOP-54H5MMI_reference-shapefill/`
- 结论：reference 基线 Accepted（本地观察）。`perf stat`/governor/microcode 在 WSL2 不可用，百分比级门禁需裸机重采

## reference 自身交错 A/B（环境噪声 floor）

- commit：`5cbd378695bb`
- 命令：`taskset -c 2 ./build-release/tests/benchmark/aethermind_benchmark --benchmark_filter='BM_GemmF32Reference' --benchmark_min_time=1s --benchmark_repetitions=10`（A/B 各独立进程，相邻成对、保留 raw repetitions；脚本见 raw 目录 `collect_ab.sh`）
- 结果：|Δ| = |B−A| / A，aggregate mean real_time

| 组 | median \|Δ\| | p90 \|Δ\| | max \|Δ\| |
|---|---|---|---|
| microkernel | 2.62% | 7.09% | 13.20% |

- raw：`benchmark-results/operators/gemm/20260918T023421Z_5cbd378695bb_DESKTOP-54H5MMI_ab/`（含 Linear 组，未收录）
- 结论：同一二进制自比即有 case 超过 5%（max 13.20%，median 2.62%），5% 自动门禁在本机不可直接使用，判读需按 case 人工

## blocked GEMM（4x16 micro-kernel，G2a 诊断级）

- commit：`42e2df28`（工作树 dirty）
- 命令：`./build/tests/benchmark/aethermind_benchmark --benchmark_filter='M:16/K|M:64/K|M:128/K'`（WSL2，默认多进程无 taskset；本机 noise floor 结论见上）
- correctness：`aethermind_unit_tests --gtest_filter='*GemmAvx2*'` 33/33 通过（含 BlockedShapes 参数化）
- 实现形态：MR=4 × NR=16（acc 沿 N，每 k 步 A 标量广播 × B 行 16 列横向向量，B 转置 k-major 打包 [kc][NR]）；KC=512 面板、MB=48 行驻留；M/N 尾边条复用行对/多目标内核；运行时对 M≥9 K-contiguous 分派（G2b 注册 prepared path 后重验）
- 结果（单次 run，median n=1；GFLOP/s = 2·M·N·K / t）：

| case | baseline（scalar fallback，同入口） | candidate（blocked） | 提速 |
|---|---|---|---|
| M=16, K=4096, N=4096 | 58.78 ms（9.13 GF） | 10.19 ms（**52.7 GF**） | **5.8x** |
| M=64, K=4096, N=4096 | 238.58 ms（9.00 GF） | 29.79 ms（**72.1 GF**） | **8.0x** |
| M=128, K=4096, N=4096 | 487.53 ms（8.81 GF） | 53.70 ms（**80.0 GF**） | **9.1x** |
| M=128, K=4096, N=11008 | 1274.99 ms（9.05 GF） | 150.39 ms（**76.8 GF**） | **8.5x** |

- raw：`benchmark-results/operators/gemm/`（本次未存档 raw repetitions，单次观察）
- 结论：Needs More Data（方向 Accepted）——单次采样、未跑 repetitions/交错 A/B；80 GF 约达本机 FMA 上限 123.7 GF 的 65%。下一步：MB/NR/KC 调参矩阵 + 交错 A/B 复跑 + G2b 接入 Linear prepared path 后以 `BM_LinearPreparedHot` 为主门禁重验

## CPU B-panel packed candidate diagnostic — Needs More Data

- commit：`3d36700d`（工作树 dirty）
- 命令：`./build/tests/benchmark/aethermind_benchmark --benchmark_filter='BM_LinearPreparedHot/M:1/K:4096/N:4096|BM_LinearPackedBpanelHot/M:1/K:4096/N:4096|BM_LinearPreparedStreaming/M:1/K:4096/N:4096|BM_LinearPackedBpanelStreaming/M:1/K:4096/N:4096|BM_LinearPreparedHot/M:16/K:4096/N:4096|BM_LinearPackedBpanelHot/M:16/K:4096/N:4096|BM_LinearPreparedStreaming/M:16/K:4096/N:4096|BM_LinearPackedBpanelStreaming/M:16/K:4096/N:4096|BM_WeightPackingCpuBpanel/N:4096/K:4096|BM_WeightPackingCpuBpanel/N:4096/K:768' --benchmark_min_time=0.02s --benchmark_repetitions=5 --benchmark_report_aggregates_only=true --benchmark_out=benchmark-results/operators/gemm/20260923T103216Z_3d36700d_DESKTOP-54H5MMI_candidate/results.json --benchmark_out_format=json`
- 结果：median `real_time`，prepared plain Linear reference 对照 AVX2 bpanel candidate；candidate 是直接隔离注册 descriptor benchmark，尚未成为 global 默认 kernel。

| mode | shape | plain reference | bpanel candidate | candidate CV |
|---|---|---:|---:|---:|
| hot | M=1, K=4096, N=4096 | 10.47 ms | 3.64 ms | 4.42% |
| streaming（256 MiB packed working set） | M=1, K=4096, N=4096 | 11.57 ms | 3.71 ms | 2.13% |
| hot | M=16, K=4096, N=4096 | 176.57 ms | 7.82 ms | 5.42% |
| streaming（256 MiB packed working set） | M=16, K=4096, N=4096 | 177.33 ms | 7.89 ms | 6.50% |

Cold packing：`N=4096,K=4096` median 66.83 ms，packed size 64 MiB（amplification 1.00×，1.97 GB/s effective read+write）；`N=4096,K=768` median 7.92 ms，logical size 12 MiB、packed size 16 MiB（1.33×，3.64 GB/s）。benchmark setup 的 8 次交错短样本给出 break-even estimate：M=1 约 9 次、M=16 小于 1 次；这些数字仅作诊断，不是 promotion 门禁。

- raw：`benchmark-results/operators/gemm/20260923T103216Z_3d36700d_DESKTOP-54H5MMI_candidate/results.json`
- 结论：**Needs More Data**。本次在 WSL2 运行，case 间 CV 约 2–12%，且没有当前同实现进程噪声 floor、KC=256 对照或完整端到端 Generate 数据；K=768 的 1.33× padding 已验证，其他形状放大率需按真实模型继续检查。保持 identity descriptor 默认，KC512 仍是候选命名，不据此宣称性能收益。

## PackingLayout 枚举身份迁移

- commit：`46627feb7c42`（dirty，含已有 include 间距修改）。
- 命令：`cmake --build build --target AetherMind aethermind_unit_tests aethermind_benchmark -j 8`；单测先运行 `--gtest_filter=KernelRegistry.RegisterRejectsUnknownPackedLayout`，再运行 PackingRecipe / KernelRegistry / CpuBackend / CpuWeightPrepacker / PackedWeightCollectionOwnership / WeightPacking / PackingRequestResolution / ExecutionPlanBuilder / ExecutionPlanImmutability / ExternalReadRequirements / ExecutableModel / LoadAndPrepareExecutableModel / DirectPrefillDecode / InferenceSession 与 CPU packed consumer 的聚焦 filter（252 例）。
- smoke 命令：`./build/tests/benchmark/aethermind_benchmark --benchmark_filter='^(BM_LinearPackedBpanelHot/M:1/K:4096/N:4096|BM_WeightPackingCpuIdentity/N:4096/K:4096|BM_WeightPackingCpuBpanel/N:4096/K:768)$' --benchmark_min_time=0.01s --benchmark_repetitions=1`，JSON 与完整输出归档在 raw 目录。
- 结果：三类目标构建成功；252/252 测试通过，含两种布局的 production-path 数值/尾部 padding、生命周期与 tiny Llama Prefill→Decode/稳态零分配验证。三个 smoke 用例成功：registered/prepared B-panel Linear 的 packed size amplification=1；identity 的诊断 recipe 名和 amplification=1 保持；B-panel N=4096/K=768 的 12 MiB logical → 16 MiB packed 与原字节公式一致。枚举与视图使用同一布局身份，未知值在边界拒绝。
- 输出复核：第一次检查脚本错误地要求 prepared case 带 recipe label；基准本身成功，prepared label 实际为 kernel/cache_mode。按各 case 的既有标签合同复核原始 JSON 通过；未修改实现或重跑取样。复核信息保存在 `validation.json`。
- raw：`benchmark-results/operators/gemm/20261009T024252Z_46627feb7c42_54h5mmi_packing-layout-enum/`（`metadata.json`、`smoke.json`、`smoke.log`、`validation.json`）。
- 结论：Accepted（布局身份/正确性迁移）。单次短 smoke 仅验证接通与标签，不作性能改善、回退或 priority 调整结论；tile、padding、物理字节格式、alignment 与 ISA policy 保持。

## PackedWeightCollection 入库边界修复

- commit：`3836d79cffd8`（dirty，含本次修复与回归测试）。
- 命令：`cmake --build build --target aethermind_unit_tests -j 4`；先运行 `--gtest_filter=PackedWeightCollectionOwnership.InsertRejectsUnspecifiedLayoutWithoutBindingSource`，再运行 `--gtest_filter='PackingRecipe.*:KernelRegistry.*:CpuWeightPrepacker.*:CpuIdentityPackedWeight.*:CpuBpanelPackedWeight.*:PackedWeightCollectionOwnership.*:ZeroDimensions/PackedWeightCollectionZeroSize.*:WeightPacking.*:PackingRequestResolution.*:CpuGemmPackedB.*:CpuQkvLinearPackedB.*:CpuGateUpLinearPackedB.*'`。另对 collection 实现与对应测试启用 `-fsanitize=undefined -fno-sanitize-recover=undefined`，编译和运行命令见 raw `metadata.json`。
- 结果：构建成功，84/84 聚焦测试通过，包含真实 CPU prepack 与 registered B-panel consumer；18/18 collection UBSan 测试通过，无 sanitizer 诊断。覆盖不同位置的零维度、零维度后的负维度、元素数与字节数溢出、scalar/不足存储，以及 `kNone` 拒绝后集合仍可绑定其他 source。
- raw：`benchmark-results/operators/gemm/20261009T044846Z_3836d79cffd8_54h5mmi_packed-weight-boundaries/`（`metadata.json`、`patch.diff`、`focused.log`、`ubsan.log`）。
- 结论：Accepted（入库正确性修复）。本次修改限于准备期校验；性能未测量，无 kernel priority 调整。

## MakeRowMajorView stride 溢出拒绝

- commit：`3836d79cffd8`（dirty，含前序入库修复、已有 RawWeightView 头文件改动及本次 stride 修复）。
- 命令：`cmake --build build --target aethermind_unit_tests -j 4`；先运行 `--gtest_filter=WeightPacking.PrepackWeightRequestsRejectsStrideOverflowBeforeBackendCall`，再运行 `--gtest_filter='WeightPacking.*:PackedWeightCollectionOwnership.*:ZeroDimensions/PackedWeightCollectionZeroSize.*:PackingRequestResolution.*:CpuWeightPrepacker.*'`。另对 collection 实现与 weight-packing 测试启用 `-fsanitize=undefined -fno-sanitize-recover=undefined`，运行 `--gtest_filter='WeightPacking.*Stride*:WeightPacking.PrepackWeightRequestsAcceptsZeroSizedWeights'`；完整编译命令见 raw `metadata.json`。
- 结果：构建成功，57/57 聚焦测试和 4/4 UBSan 测试通过，无 sanitizer 诊断。直接权重与 composite component 的 `{0, INT64_MAX, 2}` 在 backend 打包前返回 `Overflow`，调用次数为 0；`{0, INT64_MAX, 1}` 与正常零尺寸输入仍可打包。
- raw：`benchmark-results/operators/gemm/20261009T055145Z_3836d79cffd8_54h5mmi_stride-overflow/`（`metadata.json`、`patch.diff`、`focused.log`、`ubsan.log`）。
- 结论：Accepted（准备期 stride 正确性修复）。性能未测量，无 kernel priority 调整。

## WeightPackingRequest 统一 components

- commit：`9b5b7ff52376`（dirty，含本次迁移与既有 collection 实现局部修改）。
- 命令：`cmake --build build --target aethermind_unit_tests -j 4`；先运行 `--gtest_filter=WeightPacking.PrepackWeightRequestsRejectsEmptyComponentsBeforeBackendCall`，再运行 `--gtest_filter='WeightPacking.*:PackedWeightCollectionOwnership.*:ZeroDimensions/PackedWeightCollectionZeroSize.*:PackingRequestResolution.*:CpuWeightPrepacker.*:ExternalReadRequirements.*:ExecutableModel.*:LoadAndPrepareExecutableModel.*:DirectPrefillDecode.*:InferenceSession.*:CPUKernelQkvLinear.*:CPUKernelGateUpLinear.*:CPUKernelAddRmsNorm.*'`。另对 request builder、collection 实现和 weight-packing 测试启用 `-fsanitize=undefined -fno-sanitize-recover=undefined`，运行 `--gtest_filter='WeightPacking.*'`；完整编译命令见 raw `metadata.json`。
- 结果：构建成功，126/126 聚焦测试和 27/27 UBSan 测试通过，无 sanitizer 诊断。直接绑定统一为单组件，rank-1 norm、Q/K/V 与 Gate/Up 顺序、tied embedding、backing 生命周期、空批次、零尺寸与溢出拒绝均验证通过；空组件列表在 backend 调用前拒绝。tiny Llama Prefill→Decode 与同步生成符合 scalar oracle，稳态零分配测试通过。
- raw：`benchmark-results/operators/gemm/20261009T063154Z_9b5b7ff52376_54h5mmi_components-only/`（`metadata.json`、`patch.diff`、`focused.log`、`ubsan.log`）。
- 结论：Accepted（请求表示迁移）。删除 `raw_weight` 改变 C++ 请求结构的 API/ABI，调用方须迁移初始化并重新编译；性能未测量，物理布局与 kernel priority 无调整。

## Backend 打包扩展点收敛

- commit：`9b5b7ff52376`（dirty，含 components 迁移与本次 backend 接口修改）。
- 命令：`cmake --build build --target aethermind_unit_tests -j 4`；先运行 `--gtest_filter=BackendWeightPacking.ConvenienceForwardsSelectedRecipeAndInputsToVirtualPacking`，再运行 `--gtest_filter='BackendWeightPacking.*:CpuBackend.*:CpuBackendFactory.*:WeightPacking.*:PackedWeightCollectionOwnership.*:ZeroDimensions/PackedWeightCollectionZeroSize.*:PackingRequestResolution.*:CpuWeightPrepacker.*:ExternalReadRequirements.*:ExecutableModel.*:LoadAndPrepareExecutableModel.*:DirectPrefillDecode.*:InferenceSession.*:CPUKernelQkvLinear.*:CPUKernelGateUpLinear.*:CPUKernelAddRmsNorm.*'`。另对 Backend 协议测试、weight-packing 测试及请求构建/执行实现启用 `-fsanitize=undefined -fno-sanitize-recover=undefined`，运行 `--gtest_filter='BackendWeightPacking.*:WeightPacking.*'`；完整编译命令见 raw `metadata.json`。
- 结果：构建成功，140/140 聚焦测试和 32/32 UBSan 测试通过，无 sanitizer 诊断。三参数便利函数查询并转发所选 recipe，查询失败（含 Unimplemented）在打包前传播；四参数默认实现返回 Unimplemented，显式调用直接虚派发。CPU 实例的三参数调用可见且成功，recipe policy 校验、tiny Llama Prefill→Decode 与稳态零分配测试通过。
- raw：`benchmark-results/operators/gemm/20261009T072256Z_9b5b7ff52376_54h5mmi_backend-pack-entry/`（`metadata.json`、`patch.diff`、`focused.log`、`ubsan.log`，补丁包含新增 Backend 协议测试）。
- 结论：Accepted（打包入口收敛）。packing 仍为可选能力；三参数版本由 virtual 改为 non-virtual 会改变 C++ vtable/ABI，原三参数实现须迁移到四参数入口，并重新编译调用方。性能未测量，物理布局与 kernel priority 无调整。

## Backend 仅保留显式 recipe 打包入口

- commit：`9b5b7ff52376`（dirty，含此前 components/backend 迁移与本次便利重载删除）。
- 命令：`cmake --build build --target aethermind_unit_tests -j 4`；先运行 `--gtest_filter=BackendWeightPacking.ExplicitPackingForwardsRecipeAndInputsToVirtualImplementation`，再运行 `--gtest_filter='BackendWeightPacking.*:CpuBackend.*:CpuBackendFactory.*:WeightPacking.*:PackedWeightCollectionOwnership.*:ZeroDimensions/PackedWeightCollectionZeroSize.*:PackingRequestResolution.*:CpuWeightPrepacker.*:ExternalReadRequirements.*:ExecutableModel.*:LoadAndPrepareExecutableModel.*:DirectPrefillDecode.*:InferenceSession.*:CPUKernelQkvLinear.*:CPUKernelGateUpLinear.*:CPUKernelAddRmsNorm.*'`。另对协议与 weight-packing 测试及相关构建/执行实现启用 `-fsanitize=undefined -fno-sanitize-recover=undefined`，运行 `--gtest_filter='BackendWeightPacking.*:WeightPacking.*'`；完整编译命令见 raw `metadata.json`。
- 结果：构建成功，137/137 聚焦测试和 29/29 UBSan 测试通过，无 sanitizer 诊断。代码只保留带 recipe 的四参数 `PackWeights`，CPU 不再需要 using 声明；独立 `GetPackingRecipe` 查询保留。显式参数/错误传递、默认 Unimplemented、CPU recipe policy、tiny Llama Prefill→Decode 与稳态零分配验证通过。
- raw：`benchmark-results/operators/gemm/20261009T074302Z_9b5b7ff52376_54h5mmi_explicit-pack-only/`（`metadata.json`、`patch.diff`、`focused.log`、`ubsan.log`，补丁包含协议测试最终版本）。
- 结论：Accepted（单一打包入口）。三参数源码调用须改为显式传入 recipe；相对此前单虚入口版本，删除非虚便利函数不再调整 vtable。性能未测量，物理布局与 kernel priority 无调整。

## GEMM 参数统一为 byte 指针与明确精度入口

- commit：`cab0c145`（dirty；源码补丁及 SHA-256 见 raw）。非模板 `GemmArgs` 替代旧 FP32 参数名，A/B/output 统一为 byte 指针、stride 保持元素单位；`RunGemm*` entry 与 reference/optimized 各自数值合同保留。`PackedGemmF32Args` 独立描述 F32 B-panel，边缘切片先按 float 元素偏移再转 byte 地址。
- 命令：`cmake --build build --target aethermind_unit_tests aethermind_benchmark -j 4`；先跑 `--gtest_filter=CpuGemmPackedB.BlockedHandlesMAndNTailsWithoutOverwritingEdges`，再跑 `--gtest_filter='*Gemm*:*MatMul*:*QkvLinear*:*GateUpLinear*:*TinyLlama*:*DirectPrefillDecode*:*HfFixedTrajectory*:*CPUKernelLinear*:*LinearA16*'`。同过滤器运行 Debug ASan/UBSan（`ASAN_OPTIONS=detect_leaks=0 UBSAN_OPTIONS=halt_on_error=1`）；完整命令、构建日志与 XML 见 raw。
- 结果：Release **302/302 通过**；ASan/UBSan **291 通过、11 skip、0 失败**，无地址/UB 诊断。11 项为 sanitizer 下既有 malloc-interposer 不兼容测试，Release 均已通过；本轮未启用 LSan。覆盖 plain/packed、M/N/K tail、strides/guards、zero-size、fallback、fused consumers、HF/tiny-model Prefill/Decode/Generate 与 Release Decode 零分配。
- 构建纠正：首次 Debug 链接发现适配层的 `TensorView::data<std::byte>()` 请求了未支持的 dtype 映射；改用无类型 `data()` 的 byte cast 后，Release 与 Debug 均重新构建并完成上述回归。初次失败日志与源码快照保留。
- benchmark smoke：`--benchmark_filter='^(BM_GemmF32(Reference|ScalarOptimized|Avx2Fma).*M:1/K:33/N:31|BM_LinearPreparedHot/M:1/K:33/N:31|BM_LinearPackedBpanelHot/M:(1|16)/K:4096/N:4096)$' --benchmark_min_time=0.01s --benchmark_repetitions=3`；8 组 × 3 repetitions 完成，独立正确性守卫全部通过、无 error。包含 direct reference/scalar/AVX2 诊断、真实 prepared Linear 与 B-panel candidate。默认 affinity、单线程；未做交错 A/B，不据此判定性能变化。
- raw：`benchmark-results/operators/gemm/20261117T021356Z_cab0c145_54h5mmi_gemm-byte-args/`（metadata/checksums、源码补丁、构建/测试日志、XML、benchmark JSON；本地 gitignored 留存，无远端 retention）。
- 结论：**Accepted（参数合同迁移与限定正确性回归）**。内部参数类型及 F32 primitive 的 C++ 符号发生变化，引用内部头的调用方须重新编译；不新增精度入口，不改变 packing bytes、recipe、线程、资源所有权或 production priority，不作性能收益结论。

## Scalar N-contiguous 的 K-panel 调度与连续 N 遍历

- commit：`cab0c145c845`（dirty；进入任务前已有 byte 参数迁移及其他修改，分别保存在 raw 的 `initial-worktree.patch` / `initial-status.txt`；最终源码、二进制及校验和亦保留）。
- 实现：K-contiguous 算法保留；N-contiguous 独立使用 `NC=128, KC=128`，在同一 K panel 内处理相邻 N 块，保持升序 K 的 FP32 accumulator，首 panel 不读原输出。一个 N 块可覆盖输出时不分割 K；多行且 `N<=64,K<=128,rhs_k_stride<=64` 时使用轻量 4 列路径。固定 accumulator 暂存最多 2 KiB，无 heap/workspace、intrinsic、线程或执行期 autotuning。
- 命令：`cmake --build build --target aethermind_unit_tests aethermind_benchmark -j 4`；`TMPDIR=/tmp ./build/tests/unit/aethermind_unit_tests --gtest_filter='*Gemm*:*MatMul*:*CPUKernelLinear*'`。性能命令由 raw 中 `sweep.sh`、`shortlist.sh`、`paired.sh` 保存；最终 `paired.sh` 为独立进程 A₁/B₁/B₂/A₂，`--benchmark_min_time=0.1s --benchmark_repetitions=5`，默认 affinity、单线程。baseline 使用修复前 scalar，最终 candidate 为 `candidate-tiny/`；loader 路径与二进制 SHA-256 已核对。
- correctness：Release **183/183 通过、0 skip**，覆盖 M/N/K 边界、NC/KC 尾块、padded/unaligned views、NaN 原输出覆盖写、输入与输出 padding guards、跨 K panel 的抵消次序、重复调用、零尺寸、AVX2 fallback 与直接 scalar 稳态零 malloc。prepared Linear hot/tail 与 streaming smoke 共 2 组 × 3 repetitions 通过，实际 resolve 仍为 `cpu::linear_f32_w32_reference`；该 smoke 不执行新 scalar 路径，不作为其生产收益证据。
- 调参过程：保留仅增大 NC 的初版，以及 `NC∈{16,32,64,128} × KC∈{32,128,512}` 共 12 组诊断数据；每组 8 个 shape、3 repetitions。随后对 3 个候选及旧实现复测 13 个 shape、5 repetitions。`NC32/KC32` 对部分大 M=1 用例较快，但对 small/generic-M 和小工作集不均衡；选择 `NC128/KC128` 作为本机较均衡的静态候选。初版宽暂存对 `M=2,K=32,N=33` 产生额外开销，故增加 tiny 多行分支；初版 AB 与失败/撤销实验全部留存，后段曾与增量 build 重叠，不用于最终数值。最终 32 组 shape/layout 完整重新采集，保留每侧 2×5 个 raw repetitions。
- 结果：下表为每进程 5 次 `real_time` 的 median，再取两进程 median 的 median；时间单位 ms。全部是同布局、同 shape 的旧/新实现比较，logical GB/s 不代表 DRAM traffic。

| layout | M / K / N | baseline | candidate | baseline/candidate |
|---|---|---:|---:|---:|
| N-contiguous | 1 / 4096 / 4096 | 41.725 | 4.609 | 9.05× |
| N-contiguous | 4 / 4096 / 4096 | 77.215 | 8.761 | 8.81× |
| N-contiguous | 8 / 4096 / 4096 | 161.819 | 17.329 | 9.34× |
| N-contiguous | 16 / 4096 / 4096 | 186.619 | 20.471 | 9.12× |
| N-contiguous | 1 / 4096 / 512 | 1.681 | 0.231 | 7.29× |
| N-contiguous | 1 / 1024 / 4096 | 2.901 | 0.629 | 4.61× |
| N-contiguous | 16 / 512 / 512 | 0.274 | 0.216 | 1.27× |
| N-contiguous | 1 / 1024 / 4093 | 1.687 | 0.708 | 2.38× |
| N-contiguous，stride=N+13 | 1 / 4096 / 4096 | 21.093 | 4.702 | 4.49× |
| N-contiguous，stride=N+13 | 4 / 4096 / 4096 | 54.340 | 9.740 | 5.58× |

- tiny 检查：`M=2,K=32,N=33` 最终 baseline/candidate 为 0.148/0.137 µs；只用于确认轻量分支移除了初版设置开销，不将百分比级差异作为可信收益。`M=4,K=129,N=65` 为 2.535/1.903 µs。
- 控制组与限制：6 个 K-contiguous 控制 case 的 A₁→A₂ 自比最大变化为 **35.26%**；最终 K-contiguous `M=16,K=4096,N=4096` 为 53.115/61.544 ms（+15.87%），不能隐去或宣称全部 shape 零回退。补充检查确认 MR=1/2 的 K-contiguous helper `.text` 字节一致；generic-M 主函数的自动向量化生成代码有变化。使用仅含 primitive 的共享对象，在同进程、相同数据、guest CPU 2 上交错 12 对调用，该 generic-M case 为 53.116/54.175 ms（+1.99%，命令与明细见 raw）。两种协议不一致，该组仍需裸机复核；guest affinity 不能保证宿主核类别。此处未建立新的逐组可信噪声 floor，5% 不作自动通过/回退判据。
- 诊断边界：反汇编包含 compiler-generated SSE，未建设 strict non-SIMD 变体；malloc interposer 与符号检查均未发现新 heap 调用。WSL2 的 `perf` 缺少匹配 kernel 工具，未获得 PMU/TLB/DRAM 计数。补充交错 harness 初次同时加载两份完整引擎库时发生 SIGSEGV，该实验失败、无 kernel 结论；之后改为仅 primitive 共享对象、共用单份引擎依赖，成功完成交错测量。未采集新 scalar 的 streaming、跨机器或端到端 token 数据。
- raw：`benchmark-results/operators/gemm/20261117T052606Z_cab0c145c845_54h5mmi_scalar-n-contiguous/`（source snapshots、初始/最终 patch、完整 sweep、最终 `final-*.json` / `final-paired-summary.txt`、183 项测试 XML、prepared smoke、反汇编、交错 harness、context 与 SHA-256；本地 gitignored 留存，无远端 retention）。
- 结论：**Accepted（限定实现与正确性修复）；Needs More Data（生产性能门禁）**。大 N/small-M 的完整 K 跨步扫描已改为 panel 内连续 N 遍历，本机诊断显示明显改善；NC/KC 与 tiny 阈值不是跨平台最优值。生产 descriptor、priority、packing bytes 与资源合同不变；不得把这些 microkernel 数据转为端到端收益或 production promotion 依据。


## CPU-03 FP32 GEMM 生产闭环与布局 promotion 决策

- 身份：baseline 保存于 `cab0c145` + 当时 GemmArgs 工作树；candidate 为 `e502fe11` + F32 cold-driver 修正。全量源码补丁、逐文件/二进制 SHA-256 见 raw `qualified-identity.json`、`baseline/identity.json`、`candidate/source.patch`。测量时 HEAD 已是 e502fe11，官方 baseline collector 以该 HEAD + 恢复旧源码的差异表达同一旧树，不能仅看 commit 判断实现相同。
- 机器/配置：本文件头的 Core Ultra 9 285H / GCC 14.2 / WSL2；Release，单线程，affinity=`{2}`（不推导物理核类别），default effective ISA；无 AVX-512。A/B 各用匹配其头文件的测量程序与独立保存的库，`LD_LIBRARY_PATH='$ORIGIN'`；4 对独立进程交错 A/B（AB/BA/AB/BA），Google Benchmark 每进程 3 repetitions（模型报告另按下文 5 repetitions），保存全部原始值。表中为进程内 median 再取 4 进程 median，单位 ms；`hot` 为复用一份权重，不代表超过 LLC 的工作集驻留 L3，streaming 工作集 256 MiB。
- 正确性/平台：最终 Release 聚焦集 **935/935**（含 C ABI 与 glibc malloc 注入）；原长上下文 ASan/UBSan 集 **795 pass / 33 skip / 0 fail**，覆盖 W16/KV16/BF16 A16 的冻结 2048 门禁；F32 cold 参数修正后的适用回归 **562 pass / 16 skip / 0 fail**。LSan 未启用。额外 ASan C ABI 扩围曾有 13 项 `MallocInterposerAvailable()==false` 前置失败，原始失败保留，不计作通过；这 13 项由 Release 实际验证，适用 sanitizer 集明确排除它们。
- ISA 变体：AVX2/F16C 均编译禁用，191 项中 187 pass、4 个 native 专用项 skip；AVX2 开启/F16C 禁用，189 pass、2 个 F16 native 专用项 skip。该证据是在本机执行编译 fallback，不冒充物理无 AVX 主机验收。

| 精度 / layout | Decode M=1 baseline → candidate | 倍数 | Prefill M=16 baseline → candidate | 倍数 |
|---|---:|---:|---:|---:|
| F32 / plain | 10.135 → 2.408 | 4.21× | 164.483 → 8.675 | 18.96× |
| F32 / identity | 10.600 → 2.168 | 4.89× | 167.358 → 7.691 | 21.76× |

模型测量使用 CPU-01 冻结的 tiny MHA untied 几何（hidden 16 / intermediate 64 / vocab 32000 / 2 层 / context 2048）及同源 retained-W16 checkpoint：F32 为 `.models/inference-numerical/mha-untied/model`，F16/BF16 为 `.models/kv16-acceptance/mha-near-limit-wf16|wbf16`。prompt 为 128 个固定 IDs、max_new_tokens=4、KV=F32、warmup=1、repetitions=5；每策略/preset 有 4 对进程，48 份官方报告与 24 份同 workload 比较全部校验通过，token 轨迹一致。内部 Execute 与公开 Generate 边界分开；本表不属于跨精度 A/B、不验收冷文件缓存启动，也不代表 7B/真实大模型质量或吞吐。主要收益来自原默认 scalar/reference 被共享优化 engine 替代，不能归因为“16-bit 必然更快”。

| 策略 / preset | 内部 Prefill baseline → candidate | 内部 3 Decode 合计 baseline → candidate | 公开 Generate baseline → candidate | Generate 倍数 |
|---|---:|---:|---:|---:|
| f32-o1-plain | 32.628 → 11.714 | 0.947 → 0.676 | 35.875 → 14.998 | 2.39× |
| f32-o2-packed | 51.865 → 9.616 | 1.332 → 0.510 | 56.527 → 11.659 | 4.85× |

- cold dispatch：初始纯 SIMD descriptor 在 M=1/K<8 的 F32 小形状出现显著回退，原始探索保留。最终 binding 冻结 `LinearA32W32KernelArgs + driver`，小形状/不适用布局使用原独立 Linear reference，执行期只调用该已冻结函数。最终 4 对进程的 M1/K1/N3、M1/K7/N5、M8/K7/N19 回退大多处于进程噪声范围；不对纳秒级边界强设全平台百分比阈值。M1/K33/N31 仍稳定改善。
- 注册合同：`RegistrationKey` 加入 exact `{layout, alignment}`，同一 selector/ISA 的 identity 与 B-panel 可共存；相同 exact recipe 仅更换 name/priority 仍判重复。没有改变注册锁/冻结同步策略。F32 scalar 与 reference 函数独立；reference 保留作 oracle/兼容 fallback，不用修改 oracle 来制造优化收益。

| B-panel / identity 对照，K=N=4096 | identity | B-panel | B-panel / identity |
|---|---:|---:|---:|
| compute-only hot Decode | 2.140 ms | 3.616 ms | 1.690× |
| compute-only hot Prefill M16 | 7.929 ms | 6.778 ms | 0.855× |
| compute-only streaming Decode | 2.306 ms | 3.717 ms | 1.612× |
| cold packing（分配/释放包含） | 14.416 ms | 47.479 ms | 3.294× |
| pack+bind+1 Decode+release | 16.153 ms | 39.073 ms | 2.419× |
| pack+bind+16 Decode+release | 47.319 ms | 91.113 ms | 1.926× |
| pack+bind+1 Prefill+release | 21.688 ms | 41.172 ms | 1.898× |
| pack+bind+16 Prefill+release | 146.462 ms | 144.578 ms | 0.987× |

- 上表每边 4 个独立进程、每进程 3 repetitions，均包含独立数值 guard。compute-only 的 M16/M64 Prefill 有局部改善，但 Decode 稳定慢 61%–69%；packing-inclusive 在 1 次调用下明显不利，16 次 Prefill 也只落在噪声区间。冷 packing 的两个 source generator 虽不同，均做等字节纯拷贝/重排；最严格的 inclusive 对照在同一 helper、相同数据上完成。
- **Rejected（全局 B-panel promotion）**：identity optimized priority 20，B-panel candidate 10。resolve 尚无 concrete shape，而当前模型共用 Prefill/Decode recipe；不为局部 Prefill 收益默认复制全模型双布局。B-panel 的 existing numerical/composite-slice 覆盖保持，KC256 与 B-panel 整模型质量/性能未因本表自动验收。
- instrumentation 纠正：首次 cold packing 发现两个匿名函数注册同名 Identity benchmark，聚合器拒绝该批（status=rejected-instrumentation），8 份原始进程输出保留。删除重复入口，复用既有 canonical identity packing benchmark后重采；未把歧义数据混入上表。此前 B-panel compute 的旧测量 binary 仍独立保留。
- 固定栈：F32 plain/identity blocked 单函数 `-fstack-usage` 实测 131584 B；该成本与 caller frames 均不同于 tensor workspace/payload。没有新增线程或全局 autotuner。
- raw：`benchmark-results/operators/gemm/20261117T084348Z_cab0c145_54h5mmi_cpu02-03/`；`qualified-identity.json`、`packing-instrumentation-cleanup.json`、各 phase 原始 JSON/log、model report/comparison、源码快照/二进制、stack-usage 与验证 XML 全部保留。命令见采集脚本与各 `commands.json`；本地 gitignored，无远端 retention。
- 结论：**Accepted（CPU-03 identity/scalar/AVX2 生产闭环）**；**Rejected（B-panel 全局提升）**；fusion 自身收益与其他机器/ISA 仍按 Needs More Data/not-run 解释。不以 tiny fixture 代替 7B 产品质量、内存或性能验收。

## K-contiguous scalar 复用单行模板

- commit：`33de2046460a`（工作树 dirty）。`M=1` 和多行 driver 的单行尾块共用 `RunKContigRowBlock<1>`，保持 4 列分块、奇数 K 处理、升序 FP32 累加和覆盖写。
- 构建与 correctness：`cmake --build build --target aethermind_benchmark aethermind_unit_tests -j 4`，Release 下 `--gtest_filter='*Gemm*:*Linear*:*MatMul*'` **539/539 通过**。同进程对照的 11 组输入逐元素比较，旧版与最终版输出相等。
- 性能诊断：`collect.sh` 测量 19 组 direct hot case，旧/新两个独立进程各 5 次 repetitions，顺序 A₁/B₁/B₂/A₂。GCC 14.2 将直接调用共享 `RunRowBlock<1, true>` 的尝试生成了独立函数调用和不同的内循环，`1/1024/4093` 与 `1/128/64` 在该轮的延迟中位数分别增加约 46% 和 43%。最终仅在 K-contiguous 行块调度上保留内联，使编译器能看到 `first_row=0`。两组复测中位数分别为 1.113/1.040 ms 和 1.846/1.595 μs。其余组存在波动，例如 `1/4096/6144` 慢 17.2%，同一候选的两进程相差 25.9%。
- 同进程复核：`interleaved.sh` 将同配置的两个 primitive 放在同一进程下交替执行，每组 10 对，数据与输出缓冲相同。最终版的 8 个单行 K-contiguous 用例，成对延迟差的中位数为 −6.1% 至 +2.3%。两种采集方式对部分形状仍有差异，生产性能门禁维持 Needs More Data。
- Prepared Linear smoke：用 `CpuFeaturePolicy` 屏蔽 AVX2，经实际 prepare/bind/execute 解析到 `cpu::linear_f32_w32_scalar`。旧版与最终版的 `1/33/31` hot 均通过原 `1e-5` guard，`1/4096/4096` streaming 均触发该 guard。临时 harness 使用 direct scalar 已有 `1e-4` 容差后，两组各 3 次重复均通过。原 guard 失败记录保留，仓库 benchmark 的容差保持原值。
- raw：`benchmark-results/operators/gemm/20261118T023144Z_33de2046460a_54h5mmi_kcontig-single-row-dedup/`，包含两轮 direct 采集、源码快照、反汇编、同进程对照、prepared smoke 与测试 XML。本地 gitignored。

## AVX2 临时 panel、单行 GEMV 与同型 A16 blocking

- 基线为 `bacdaca9afb2` 加实施前已有工作树差异。数据使用本机 Release、单线程、`taskset -c 2` 和 default effective ISA。保存每个阶段的源码差异、共享库、测量程序及 SHA-256。`measure.py` 运行 4 对 AB/BA 交错独立进程、每进程 3 repetitions、`--benchmark_min_time=0.02s`。以下取进程中位数的中位数，包含 prepared driver 调用。streaming 对照轮转 256 MiB 权重。`perf` 缺本 WSL2 kernel 对应工具，硬件 PMU 数值未采集。
- 幅值分链与 direct A 分别对照。FP32 仅改 SIMD 转置的早期候选在代表形状上没有稳定收益，最终加入 direct A 和跨完整 M tiles 的 B panel 复用。W16/A32 的 Prefill 保留原 `KC=512` 和 `MB=48`，本轮测独立 B panel 转置。Decode 实验以已有转置的 driver 为基线，只比较单行幅值归约分链。A/A control 中部分短 K 形状的中位数差约 9%，纳秒级变化仅作观察。

| Prepared Linear | M / K / N | 基线 → 候选（ms） | 证据 |
|---|---|---:|---|
| FP32 plain Prefill | 64 / 4096 / 4096 | 27.575 → 21.740 | `f32-direct-a-ab.csv` |
| FP32 identity Prefill | 64 / 4096 / 4096 | 25.623 → 21.155 | 同上 |
| FP16 权重 / A32 plain Prefill | 16 / 4096 / 4096 | 15.633 → 8.475 | `transpose-ab.csv` |
| BF16 权重 / A32 plain Prefill | 16 / 4096 / 4096 | 15.666 → 8.349 | 同上 |
| FP16 权重 / A32 identity streaming Decode | 1 / 4096 / 4096 | 2.545 → 1.489 | `w16-decode-ab.csv` |
| BF16 权重 / A32 identity streaming Decode | 1 / 4096 / 4096 | 2.579 → 1.487 | 同上 |
| 同型 FP16，FP16 output | 16 / 4096 / 4096 | 49.394 → 8.799 | `a16-ab.csv` |
| 同型 BF16，BF16 output | 16 / 4096 / 4096 | 55.581 → 9.238 | 同上 |

- 同型 A16 的阻塞对照还含 F32 输出、`M=9/49, K=N=513` 和 LM head `128/16/32000`。独立 FP64 oracle 由已存储的 dtype 解码，窄输出以对区间两端做同 dtype 舍入验证。FP32 `M=16` 多数组进程区间重叠。W16 QKV/GateUp、plain/packed、短 K 及调整前后的观察值保留在 raw 文件。
- 模型 A/B 使用 `measure_models.py`，从固定 tiny Llama checkpoint 走真实 Load、Compile、Prepare、内部 ExecutionPlan 和同步 Generate。每种同精度、同 preset 的 4 对交错进程各完成 1 次 warmup 与 5 次测量。对照组覆盖 FP32、FP16/BF16 权重 A32、BF16 A16，含 O1/plain 和 O2/identity-packed。每轮核对报告 schema、同步 Generate 与内部执行轨迹、相同 workload 的输出 token IDs。模型权重、prompt、编译配置与全部值见 `model-ab-direct-a/` 及最终复采记录。
- 定量栈开销以 Release `-fstack-usage` 记录为准。FP32 blocked 单函数为 33216 B，原 CPU-03 记录为 131584 B。同型 FP16/BF16 blocked 单函数为 156160 B，另有上层调用帧。工作区使用固定栈缓冲，无额外模型 artifact 或运行期堆分配。
- Release 聚焦集 653/653 通过，含 FP32、W16、BF16 A16/KV16、冻结 near-limit 数值预算与 Decode malloc-family 回归。ASan/UBSan 共 621 项通过、2 项跳过、0 项失败，禁用 LSan，单独排除依赖 malloc interposer 的测试。新增测试覆盖跨 K-panel 只舍入一次、M/N/K 尾块与未对齐地址，以及 BF16 极端输入触发全量 reference 回退。
- ASan 首轮的 BF16 回退案例触发 SIGILL。反汇编证明 GCC 选择了 AVX-512 编译单元中弱链接的 `LoadA16Element`，其 ASan 栈清理包含 EVEX `vmovdqu8`。A16 helpers 改用内部链接后，通过隔离复现与聚焦集复验。ISA fixture 同步补齐 W16 两个 optional TU 的 flags 和宏校验。AVX2 ON/F16C OFF 的 prepare/bind/execute 探针验证 FP16 reference、BF16 AVX2，选择身份和数值均通过。
- AVX2/F16C OFF 构建复验 234 项通过、6 项依 ISA 跳过。Release 与上述两类非默认构建的 ISA flags 检查均通过。
- 最终共享库以 `final/source.patch`、`final/sha256.txt` 定位。以同一 benchmark 程序驱动两侧共享库，`final-prepared-ab.csv` 的 `M=16, K=N=4096` W16/A32 Prefill 分别为 FP16 15.175→9.068 ms、BF16 15.450→8.734 ms。对应 identity streaming Decode 为 2.558→1.592 ms、2.587→1.621 ms。同型 A16 窄输出 Prefill 为 FP16 46.919→9.942 ms、BF16 52.351→8.869 ms。FP32 `M=64, K=N=4096` 首轮复采区间重叠，再次复采从 28.388→23.653 ms 且进程区间分离。FP32 `K=N=512` 与同型 A16 `M=8` 的最终多轮结果有波动，性能门禁保持 Needs More Data。
- 最终模型复采的 BF16 A16 O1/plain Generate 从 45.051→31.848 ms，两个进程区间分离。BF16 A16 O2/identity 及 FP32、W16/A32 的 tiny Generate 区间重叠。本次短 FP32 O2 内部 Decode 的中位数偏差复现为约 +20%，同实现 A/A 的偏差约 +25%。补做 64 个 Decode step 后，内部 Decode 为 0.077→0.084 ms/token，公开 Generate 为 13.773→13.968 ms，双方进程区间重叠。短 Decode 偏差仍归 Needs More Data。所有同 workload 的 token 轨迹一致。
- 结论为 Accepted（WSL2 限定的 W16/A32 Prefill/Decode、A16 Prefill 与 FP32 代表性长 Prefill）。保持现有 recipe、ISA priority 与单线程执行，原生 AVX-512/AMX、代表规模模型、更多 KC/MB 组合与裸机 PMU 保留独立验收。原始记录位于 `benchmark-results/operators/gemm/20261118T063844Z_bacdaca9afb2_54h5mmi_cpu-panel/`，含命令、源码快照、样本、失败日志及其复验。

## W16/A32 长 Prefill panel 复用与 Decode 带宽对照

- 基线为 `bacdaca9afb2` 加本轮开始前的工作树差异，候选基于同一配置与源树。四组独立进程交错 AB/BA，每进程 3 repetitions，`taskset -c 2`，Release，已注册的 prepared Linear 路径。使用同一个 benchmark 程序驱动基线和最终共享库，oracle 与权重准备均在计时外。所有身份、命令和原始数据位于 `benchmark-results/operators/gemm/20261118T091318Z_bacdaca9afb2_54h5mmi_w16-reuse/`。
- 长 Prefill 采用 direct A，每个 K panel 中同一 B tile 复用至多 256 行。与旧 48 行相比，`M=512` 的同一 B tile 从 11 次 widening/transpose 降到 2 次。256 行将当次 K panel 的逻辑 A 元素量限制在 512 KiB。实际地址跨度由输入 stride 决定。有界 scratch 仍在栈上，GCC `-fstack-usage` 的函数帧为 32992 B，packed-A 分支为 131296 B。最终仅当完整 M 行数大于 48 且 K 至少为 512 时使用 direct A。
- 首 K panel 直接写 C 独立于 B panel 复用比较。用寄存器中的 +0 保留原加法语义。候选的相关 prepared 中位数为 −5.2% 至 +2.5%，未形成跨形状的稳定收益，保留原清零与累加实现。原始数据见 `overwrite-ab.csv`。
- 单核读取对照用 `g++ -O3 -std=c++20 -mavx2 -DNDEBUG read-bandwidth.cpp` 编译，`taskset -c 2` 扫描 256 MiB 已预触碰缓冲并核对 checksum。四进程的中位数为 19.93–21.37 GB/s。相同 affinity 下，FP16/BF16 权重的 identity streaming Decode 每次读取 32 MiB 逻辑权重，基线 A/A 各边的中位数为 1.50–1.60 ms，折合 20.9–22.4 GB/s。该量级比较支持保留现有 Decode kernel。测量取决于本机 WSL2 与访问模式，从逻辑吞吐无法反推物理 DRAM 带宽。
- 初版 direct A 对 K 无下限。512-token tiny Llama O2 复测中，FP16/BF16 W16/A32 内部 Prefill 从 38.625/37.064 ms 增至 59.868/54.772 ms。该模型的 LM head 为 K=16、N=32000，重排 B 的成本低，C 约占 62.5 MiB。此组未达门禁，候选、原始数据和失败结果保存在 `final/` 与 `model-long-ab-final/`。最终增加 K 下限，重新比较实际模型与 prepared 短 K 边界。
- 最终 Release 聚焦集 560/560 通过，ASan/UBSan 聚焦集 251/251 通过，LSan 关闭。用例覆盖 48 和 256 行分界、K/N 尾块、padded stride、非对齐权重与全输出回退。Release ISA flags 校验通过。禁用 F16C 的构建经 `M=53, K=521` 的真实 prepare/bind/execute 探针验证，FP16 走 reference、BF16 走 AVX2，输出均为预期值。

最终 prepared Linear 数据来自 `qualified-ab.csv`。各值为进程中位数的中位数，单位 ms。

| Layout / phase | M / K / N | FP16 权重 | BF16 权重 |
|---|---|---:|---:|
| identity Prefill | 64 / 4096 / 4096 | 26.340 → 22.254 | 27.025 → 22.440 |
| plain Prefill，非整除 shape | 53 / 521 / 517 | 0.469 → 0.388 | 0.434 → 0.374 |
| plain Prefill，多 M block | 512 / 512 / 512 | 3.275 → 2.736 | 3.348 → 3.058 |
| plain 短 K 控制组 | 512 / 16 / 4096 | 1.693 → 1.599 | 1.650 → 1.631 |
| identity streaming Decode | 1 / 4096 / 4096 | 1.526 → 1.547 | 1.560 → 1.523 |

代表性 `M=64` 的 Prefill 两种精度进程区间均分离。短 K 与 Decode 对照区间重叠。二进制、源码和 SHA-256 见 `qualified/`。

最终 `model-ab-qualified/` 与 `model-long-ab-qualified/` 各用 4 对独立进程、每进程 1 次 warmup 与 5 次重复，验证 128/512-token tiny Llama、FP16/BF16 权重、O1/O2 的内部 ExecutionPlan 和公开 Generate。全部同 workload 的 token 轨迹一致。加入 K 下限后，512-token O2 内部 Prefill 的 FP16/BF16 中位数分别为 40.259→39.139 ms 和 38.709→42.223 ms，双方进程区间均有重叠，初版的大幅回退未复现。128/512-token 各配置的公开 Generate 区间均重叠。

结论为 Accepted（本机代表形状的 W16/A32 长 Prefill 复用）。tiny 模型端到端加速仍为 Needs More Data。首 panel 直接写 C 保持实验结论，Decode 保留现有 GEMV。

## A16/W16 GEMM driver 提取

- 基线为 `4a048033fcaa` 加迁移前的工作树差异。reference、AVX2、AVX-512 FP16 与 AVX-512 BF16 的计算从 Linear 迁入 GEMM。候选使用同一编译配置与工作树。源码差异、构建命令、可执行文件和 SHA-256 位于 `benchmark-results/operators/gemm/20261119T080832Z_4a048033fcaa_54h5mmi_a16-driver/`。
- Release 聚焦集 582/582 通过，其中包含真实注册与绑定、非单位 K/N stride 及输出 guard、跨 panel 累加和异常回退、BF16 A16 与 FP16 P4-B 的独立 oracle 和近容量 Generate 回归。ISA 编译检查确认 reference 的 `-ffp-contract=off` 与各可选 TU 隔离。禁用 F16C 的构建在本机通过 FP16/BF16 A16 的 prepare/bind/execute 探针，均解析为 FP32-output reference。
- ASan/UBSan 聚焦集 21/21 通过，LSan 关闭。AVX-512 的验证范围为编译与合成能力选核。
- prepared Linear 使用同一 benchmark 程序驱动两侧 Release 共享库，`taskset -c 2`，四对独立进程 AB/BA 交错，每进程 3 repetitions。覆盖同型 FP16/BF16、16-bit 和 FP32 输出，以及 `M=1/16, K=N=4096`。`prepared-ab.csv` 八组的进程中位数区间均有重叠。FP16 窄输出 Prefill 首轮为 8.745→9.840 ms，同实现 A/A 的对应中位数波动约 7.9%，定向复测为 9.518→9.544 ms。验收为本机职责提取和行为回归通过，性能对照未证实稳定变化。

## Scalar K 连续 Prefill 的行块与临时权重块对照

- 比较对象为 FP32 plain/identity Linear 绑定到 scalar driver 后的稳态调用。基线为 `208d76dc` 的 4×4，直接 2×4 候选按两行遍历完整权重。另测了列块优先的 2×4，以及临时权重块的不同列宽。最终实现对 `M>8,K>=32,N>=32` 的完整 32 列，在栈上将最多 128 个 K 元素转为连续列布局，再由全部 M 行复用。最后不足 32 列沿用直接行块。GCC 14.2 的 `-fstack-usage` 报告新函数单帧 16,832 B，含 16 KiB 权重块。
- 使用文件头的机器、编译器与 Release 配置。每个进程固定 guest CPU 2。prepared harness 源自仓库 Linear benchmark，以 `CpuFeaturePolicy` 屏蔽 AVX2，核对 `cpu::linear_f32_w32_scalar` 和 `cpu::linear_f32_w32_packed_identity_scalar` 标签。输入生成周期从 251 改为 61，使本组 K 下的定点乘积及部分和可由 FP32 精确表示，保留原有独立 double oracle 和 `1e-5` 检查。direct benchmark 使用仓库原始输入与误差检查。
- 2×4 与 4×4 在相同 prepared plain hot 输入上的独立进程对为 AB、BA，每进程 3 次。以每进程的中位延迟计算，`M=16,K=N=4096` 的两对分别慢 3.2% 和 3.4%，`M=64` 为快 2.9% 和慢 15.7%。仅缩小行块缺少稳定收益。列块优先的 2×4、固定宽度 4/16/32/64/128 与动态尾块候选只做筛选，原始记录含较慢结果。
- 下表为完整基线库与最终库的 prepared A/B。AB/BA 交错 4 对，每进程预热 0.01 s、最短计时 0.025 s、3 次重复；取各进程 real-time 中位数，再列两侧的中位数。变化范围为四对各自的延迟变化。计时仅包含已绑定的执行，含临时权重转置。streaming 轮换总计 256 MiB 权重。

| Prepared Linear | M / K / N | 4×4 基线 ms | 最终 ms | 配对延迟变化范围 |
|---|---|---:|---:|---:|
| plain hot，面板边界 | 9 / 32 / 32 | 0.00210 | 0.00078 | −67.6% 至 −56.0% |
| plain hot，含 M/K/N 非整齐维度 | 9 / 513 / 517 | 0.523 | 0.190 | −66.9% 至 −61.5% |
| plain hot | 16 / 512 / 512 | 0.941 | 0.279 | −72.6% 至 −66.4% |
| plain hot | 16 / 4096 / 4096 | 56.539 | 21.841 | −63.5% 至 −61.1% |
| plain hot | 64 / 4096 / 4096 | 236.411 | 63.017 | −76.0% 至 −71.6% |
| plain streaming | 16 / 4096 / 4096 | 58.535 | 20.541 | −65.9% 至 −62.6% |
| identity hot | 16 / 4096 / 4096 | 56.832 | 21.644 | −65.8% 至 −56.2% |

- 默认实现的 A/A 另采两对，plain hot 的 `M=16,K=N=4096` 为 −7.9%、+0.3%。小 M 和窄 N 对照有噪声：`M=17,K=4097,N=5` 仍用直接行块，四对 A/B 延迟变化为 −5.9% 至 +63.4%，中位 +7.0%，两对 A/A 为 −5.5%、+9.1%。不据此裁决该控制组的性能变化。相同两个完整库的 direct benchmark 另测两对，每进程 3 次，K 连续 `M=16,K=N=4096` 两对分别下降 66.3% 和 55.3%；N 连续 `M=16,K=N=512` 对照为 +8.5%、−2.0%。
- Release 聚焦集 173/173 通过，含 scalar、Linear 与融合调用方。新增用例覆盖面板准入、跨 K 面板的抵消与 NaN 输出覆盖、剩余 31 列及 padding guard。另用 ASan/UBSan 编译 scalar TU 和独立探针，LSan 关闭；随机有限 FP32 输入的 168 个 padded shape 与升序标量 oracle 相等，输出保护区完整。
- 后续阈值扩展：派发条件由 `M>8` 放宽为 `M>=3`（`K>=32,N>=32` 不变），`M=2` 保留原 4 列路径，因为其 B 只有单次遍历，临时 panel 只增加转置开销。直接 primitive 探针 5 轮交替进程取每轮最小值：K 连续 `M=8,K=4096,N=4096` 27.48→11.31 ms、`M=4,K=4096,N=4096` 13.27→9.04 ms、`M=3,K=4096,N=4096` 10.79→8.13 ms、`M=2,K=4096,N=4096` 6.89→7.41 ms（排除依据）；缓存驻留 `M=8,K=512,N=512` 382.4→149.3 µs、`M=4,K=512,N=512` 189.5→105.8 µs、`M=3,K=512,N=512` 142.1→95.7 µs。该组是审查期间的指示性直接测量，未按 §6.7 归档 raw，不作为生产门禁；prepared Linear 与端到端结论沿用上表。
- 原始目录为 `benchmark-results/operators/gemm/20261124T085913Z_208d76dc_54h5mmi_scalar-prefill/`。包含 `experiment.py build`、`qualify.py run`、`direct.py run`、`verify.py run`、候选源码、最终补丁、构建/测量命令、共享库校验和、每次运行 JSON 与测试 XML。
- 结论为 Accepted（本机覆盖形状的 scalar Prefill 临时权重块）；直接 2×4 替换未采用。端到端 Generate、多机与多线程性能尚未测量。

## Scalar N 连续路径的四行分块

- 决策范围为 FP32 单线程、RHS 的 N 维连续、固定权重复用。基线在 `M=2..8` 使用两行块；候选保留单行入口，多行按 4/2/1 分解。算术顺序与 NC/KC 沿用基线。目标是同一 `M=8,K=N=4096` 的 prepared 延迟稳定下降，同时检查其他受影响的 M、tiny、padded 和分界控制组。
- 基线为 `f8beb464` 加采集开始时已有的 K 连续源码差异，保存于 `base.patch`。候选在此基础上调整 N 连续分派，见 `candidate.patch`。机器与文件头一致。Release，GCC 14.2，guest CPU 2。两侧分别构建完整共享库，由同一可执行文件通过 `LD_LIBRARY_PATH` 加载。
- 通过 CPU feature policy 屏蔽 AVX2，检查解析结果为 plain `cpu::linear_f32_w32_scalar`、已绑定函数为 `RunLinearF32Scalar`。权重逻辑形状为 `[N,K]`，实际 strides 为 `{1,N+padding}`，显式核对绑定后的两个 stride。绑定后先用同一逻辑权重的普通行主序副本与 double GEMM oracle 核对 NaN 预填的全部输出，容差为 `1e-5`。周期 61 的二进制分数使所测范围的乘加可精确表示。预热后单独计时 prepared 执行与 direct primitive。
- 首轮扫描 `M=1..9`，覆盖 `K/N=4096/4096、512/512、32/33、129/65`（最后一组 padding 为 13）。每形状 4 对独立进程，AB/BA 交错，每进程 3 次重复，另有 2 对基线 A/A。`M=8,K=N=4096` 的 prepared 四对延迟变化为 −45.0% 至 −30.1%，direct 为 −43.1% 至 −38.3%。`K=N=512` 的同一 M 在 prepared 首轮的配对中位变化为 −35.3%，其中一对为 +12.2%。
- 下表为大形状 prepared 定向复测。每侧 6 个独立进程，交替 AB/BA，每进程 5 次重复，每次包含 6 次调用。另有 3 对同配置基线 A/A。两侧时间分别为各进程中位数的中位数，延迟变化逐对计算。

| M，K=N=4096 | 基线 ms | 候选 ms | 配对中位变化 | 配对变化范围 |
|---:|---:|---:|---:|---:|
| 4 | 8.378 | 4.980 | −40.9% | −53.3% 至 −27.2% |
| 5 | 12.141 | 9.003 | −27.1% | −29.9% 至 −15.8% |
| 6 | 12.840 | 9.193 | −29.2% | −34.1% 至 −9.8% |
| 7 | 16.130 | 12.935 | −19.6% | −27.4% 至 −9.9% |
| 8 | 16.677 | 9.683 | −40.5% | −47.2% 至 −36.2% |
| 9（控制） | 13.947 | 13.436 | −4.9% | −6.9% 至 +11.2% |

- `M=8` 的 A/A 延迟变化绝对值最大 14.9%。该形状将 B 的逻辑遍历从四次减到两次。两组实现的缓存命中率和 DRAM 流量未采集。控制组 `M=1、2、3、9` 的大形状首轮 prepared 差值均跨零。
- tiny 和 padded 的定向复测同样使用 6 对 A/B、每进程 5 次重复与 3 对 A/A。tiny `M=5` 首轮配对中位数为 +10.2%，复测为 −4.6%；tiny `M=6` 复测为 +11.6%，范围 −10.9% 至 +26.7%，该组 A/A 的绝对变化最大 13.7%。padded 的 `M=4..8` 配对中位数在 −5.1% 至 +4.1% 之间，均有正有负。此次没有观察到足以支持 tiny 单独选核的稳定回退。
- `*GemmScalar*:*CPUKernelLinear*` Release 聚焦集 100/100 通过，覆盖四行块与 1/2 行余数、带 padding 的输入输出、跨 K panel 抵消及 NaN 覆盖写。
- 原始记录位于 `benchmark-results/operators/gemm/20261125T090152Z_f8beb464_54h5mmi_scalar-n-rows/`。`run.sh`、`short.sh`、`large.sh` 包含构建及运行命令；同目录含 harness 源码、进程级 CSV、汇总脚本、源码差异、共享库及校验和、测试 XML。
- Accepted（本机大形状 N 连续 scalar 与 prepared Linear 的四行分块）。小形状性能受测量波动影响，未据此增设阈值；端到端 Generate 与其他平台未测。

## A32W32 AVX2 实现与性能审核

**决策。** 先修复直接 primitive 的空输出合同。性能工作优先验证 K 连续权重的形状分派：同一台机器、同一个 M，改变工作集即可反转两种现有内核的胜负。6×16 的指令选择合理，GCC 14.2 在其热循环中生成了可消除的栈流量，但消除这些指令的 prepared 延迟收益尚不稳定。维持现有 B-panel 候选优先级。本次只交付审核，实验变体在 raw 目录中。

### 实际执行路径与实现核对

| 路径 | 数据布局、指令与循环 | 审核结果 |
|---|---|---|
| 构建与绑定 | x86 可选 TU 单独编译 `-mavx2 -mfma -fno-lto`，排除 unity 合并。CPU 检测含 CPUID、OSXSAVE/XCR0 的 XMM/YMM 状态；descriptor 同时要求 AVX2、FMA。Linear 在 bind 时按实参固定 driver，QKV/GateUp 的对应投影也复用 Linear driver。 | primitive 依赖已校验的 dtype、stride、地址范围、无输出别名以及调用方的 ISA 准入。普通 Linear 可在带 AVX2 标签的 descriptor 内绑定 scalar/reference，单看标签不足以判定执行了 SIMD。 |
| plain / identity，K 连续，M=1 | A 和每个目标权重沿 K 连续，4 个目标共用两次 A 加载，8 条累加链；每次处理 16 个 K，再处理 8 个和不足 8 个。每四列各自做水平归约，不足四列用单目标 dot。 | 合理利用 8 个 FP32 lane。长 K 可摊薄水平归约，短 K 和少列时归约、调用成本占比上升。 |
| 同布局，M=2…8 | 2×4 同算两个输入行和四个输出列。每 8 个 K 做 8 条 YMM FMA，奇行走单行，多余 1…3 列对每行调用 dot。 | Release 热循环 6 条 `vmovups` 加 8 条寄存器 FMA，4 个 B 向量各载一次，两行共享。8 个累加器、2 个 A、4 个 B 同时存活，共 14 个 YMM，主循环无向量溢写。源码注释的“10 个 YMM、memory-operand FMA”与本构建不符。每个行对仍重新扫描整份权重。 |
| 同布局，M≥9 | `K-panel → 16列 → 所有完整偶数行`。KC=512，外部 B 按 8×8 转置写入栈上 32 KiB 的 `[kc,16]` 面板，K 尾逐元素打包。A 直接广播。M 块按 6/4/2 分解，沿 N 的两个 YMM 直接生成 16 个输出，无水平归约。奇行重新读原 B，右侧最多 15 列走行对/点积。 | B 转置由完整 M 块共享，12 条独立累加链与双 FMA 执行能力匹配；M 小、奇行、N 略过整块边界或短 K 时打包和边条代价显著。KC=512 时 6 行 A 占 12 KiB，与 32 KiB B 合计 44 KiB，接近 guest 报告的 48 KiB L1D。容量、相联性与栈流量均影响驻留。 |
| 其他普通布局 | RHS 仅 N 连续时，原生 primitive 委托 scalar；普通 Linear 在 bind 时可直接选 scalar。非单位 A-K/C-N 等布局可进入 reference。 | 语义回退明确。N 连续允许沿 N 原位向量化，是独立优化机会。 |
| 预打包 B-panel 候选 | recipe 为 `[K-panel,N-block,512,16]`，基址 64 B 对齐、末块补齐，校验大小、块数、切片范围。M≤8 的 scan 逐行逐 16 列，两条 YMM 链跨 K 累加。blocked 另用 `48×512` 的 A 拷贝（96 KiB 栈），复用同一 6/4/2×16 核。错位的起始列让整个 blocked 请求转 scan；scan 在首个对齐块前及尾列用标量 double。 | packed scan 对长 K 只有两条链，且会逐行重扫 B。blocked 对正确 recipe 可免在线转置，准备期开销、padding 和 Decode 需共同计入。DupA 的 8 倍 A 展开也是实验路径，均不计入 plain 默认成本。 |

普通 FP32 视图只要求自然 float 对齐。外部 A/B/C 的向量访问使用不要求 32 B 对齐的指令或标量广播，临时面板 `alignas(32)`，16-float 行距及两个 8-float 半行均满足对齐加载。完整 K、N 后才执行相应宽度的访问，剩余量单独处理。K=0 交给 scalar/reference 写正零。blocked 先清零 C 的有效核心，每个 K-panel 局部从零累加，再加回 C，边缘覆盖写；其 FP32/FMA 与 double oracle 按容差比较，归约分组随路径而异。上述实现维持同步单线程和调用栈私有临时存储。[主驱动](../../../../src/backend/cpu/kernels/gemm/gemm_a32_b32_avx2.cpp) · [面板与微内核](../../../../src/backend/cpu/kernels/gemm/gemm_avx2_internal.h) · [点积](../../../../src/backend/cpu/kernels/dot_product/dot_product_f32_avx2.cpp) · [B-panel 消费端](../../../../src/backend/cpu/kernels/gemm/gemm_a32_b32_packed_b_avx2.cpp) · [Linear 绑定](../../../../src/backend/cpu/kernels/linear/linear_entry.cpp)

### 已复现的正确性问题

**高优先级，N=0 的合法空输出可触发未定义行为。** `RunGemmA32W32Avx2Fma` 的两个快速分支均接受 `n>=0`。直接传入有效 A、空 C、`M=2 或 9,N=0,K=16,output_m_stride=3`，A-K、B-K、C-N stride 均为 1。Clang pointer-overflow sanitizer 分别在主驱动第 334、262 行报告对 null 加 12 字节。问题出在构造行地址，空列循环没有写数据也会触发。普通 prepared Linear 的空维度分支已绕开该入口。现有直接测试的 N=0 参数使用默认零 stride，落到回退，遗漏了两个快分支。建议在 native 入口进行任何行指针算术前对 `M==0 || N==0` 返回 OK，覆盖 M=2/9、空指针和非零行距的 sanitizer 回归；同时核对共享分派的 benchmark 候选入口。基线的 56 项聚焦测试通过，额外 UBSan 两例均复现。[内部零尺寸合同](../../../../src/backend/cpu/kernels/gemm/gemm_internal.h) · [现有用例](../../../../tests/unit/backend/cpu/kernels/test_cpu_gemm_avx2.cpp)

### 单核算力、带宽与缓存

Arrow Lake 的寄存器 YMM FP32 FMA 每条完成 16 FLOP。公开指令实测给出约 2 条/周期、链延迟约 4 周期，故理想单核峰值为 **32 FLOP/周期，即 32 × 实际核心 GHz GFLOP/s**。需要约 8 条独立链才能覆盖这一延迟。WSL2 的 guest CPU 编号无法固定物理 P/E 核，亦缺少执行时核心频率。本机同亲和性、12 条独立寄存器链、每组 96 条 FMA 的校准最快为 **127.21 GFLOP/s**，两进程去掉首样本的中位数为 118.37、94.93。以下利用率统一取实际吞吐除以 127.21，表示相对同机最快计算样本的比例。未用标称睿频或全核总峰值充当分母。[Arrow Lake YMM FMA 延迟与吞吐实测](https://uops.info/html-instr/VFMADD231PS_YMM_YMM_YMM.html)

实际绑定的 Linear，K=N=4096。每进程三次取墙钟中位数，再对两个进程取中位数。GFLOP/s 由 `2MNK/t` 计算。hot 复用一份 64 MiB 权重，streaming 轮换四份。下表排除准备和持久化 packing 时间，包含 plain blocked 的执行期打包。

| 路径 | M | 中位 ms | GFLOP/s | 相对计算峰值 |
|---|---:|---:|---:|---:|
| plain hot | 1 | 2.771 | 12.1 | 9.5% |
| plain streaming | 1 | 3.284 | 10.2 | 8.0% |
| plain hot | 16 | 9.812 | 54.7 | 43.0% |
| plain hot | 64 | 23.484 | 91.4 | 71.9% |
| identity hot | 1 / 16 / 64 | 2.451 / 9.593 / 23.798 | 13.7 / 56.0 / 90.2 | 10.8% / 44.0% / 70.9% |
| B-panel hot | 1 / 16 / 64 | 4.301 / 6.929 / 25.466 | 7.8 / 77.5 / 84.3 | 6.1% / 60.9% / 66.3% |
| B-panel streaming | 1 | 4.049 | 8.3 | 6.5% |

- **Decode 对权重读取敏感。** M=1 对每个 4 B 权重做约 2 FLOP，忽略 A/C 时为 0.5 FLOP/B。plain hot 的有效权重读取率为 24.22 GB/s，streaming 为 20.44 GB/s。同期 256 MiB 顺序读加和对照为 15.13–15.73 GB/s，本文前述另一读带宽基线为 19.93–21.37 GB/s。指令、工作集和预取行为不同；有效读取率只按每次调用一份 B 计字节。系统未提供内存控制器计数，物理 DRAM GB/s 及带宽占用百分比未知。
- **缓存复用可以单独观察。** 固定 `M=1,K=N=512` 的同一 prepared 计算，仅把 1 MiB 单份权重改为轮换 256 份。两进程分别由 14.48 → 69.51 µs、11.40 → 54.44 µs，均慢约 4.8 倍。guest 报告每核 L2 3 MiB、共享 L3 24 MiB。容量变化与局部性瓶颈一致。guest 无 core/uncore PMU，`perf stat` 也缺匹配工具，L1/L2/LLC 命中率、IPC、端口占用均未取得。裸机验证应按核类型固定线程，在相同 hot/streaming 组上采同口径 load hit/miss 事件、cycles/instructions 及内存控制器读写字节。
- **Prefill 有两类额外流量。** 2×4 每 8 个 K 做 128 FLOP，加载 192 B 的 A/B。6×16 每一个 K 做 192 FLOP，理想寄存器核加载 64 B 的 B、24 B 的 A。前者会跨行对重复读权重，后者要摊销 B 转置、重读 A、C 的多 panel 写回和编译器栈流量。这些字节分别属于指令侧与缓存侧，未计为 DRAM 流量。

### 同形状的 SGEMM 对照

同一诊断程序比较当前 direct primitive 与本机 oneMKL 2025 Update 2 的单线程 `cblas_sgemm`。同数据、同 leading dimension、相同缓存复用方式，row-major、alpha=1、beta=0，K 连续测试为 NT，N 连续测试为 NN。MKL 设为 sequential，调用 `mkl_enable_instructions(MKL_ENABLE_AVX2)` 成功并验证运行库标识；verbose 仅用于独立身份探针。每个实现先预热，两对独立进程交错，每个形状五次计时；表内为进程中位数的中位数。比较包含各自调用内部的工作，输入准备和正确性校验在计时外。[oneMKL ISA 调度说明](https://www.intel.com/content/www/us/en/docs/onemkl/developer-guide-linux/2024-0/instruction-set-specific-dispatch-on-intel-archs.html)

| RHS | M / K / N | AetherMind ms | oneMKL ms | 解读 |
|---|---|---:|---:|---|
| K 连续 | 1 / 4096 / 4096 | 2.799 | 2.914 | 两者处于接近的带宽区间 |
| K 连续 | 2 / 4096 / 4096 | 3.022 | 5.777 | 两行共用权重有利 |
| K 连续 | 8 / 4096 / 4096 | 12.550 | 7.389 | 两对 MKL 耗时均约为当前的 59% |
| K 连续 | 9 / 4096 / 4096 | 11.148 | 7.688 | blocked 加一条独立尾行仍较慢 |
| K 连续 | 16 / 4096 / 4096 | 9.689 | 10.279 | 同量级 |
| K 连续 | 64 / 4096 / 4096 | 25.637 | 28.416 | 两对胜负不同，无法判定稳定领先 |
| K 连续 | 8 / 512 / 512 | 0.0472 | 0.1063 | 小工作集有利于当前行对 |
| N 连续 | 8 / 512 / 512 | 0.1268 | 0.0434 | 当前进入 scalar；MKL 用时约三分之一 |
| N 连续 | 64 / 512 / 512 | 0.9569 | 0.3136 | 同一布局缺口在较长 Prefill 仍可见 |

### 性能问题、优先级与验证条件

**1. 高优先级：将 M=8/9 硬分界改为受形状约束的分派。** 仅在隔离构建中改变分界，使现有行对与现有 blocked 在完全相同的普通 prepared Linear 上竞争。每行两对 AB/BA 独立进程，每进程三次。差值为 blocked 相对行对的延迟变化；A/A 为相同默认库自比。负号表示耗时下降。

| M / K / N | 行对 ms | blocked ms | 两次配对变化 | 两次 A/A |
|---|---:|---:|---|---|
| 8 / 4096 / 4096 | 12.193 | 7.903 | −37.1%、−33.3% | −5.2%、−4.1% |
| 8 / 512 / 512 | 0.0565 | 0.1264 | +57.8%、+195.3% | +0.6%、+6.4% |
| 9 / 512 / 512 | 0.0789 | 0.1474 | +49.4%、+122.7% | +11.9%、−33.6% |
| 9 / 4096 / 4096 | 15.040 | 13.378 | −29.1%、+6.4% | +3.5%、−3.0% |

先以 `M=8,K=N=4096` 为正例、`M=8,K=N=512` 为反例。前者行对对 64 MiB 权重做四轮扫描，后者 1 MiB 的重扫能受益于缓存。建议对 `M=4…12` 及投影矩形（4096×11008 和反向）、N<16、不同 K 与 B 工作集分别扫点，再用低成本、溢出安全的形状判断选择现有路径。候选门槛可设为大形状 prepared 延迟比当前下降至少 20%，小形状保留行对并落入自身 A/A 波动带。大矩阵奇行另测 1×16 在已打包面板上收尾，检验能否消除整份原 B 重扫。现有样本不能确定统一的新 M 或字节阈值。

**2. 中优先级：6×16 的 K×4 展开带来明确的栈流量。** 在最终共享库的主回边内，每四个 K 有 48 条 YMM FMA、24 个广播、8 次面板向量加载，另有 **15 次 32 B 栈写及 3 次带栈操作数的 FMA 读**，共 576 B 指令侧栈访问。其中 12 次写把累加器数组物化到栈；不能按 15 次写推断下一轮必有 15 次读。单次 K 的 12 个累加器、2 个 B、1 个 A 理论上只需 15 个 YMM。诊断候选以显式命名的累加器和 K×1 循环保留原 panel 归约顺序，热回边内向量栈访问降至零。四对交错 prepared plain hot 的结果如下。

| M / K / N | 默认 → 候选 ms | 各对延迟变化 |
|---|---:|---|
| 16 / 4096 / 4096 | 9.650 → 9.303 | +18.9%、+2.6%、−2.1%、−6.3% |
| 64 / 4096 / 4096 | 24.548 → 21.854 | −13.9%、−14.8%、+1.7%、+4.5% |
| 128 / 512 / 512 | 0.716 → 0.652 | +16.8%、−40.3%、−10.0%、−7.4% |

消除栈访问已验证；生产收益为 **Needs More Data**。建议再比较 K×1/×2、显式寄存器与编译器版本，在裸机核对 stack/load-store 指令、cycles/FMA 和 prepared 延迟。以跨进程增益超过同组 A/A、短 M 无稳定回退为采用条件。该模板也由其他精度的驱动复用，落地时须明确特化范围并运行对应的数值回归。

**3. 按业务布局占比决定优先级：N 连续没有专用 AVX2 内核。** 当前 `rhs_n_stride==1, rhs_k_stride!=1` 走 scalar，多行 512 方阵对照 oneMKL 有约 3 倍延迟差。A 标量广播、沿 N 加载连续 B 的 2/4/6×16 小核可以省去 8×8 转置；输入允许 padded K 行距，加载指令应满足实际对齐。先核实目标 consumer 的该布局占比，再测带原 stride 的 prepared 调用。初步实验目标可设为在 M=8/64、K=N=512 比当前 fallback 快至少 20%，同时维持非单位 C-N、窄 N 和尾列的合同。MKL 差距只表明机会大小。

**4. 次优先级：窄 N、首 K-panel 和 B-panel 的专门开销。** 默认 direct 的 `M=9,K=513,N=15/16/17` 分别为 1.74/3.03/3.30 µs；首个完整 16 列块触发打包，值得和全行对逐形状比较。当前 blocked 对有效 C 先整片清零，首 panel 再 load/add/store；可测首 panel 直接覆盖写，后续 panel 累加，检查 NaN 预填、±0、跨 panel 抵消及 padding，定量目标是消除一次清零和一次首 panel 的 C 读。packed scan 可试沿 K 分链或多行共享 B、对齐核心与前后切片分别处理；减少两链依赖与 double 边条的候选须与独立 oracle 比较。持久 B-panel 的准备时间、额外字节及 Decode 也要进入收益计算，本轮只观察到 M=16 的稳态局部优势。对 KC=128/256/512 的试验应分开变更临时 panel 与持久 recipe，后者改变物理格式需要新布局 ID。

### 证据与可复现范围

- 本机 Core Ultra 9 285H，WSL2，单线程 `taskset -c 2`。GCC 14.2、Release，commit `eb4b97d57bb4` 加上测量前已有的 dot_product 工作树迁移。重配并构建 `aethermind_benchmark` 与 `aethermind_unit_tests`。原始目录为 `benchmark-results/operators/gemm/20261126T022637Z_eb4b97d5_54h5mmi_avx2-audit/`，含已跟踪源码差异、新 dot_product 源码归档、共享库/程序校验和、编译与运行脚本、原始重复值和反汇编。
- `compile.sh` 构建同机 SGEMM 对照；`roof.cpp` 以 `g++ -O3 -std=c++20 -mavx2 -mfma` 编译；`collect.sh` 采集 direct、oneMKL、计算/读带宽校准及 prepared plain/identity/B-panel。direct 对每个输出行抽取多列，与 double 点积核对；输入使用可精确表示的二进制分数。仓库 prepared benchmark 保留自身的独立参考与容差。
- `threshold.py`、`threshold-ab.sh` 和 `noise.sh` 复现同形状分派、缓存对照与 A/A。`variant.py` 和 `variant-ab.sh` 生成并加载局部实验库，复现显式累加器的四对实验。`summarize.py` 汇总墙钟结果，`linked-tile6.asm` 可核对已链接生产 6×16。动态加载首次因 taskset 找不到依赖而失败，记录于 `failed-launch.log`；有效采集在固定亲和性后仅向目标程序加载实验库。
- 正确性命令为 `build/tests/unit/aethermind_unit_tests --gtest_filter='*GemmAvx2*:*GemmPackedB*:*CPUKernelDotProduct*'`，生产库和寄存器候选各 56/56。`null-check.sh` 和 `null.log` 单独给出空输出 sanitizer 复现。无运行期线程或共享可变状态改动。本次未测模型端到端、其他 CPU 或裸机 PMU，结果适用于所列单线程算子与布局。

## FP32 AVX2 权重复用与 N 连续路径

- **范围与决定。** 以单线程 prepared Linear 验证 plain 和 identity 权重。K 连续且 `3 <= M <= 9, K >= 128, N > 16` 时，整组输入行复用同一批 16 列原始权重。长投影 `K >= 2048, N >= 1024` 的 blocked 路径让奇数尾行复用当前 B 面板。N 连续且 `M >= 4, K >= 128, N >= 64` 时直接沿 N 向量化，使用 KC=128、4/2/1 行和 16 列，首 panel 覆盖写，后续 panel 继续按升序 K 累加，边条走 scalar。
- **身份。** Core Ultra 9 285H、WSL2、GCC 14.2 Release，进程固定 guest CPU 2。基线为 `98b8d859` 加上工作树中已完成的空输出修复。候选在此基础上加入上述三个改动。RHS 正常布局测 plain/identity 的 AVX2/FMA descriptor，N 连续测 plain descriptor 内从 scalar 绑定切到 AVX2。实际绑定的 driver 和 descriptor 随每个样本记录。
- **计时。** 使用仓库 Linear benchmark 派生的 harness。通过注册、binding 和已绑定执行入口调用。标量输入模式周期取 61，以便同一逻辑数据经不同 FP32 归约后用 double GEMM oracle 校验。分配、打包、绑定和正确性检查在计时外，执行期临时 B 打包计入。每个形状预热两次，每进程三次重复，四对独立进程 AB/BA 交错。下表使用进程中位数，单位 ms。配对范围按候选相对基线的时间变化计算。

| 权重布局 | M / K / N | 原实现 ms | 候选 ms | 四对延迟变化范围 |
|---|---|---:|---:|---:|
| K 连续 plain | 4 / 4096 / 4096 | 5.705 | 3.854 | −36.1% 至 −22.5% |
| K 连续 plain | 8 / 4096 / 4096 | 11.623 | 5.876 | −51.0% 至 −42.9% |
| K 连续 plain | 9 / 4096 / 4096 | 9.621 | 6.889 | −35.4% 至 −24.8% |
| K 连续 identity | 8 / 4096 / 4096 | 10.047 | 5.253 | −54.2% 至 −36.9% |
| K 连续 plain | 9 / 512 / 512 | 0.08972 | 0.05143 | −55.9% 至 −36.8% |
| K 连续 plain | 13 / 4096 / 4096 | 11.425 | 9.100 | −53.4% 至 −13.2% |
| N 连续 plain | 8 / 512 / 512 | 0.10672 | 0.04369 | −69.0% 至 −54.3% |
| N 连续 plain | 9 / 512 / 513，K 行距 526 | 0.13997 | 0.06126 | −60.2% 至 −18.1% |
| N 连续 plain | 64 / 4096 / 4096 | 88.646 | 46.441 | −52.5% 至 −41.7% |

- 两对 A/A 中，`M=8,K=N=4096` 延迟变化约 +0.6% 和 +3.1%。短 K 的 `9/16/512` 与 Decode `1/4096/4096` 的最终配对变化方向混合。偶数行的 `64/4096/4096` 两对 A/A 波动为 +5.6% 和 +100.6%，该组性能仅作观察。较窄的大 K 奇数尾行形状也有混合结果。
- `sweep` 试验比较旧行对、旧 blocked、16 列和 64 列循环。16 列入选。早期将 16 列循环扩大到 M=12 及 K=16，短 K 与 M=12 大方阵出现回退，最终范围收窄。候选曾在分块行循环内判断奇数尾行，长偶数 M 的样本出现回退。最终把尾行计算放到完整行块之后并复采。
- 6×16 的 K 展开 1/2、首 panel 直接写 C 各自做了 prepared 诊断。部分形状改善，其他形状回退或落在噪声带。结论为 **Needs More Data**，候选仅保存在 raw。持久 B-panel 仍按上一轮的候选结论使用。
- **证据。** 原始目录为 `benchmark-results/operators/gemm/20261126T034631Z_98b8d859_54h5mmi_avx2-dispatch/`。其中 `ab.py final-cases.txt base release 4 qualified` 驱动最终完整共享库 A/B，`ab.py longcontrol.txt base base 2 control` 驱动同实现复测。`prepare.py`、`bench.cpp`、`baseline.patch`、`release.patch` 和校验和记录构建身份。`qualified-summary.txt`、`control-summary.txt` 和各 CSV 保留进程内重复值与预编译诊断对照。
- **正确性。** Release 的 GEMM、Linear、QKV 与 GateUp 聚焦测试共 388 项通过。ASan/UBSan 插桩的 AVX2 GEMM TU 通过 56 项。测试涵盖空输出、带 padding 的奇数尾行与尾列、NaN 输出覆盖和屏蔽 AVX2/FMA 后的 scalar 绑定。仓库 prepared Linear hot/streaming smoke 共 6 组，每组 3 次重复，独立正确性检查均通过。
- **结论。** 上述生产范围在本机单线程 prepared Linear 验收通过。收益归于所测算子形状。端到端模型加速和跨 CPU 阈值仍待独立验证。

## FP32 AVX2 6x16 微内核的指令吞吐

- **范围与决定。** plain 和 identity Linear 的 6×16 直接 A tile 在热循环中每次推进一个 K。六行共 12 个向量累加器，当前 B 使用两个向量，同一时刻只需一个 A 广播。独立微内核在 GCC 14.2 和本地 Clang 22 编译中均能将这些值留在 YMM。K 按升序执行 FMA，每个面板结束加回 C。
- **身份与命令。** 基于 `98b8d859` 加前一节三项生产优化。基线与候选使用完整的 GCC 14.2 Release 共享库。Core Ultra 9 285H、WSL2，单线程固定 guest CPU 2。通过实际注册和绑定的 AVX2/FMA Linear 进行 A/B。每进程预热两次、三次计时，五对进程 AB/BA 交错覆盖形状矩阵，另用独立四对聚焦长 Prefill。时间包括执行期的临时 B 打包，权重准备与绑定在计时外。
- **汇编。** GCC 原主循环每四个 K 执行 48 条向量 FMA，另有 15 次 YMM 栈写和 3 次带栈读的 FMA。新主循环每个 K 执行 12 条向量 FMA，YMM 栈读写为零。K 展开 2/4、显式常量行索引，以及只对 K 整除展开因子时展开的对照，仍出现栈访问。基于已提取主循环的 `llvm-mca -mcpu=arrowlake` 静态估计，两者均约为 6 周期/K。动态吞吐仍取决于实际调度和缓存。

| 权重布局 | M / K / N | 基线 ms | 候选 ms | 四对配对延迟变化 |
|---|---|---:|---:|---|
| K 连续 plain | 128 / 512 / 512 | 0.661 | 0.590 | −6.4%、−3.8%、−8.8%、−21.0% |
| K 连续 plain | 128 / 4096 / 4096 | 47.702 | 41.613 | −6.0%、−19.1%、−22.9%、−2.1% |
| K 连续 plain | 16 / 512 / 512 | 0.102 | 0.108 | +2.9%、−0.2%、−1.3%、+8.9% |

- 五对形状矩阵及四对聚焦复测中的 M=64 结果方向混合。同实现的两对 A/A 在 plain `64/4096/4096` 上分别为 +25.6% 和 +6.3%。N 连续小形状初轮有正偏差，单独复测的变化范围与同组 A/A 重叠。现阶段的算子收益结论限于所测长 Prefill。
- 单独的热缓存 tile 对照中，K=512 的四对进程都观察到候选延迟上升，吞吐中位数从 113.17 降到 93.48 GFLOP/s。该诊断反复计算同一个输入和输出 tile，排除了生产调用中的面板打包与不同 tile 指令流。采用候选的依据是消除生产热循环中的溢写和较长 Prefill 的实测改善。
- **正确性。** 389 项 Release 聚焦测试和 57 项 ASan/UBSan 插桩测试通过。新增用例用独立的逐元素 `std::fma` 对照 512+3 个 K 元素的面板累加顺序，并用 NaN 预填输出。仓库 prepared Linear smoke 的 5 组共 15 次样本均通过既有数值 guard。
- **原始证据。** `benchmark-results/operators/gemm/20261126T063811Z_98b8d859_54h5mmi_avx2-throughput/` 包含补丁、共享库校验和、`measure.py`、时间样本、`check-assembly.py`、汇编和 `tile.sh`。最终两轮 A/B 命令为 `python3 measure.py qualified.txt base candidate 5 final` 和 `python3 measure.py control-m64.txt base candidate 4 targeted`，脚本通过自身路径定位基准程序。结论为 **Accepted**，适用范围为本机的直接 FP32 6×16 溢写修复及代表性长 Prefill 性能。

## FP32 AVX2 按 RHS 布局分派

- `RunGemmA32W32Avx2Fma` 集中检查空维度、A 和 C 的 stride，并调用内部 K 连续或 N 连续入口。两个 RHS stride 均为 1 时沿用 K 优先。用相同机器、GCC 14.2 Release 和 guest CPU 2 验证入口重构。基线为 `98b8d859` 及重构前的工作树，候选只提取内部入口。
- Release 聚焦测试 389 项通过。通过实际绑定的 prepared Linear 验证 8 个形状，覆盖 K/N 连续、plain/identity、带 padding 和 scalar 回退。每个形状四对 AB/BA、两对 A/A，每进程三次重复。各形状 A/B 配对延迟变化的中位数为 −0.1% 至 +7.0%，逐对变化方向混合，未检出稳定回退。GCC 将 K 连续入口内联，N 连续函数体机器码逐字节相同。
- 原始记录位于 `benchmark-results/operators/gemm/20261126T090613Z_98b8d859_54h5mmi_avx2-entry/`，含源代码差异、校验和、`measure.py`、`cases.txt`、A/B 与 A/A 样本。结论为 **Accepted（内部入口重构）**。

## FP32 AVX2 K 连续的小 M 与分块分派

- 以 `7f670117` 加重构前工作树为基线。K 连续入口优先处理 `N<16` 的行对路径，再按现有 M/K/N 条件选择小 M 点积或 6×16 分块入口。两侧均用 GCC 14.2 Release，共用 prepared Linear harness，单线程固定 guest CPU 2。
- Release 聚焦测试 389 项通过。首轮 11 个形状各采四对 AB/BA 和两对 A/A，每进程三次重复。包含 M=9、K=127/128、N=16/17 的边界及窄 N。大方阵 `M=9,K=N=4096` 首轮配对中位数为 +11.3%，定向复测五对的变化为 0.0%、−4.0%、+1.5%、+8.0%、−7.5%。`M=8,K=N=4096` 和 `M=16,K=N=512` 定向复测的配对中位数分别为 −1.7% 和 +2.3%，落在同组 A/A 波动范围内。结论为 **Accepted（内部职责拆分）**。
- 原始记录位于 `benchmark-results/operators/gemm/20261127T024652Z_7f670117_54h5mmi_avx2-k-dispatch/`。含两侧库的校验和、差异、`measure.py`、形状列表、A/B、A/A 和汇总。

## FP32 AVX2 分块核心的编译期选择

- 以 `7f670117` 加重构前工作树为基线。生产和基准入口用模板参数指定核心计算，共享核心区域清零及 M/N 尾部处理。两侧均用 GCC 14.2 Release，单线程固定 guest CPU 2。生产路径的两侧汇编均直接调用核心函数。
- Release 聚焦测试 389 项通过。6 个 prepared Linear 形状各采四对 AB/BA 和两对 A/A，每进程三次重复。plain `M=16,K=N=4096` 首轮配对中位数为 +8.4%，五对定向复测为 −3.3%，逐对变化为 −13.4% 至 +7.4%。同次复测的三对 A/A 为 +7.7%、+3.2%、−1.4%。尾块形状和 identity 对照也有混合波动。结论为 **Accepted（内部调用关系重构）**。
- 原始记录位于 `benchmark-results/operators/gemm/20261127T030816Z_7f670117_54h5mmi_avx2-blocked-tails/`，含源代码差异、共享库校验和、生产分派汇编、A/B 和 A/A 样本。

## FP32 B-panel 统一选路与单次校验

- **范围。** 先将纯策略测试移出 AVX2 构建宏，并用覆盖写命名表明行对微内核的输出契约。B-panel checked 入口校验 artifact 和操作数，再按实际形状选择 scan、blocked 或 reference。右尾和底尾继承已校验的 artifact，在合法的子区域直接调用 scan。
- **身份与边界。** 基线为 `7386556e` 加本轮修改前的 GEMM 重构工作树。候选为本轮实现。两侧均用 GCC 14.2 Release、同一仓库 prepared B-panel benchmark、同一 descriptor 和 recipe、单线程固定 guest CPU 2。绑定和持久权重打包在计时外。命令为 `python3 measure-packed.py ab base candidate 4`，另用两对 A/A 观察波动，每个进程三次重复。
- **正确性。** Release 聚焦测试 424 项通过。关闭 AVX2 的完整构建通过 13 项策略与绑定测试。两种构建的 ISA 隔离检查均通过。3,225 个普通与 packed 算例的状态、输出值及保护区逐字节一致。独立 ASan/UBSan 测试程序对 packed driver 和 reference 插桩，15 项测试通过。向 Release 测试程序预加载插桩库的首次试验在释放内存时中止，日志保留为无效试验。
- **性能。** `K=N=4096` 的四组配对延迟中位变化为 M=1 hot −0.15%、M=1 streaming +1.0%、M=16 hot +1.85%、M=16 streaming −1.1%。M=16 hot 有一对 +33.0%，独立四对定向复测为 +0.9%、+8.8%、−0.4%、+5.2%。前后结果支持语义重构，M=16 hot 的轻微变化保留为待复验。
- **原始记录。** `benchmark-results/operators/gemm/20261127T072410Z_7386556e_54h5mmi_packed-b-dispatch/` 含两阶段源码差异、未跟踪头文件快照、共享库校验和及 AB/BA、A/A、定向复测数据。

## 移除 FP32 AVX2 的强制 Tile6 测量入口

- 以 `7386556e` 加当前重构前工作树为基线。删除强制 blocked 测量入口和对应注册。原直接 A 的测试改走生产分派，DupA 与同形状的生产基准继续执行。
- GCC 14.2 Release 下，直接删除入口使共享分块编排被内联，`M=16,K=N=512` 的四对 prepared 延迟变化中位数为 +20.3%。最终保持分块编排的独立调用边界。生产入口、分块编排和专用 6×16 微内核的机器码均与基线逐字节一致。
- 6 个 prepared Linear 形状各采四对 AB/BA，基线另采两对 A/A，每进程三次，固定 guest CPU 2。最终 `M=16,K=N=512` 配对变化中位数为 −2.7%，逐对方向混合。identity 组的四对中位数为 +6.3%，该形状 A/A 的两对中位数为 +27.9%。本轮性能对照用于验证删除测量入口的影响。
- Release 聚焦测试 424 项、ISA 构建门禁和 4 个保留微基准的正确性检查通过。原始记录为 `benchmark-results/operators/gemm/20261127T082416Z_7386556e_54h5mmi_remove-forced-tile6/`。

## 普通 FP32 GEMM 改为直接写回

- Reference、Scalar 和 AVX2 接收已校验参数，改为 `void noexcept`。FP32 MatMul 每个 batch 直接调用 GEMM，状态由算子层返回。
- 以 `4ee55db0` 加基准前工作树为基线，使用 GCC 14.2 Release、AVX2/FMA、WSL2 guest CPU 2。Linear 使用注册的 `cpu::linear_f32_w32_avx2_fma`。MatMul Reference 使用注册入口，AVX2 使用基准候选。计时在参数绑定之后。每轮以独立进程采集三次重复，再计算各对的 CPU 时间中位变化。
- 直接改签名后，定向复测中 `M=16,K=N=4096` 和 `M=32,K=N=512` 的 prepared Linear 分别慢 8.62% 和 7.60%。反汇编显示 GCC 将分块分派从普通调用改为尾调用，6×16 微内核和分块驱动的指令序列仅有地址重定位差异。禁止入口的 sibling-call 优化后，两组实验各四对的中位变化为 −4.60% 和 −3.32%。将栈上 B panel 改为 64 字节对齐的实验仍出现延迟上升。最终实现仅在 GCC 的普通 FP32 AVX2 入口保留普通调用边界。
- 最终 Release 构建通过 852 项相关单测、ISA 构建检查和 7 个 GEMM 微基准的正确性检查。
- 最终构建对 5 个 Linear 和 4 个 MatMul 组合各采六对交错 A/B、三对 A/A。上述两组 Linear Prefill 的配对中位数分别为 +0.19% 和 +3.59%，逐对方向混合且落在 A/A 波动范围内。MatMul 的 K 连续 Reference 和 AVX2 分别为 +0.19% 和 −1.38%，N 连续分别为 +7.08% 和 +5.70%。N 连续配对方向混合，A/A 也有明显波动，现有数据不足以确认性能变化。该改动用于收敛接口契约。
- 原始记录为 `benchmark-results/operators/gemm/20261209T015545Z_4ee55db0_54h5mmi_plain-fp32-void/`，包含基线与候选补丁、反汇编、A/A、交错 A/B 和诊断实验。

## FP32 AVX2 K 连续直连与临时打包的交叉点

- Core Ultra 9 285H、GCC 14.2 Release、WSL2 guest CPU 2，单线程。实验库基于 `13534718` 与采集开始时的工作树，用当前构建的其余对象文件重新链接。只在实验库中覆盖 GEMM 分派，每次调用仍经过实际绑定的 `cpu::linear_f32_w32_avx2_fma` 或 `cpu::linear_f32_w32_packed_identity_avx2_fma`。直连沿用 3×4 系列，按现有 K/N 条件用 16 列分组，并把直连测量延伸到较大 M。打包走执行期转置 B 的 6×16 系列。两侧使用相同数据和物理权重格式。N<16 没有可打包的完整块。
- 原始记录位于 `benchmark-results/operators/gemm/20261216T071316Z_13534718_54h5mmi_direct-packed-crossover/`。运行 `python3 <raw>/build.py` 后，`collect.py plain` 覆盖 294 组 plain hot，`collect.py check` 覆盖 66 组 identity hot 与 plain streaming。每组有 6 个独立进程 A/B 对、每侧 3 个 A/A 对，每进程 3 次 CPU 时间重复，目标约 2 ms/次。热缓存重复使用同一份权重，streaming 轮换总计 256 MiB。分配、持久权重准备、绑定与独立 double 对拍在计时外，临时 B 打包在计时内。小形状比较全输出，大形状抽查首、中、末行及 tile 边界，另对全输出检查有限值。
- 定向复测使用 `collect.py refine --target-ms 9 --pairs 8 --controls 3`，每个进程仍重复 3 次。将配对中位数超出两侧 A/A 最大绝对波动且至少 7/8 对方向一致的点记为领先。下表的两侧耗时为进程内中位数的中位数。变化为逐对 `打包/直连 − 1` 的中位数，负数表示打包更快。

| Plain hot，M × K × N | 直连（µs） | 打包（µs） | 打包耗时变化 | A/A 最大绝对波动 | 领先方同向对数 |
|---|---:|---:|---:|---:|---:|
| 9 × 128 × 17 | 0.487 | 0.666 | +44.4% | 3.8% | 8/8 |
| 10 × 512 × 16 | 1.51 | 2.33 | +52.4% | 22.6% | 8/8 |
| 10 × 512 × 512 | 55.9 | 81.2 | +43.6% | 23.6% | 8/8 |
| 16 × 512 × 512 | 78.3 | 100.9 | +25.4% | 15.5% | 8/8 |
| 20 × 512 × 512 | 97.1 | 123.0 | +30.0% | 26.7% | 8/8 |
| 10 × 1024 × 1024 | 251.5 | 312.0 | +28.3% | 25.3% | 8/8 |
| 16 × 4096 × 4096 | 8793 | 7811 | −10.9% | 39.3% | 6/8 |
| 8 × 4096 × 11008 | 14145 | 15571 | +11.2% | 9.4% | 7/8 |
| 10 × 11008 × 4096 | 18841 | 15307 | −17.7% | 10.9% | 7/8 |
| 16 × 11008 × 4096 | 26149 | 20279 | −24.1% | 13.0% | 8/8 |

- `512×512` hot 的多个 M=8–20 测点直连领先，到 M=32 未测得稳定打包胜点。identity hot 的 M=10/11 也有同向收益。相同形状在 plain streaming 中的配对差值均处于 A/A 波动内。`4096×4096` plain hot 的 M=16 初轮打包快 31.6%，复测快 10.9% 且处于波动内。两个权重字节数相同的矩形投影在 M=10 的稳定性不同，其中 `11008×4096` 两轮配对均确认打包领先。
- `collect.py direct-modes --left f --right d --controls 2` 另比较两种直连调度。在 `4096×4096` 的 8 个测点，16 列分组较 full-N 的配对中位耗时低 29.0%–58.5%。`collect.py parity --target-ms 6 --left o --right a --pairs 4 --controls 2` 中，实验库默认分派与当前未插桩库的 15 组差值均落在各组 A/A 波动内。
- `python3 <raw>/paired.py` 在 51 组诊断测点复用同一份已绑定参数，按交替顺序在同一进程做 6 对直连/打包调用，另做两侧自身对照，共 4 个独立进程用于各组比较。比较各进程的配对中位数，四个进程方向一致且整体中位数超过自身对照的最大绝对波动时记为领先。首次 streaming 正确性检查因比较了不同权重副本而中止，数据保留于 `paired-failed-replica-check/`。修正后两侧从相同副本开始计时，全部检查通过。
- 进程内诊断把 plain hot `4096×4096` 的首次明确打包胜点缩至 M=12（−9.6%，A/A 最大 8.8%），M=9 确认直连领先（打包 +22.9%），M=10 的打包方向四进程一致但差值处于噪声内，M=11 和 M=14 仍无稳定胜方。M=20/24/32 的打包分别快 9.9%/17.4%/17.7%。同形状在 plain streaming 的 M=16/20 快约 14%，identity hot 仍未定位打包交叉点。进程内诊断的缓存状态可能受同一进程的另一侧影响，保留独立进程结果作为验证边界。
- **Needs More Data（默认分派）**。本机测试已定位到按权重形状和工作集变化的候选范围。小方阵可进一步验证把打包推迟到更大的 M，`11008×4096` 从 M=10 开始已有明确打包胜点，`4096×4096` 的 M=10–16 仍需在目标平台复测。后续若调整默认分派，应另做消去误差和实际模型消费者的验证。

## FP32 AVX2 N 连续 direct 的 6×16 展开微内核

- **范围与决定。** 将 N 连续 direct 的 `AccumulateF32NContigTileAvx2` 从数组累加、逐 K 循环改为显式命名累加器和 K 展开，并把行分解改为 6/4/2/1 贪心；Rows 6/4 使用 K 展开 2，Rows 2/1 使用 K 展开 4。6 行 K1 在恰好 6 行且 B 行距为 4 KiB 倍数的形状上因跨步 B 行并行度不足出现回退；6/4 行 K4 会溢写累加器并在 `N=4080/4064` 等行距上出现回退，均未采用。目标 workload 为 `cpu::linear_f32_w32_avx2_fma` 绑定到 N 连续权重（逻辑形状 `[N,K]`、strides `{1,N}`，物理存储为 `[K,N]`）的 prepared Linear，单线程 hot 路径。
- **身份。** CPU 为 Core Ultra 9 285H（WSL2，L1d 48 KiB 12-way，L2 3 MiB 12-way，L3 24 MiB 12-way），GCC 14.2.0 Release（`-O3 -DNDEBUG -mavx2 -mfma -fno-lto`）。基线为 `c2481462` 的 `gemm_a32_b32_avx2.cpp` 目标文件与当前其余构建对象重新链接得到的共享库；候选为当前工作树实现（源码快照和 `source.patch` 在 raw 目录）。基线库 SHA-256 `94ceeea9...`，候选库 SHA-256 `5ca4ae8b...`。
- **命令与边界。** 自写 harness 通过实际注册与绑定结果调用 `cpu::linear_f32_w32_avx2_fma`，在计时外完成分配、绑定和独立 double oracle 抽样校验；每次调用执行完整 GEMM。每进程预热 2 次，用 `CLOCK_PROCESS_CPUTIME_ID` 测量 5 个批次的单次调用中位数（批次目标 50 ms），`taskset -c 2`。每个形状做 4 对交错独立进程 AB/BA 和 2 对 A/A；4/5 行的补充复测做 8 对 AB/BA 和 3 对 A/A。
- **结果（prepared Linear N 连续，ms；负值表示候选更快）。**

| M / K / N | 基线 median | 候选 median | AB 中位变化 | A/A 最大绝对波动 |
|---|---:|---:|---:|---:|
| 4 / 512 / 512 | 0.029329 | 0.026889 | −8.54% | 8.20% |
| 4 / 1024 / 1024 | 0.143931 | 0.146614 | +7.37% | 50.25% |
| 5 / 1024 / 1024 | 0.401598 | 0.492280 | −0.76% | 15.75% |
| 6 / 512 / 512 | 0.061724 | 0.030457 | −46.34% | 6.53% |
| 7 / 512 / 512 | 0.086540 | 0.065530 | −22.41% | 5.35% |
| 9 / 512 / 512 | 0.093467 | 0.085406 | −6.71% | 8.38% |
| 16 / 512 / 512 | 0.117567 | 0.085891 | −26.87% | 6.05% |
| 6 / 4096 / 4096 | 6.064665 | 5.472892 | −3.88% | 11.96% |
| 6 / 4096 / 4080 | 6.205841 | 5.567816 | −8.70% | 4.48% |
| 16 / 4096 / 4096 | 11.449458 | 9.057704 | −16.17% | 5.79% |
| 64 / 4096 / 4096 | 39.990471 | 32.409140 | −18.41% | 0.86% |
| 7 / 512 / 65 | 0.008917 | 0.008136 | −8.76% | 3.65% |

- **复盘与限制。** 4/5 行形状在首轮分离进程测量中 A/A 高于变化量，8 对 AB/BA 复测的相对变化中位数为：4/512/512 −4.39%（A/A 9.60%）、4/1024/1024 −2.61%（5.51%）、5/1024/1024 −2.49%（11.65%）、5/4096/4096 −3.68%（8.67%）。聚焦反汇编显示四个主循环均无 YMM 栈访问；6 行 K2 主循环为 24 FMA/2 个 K 行，6 行余数 K1 仍有少量栈操作，仅在奇数 `depth` 的余数步执行。WSL2 下 `taskset` 仅咨询性，百分比不可直接跨机复用；正确性由 Release 全量单测 5423 项（排除缺 fixtures 的 `CliMatrix/*`）和聚焦 111 项通过，benchmark 抽样校验均通过。
- **raw：** `benchmark-results/operators/gemm/20261216T080510Z_c2481462_54h5mmi_ncontig-6x16-final/`（`metadata.json`、`bench.cpp`、源码快照、`source.patch`、`library.sha256`、`linear_results.json`、`focused_results.json`、日志）。失败试验保留在 `benchmark-results/operators/gemm/20261216T075708Z_c2481462_54h5mmi_ncontig-6x16/`（6 行 K1）和 `benchmark-results/operators/gemm/20261216T080000Z_c2481462_54h5mmi_ncontig-6x16-k4/`（6/4 行 K4）。
- **结论。** Accepted（本机实现与代表性 prepared Linear N 连续形状的方向性收益；大 M 与 6/7/16 行代表形状明显快于基线）。M=6、K=N=4096 等步长敏感形状和跨机百分比仍属 Needs More Data，需在裸机及完整形状矩阵复核后扩大结论范围。

## FP32 AVX2 N 连续 direct 的 KC 128/256/512 扫描

- **决策与范围。** 在当前 6×16 N 连续展开内核上只修改 `RunNContigDriverAvx2` 的 `kKPanel`，对 `128/256/512` 做独立进程交错 A/B；目标是确认增大 K panel 是否抵消输出部分和读改写。生产路径为注册的 `cpu::linear_f32_w32_avx2_fma` prepared Linear，权重逻辑 `[N,K]`、strides `{1,N}`（N 连续 RHS）；单线程 hot 路径，计时包含完整执行期。
- **身份与边界。** Core Ultra 9 285H / WSL2 / GCC 14.2 Release（`-O3 -DNDEBUG -mavx2 -mfma -fno-lto`），基于 `c2481462` 加当前 N 连续内核工作树改动。基线库 `kKPanel=128`，候选仅替换为 `256` 或 `512` 后重编译同一 TU 并重链接；库校验和见 raw `library.sha256`。每进程预热 2 次，`CLOCK_PROCESS_CPUTIME_ID` 采集 5 个批次中位数（批次目标 50 ms），`taskset -c 2`；每个形状 4 对 AB/BA 和 2 对 A/A，独立 harness 抽样 double oracle 校验通过，三个变体的 N 连续聚焦单测 45/45 通过。
- **结果（负值表示候选更快）。**

| 形状 M/K/N | KC256 vs KC128 AB 中位 | A/A 最大 | KC512 vs KC128 AB 中位 | A/A 最大 |
|---|---:|---:|---:|---:|
| 4 / 129 / 64 | −8.81% | 16.37% | −7.43% | 10.45% |
| 4 / 129 / 512 | +1.61% | 10.57% | −3.60% | 9.94% |
| 16 / 257 / 512 | +5.34% | 8.46% | +2.41% | 11.02% |
| 4 / 512 / 512 | −18.76% | 24.66% | +10.04% | 8.60% |
| 16 / 512 / 512 | +9.95% | 35.52% | +3.10% | 8.35% |
| 64 / 512 / 512 | −4.67% | 11.28% | +3.72% | 5.49% |
| 16 / 1024 / 1024 | +3.98% | 7.92% | +9.61% | 13.19% |
| 6 / 4096 / 4096 | +152.14% | 14.18% | +105.93% | 6.18% |
| 16 / 4096 / 4096 | +85.11% | 2.38% | +112.45% | 5.48% |
| 64 / 4096 / 4096 | +20.39% | 2.77% | +69.16% | 3.45% |
| 64 / 4096 / 512 | +3.56% | 11.78% | +3.50% | 2.78% |
| 512 / 512 / 4096 | −13.80% | 4.26% | +4.36% | 9.23% |
| 7 / 512 / 65 | +0.77% | 6.48% | +4.91% | 6.04% |
| 64 / 129 / 4096 | −12.58% | 14.87% | −3.67% | 21.05% |
| 64 / 257 / 4096 | −1.16% | 9.06% | −5.63% | 17.02% |
| 64 / 512 / 4096 | +7.68% | 7.59% | +56.26% | 26.34% |
| 128 / 512 / 4096 | −1.19% | 13.80% | +12.87% | 6.93% |
| 64 / 1024 / 4096 | +9.62% | 2.98% | +59.82% | 5.14% |
| 64 / 257 / 512 | −5.88% | 13.14% | −9.31% | 7.62% |

- **结论。** 保持 `kKPanel=128`，不采纳全局 KC=256/512。KC=256/512 在 `K=4096,N=4096` 等大 K/N 形状出现系统性大幅回退（最高 +152% / +112%），与扩大 panel 后活动 B 行所跨页/缓存工作集增大一致；`512×512×4096` 的 KC256 收益和 `K=129` 的小 K 收益不足以覆盖大形状回退，且小形状 A/A 波动较大。若后续做形状条件化 KC，仅值得在 `K<=257` 等窄范围继续采集证据。
- **raw：** `benchmark-results/operators/gemm/20261216T081541Z_c2481462_54h5mmi_ncontig-kc-sweep/`（`metadata.json`、`bench.cpp`、三个变体源码、`library.sha256`、`kc256_vs_kc128.json`、`kc512_vs_kc128.json`、`followup_kc256_vs_kc128.json`、`followup_kc512_vs_kc128.json` 及日志）。

## FP32 AVX2 N 连续 direct 的 masked AVX2 尾列

- **范围与决定。** N 连续 direct 的 `N%16` 尾列从 scalar 回退改为 AVX2：新增 8 列 `AccumulateF32NContigTile8Avx2`，8..15 列先走 8 列 unmasked 块，再对余下 1..7 列走 `maskload`/`maskstore` 8 列尾块；1..7 列直接走 masked 尾块。尾块由独立 `RunNContigMaskedTailAvx2` 覆盖，driver 主体保持原代码生成；尾块同样按 6/4/2/1 行与 KC=128 累加，不生成 B panel、无额外栈 scratch。所有尾块测试与 N 连续聚焦单测通过（含 padded rhs/output、NaN 预填、N=65/71/72/73/79 与 K panel 边界）。
- **身份与边界。** Core Ultra 9 285H / WSL2 / GCC 14.2.0 Release（`-O3 -DNDEBUG -mavx2 -mfma -fno-lto`）。基线库为 `c2481462` 加当前 6×16 N 连续内核、KC=128、尾列 scalar；候选只新增 masked 尾块。两侧均通过注册的 `cpu::linear_f32_w32_avx2_fma` prepared Linear（权重 `[N,K]`、strides `{1,N}`）执行完整计时；每进程预热 2 次、`CLOCK_PROCESS_CPUTIME_ID` 5 批次中位数（目标 50 ms）、`taskset -c 2`；每形状 4 对 AB/BA + 2 对 A/A，对齐控制组另做 8 对 AB/BA + 3 对 A/A。首次把尾块内联进 `RunNContigDriverAvx2` 的实验导致主体 6×16/8 行循环代码生成变化并使对齐 N 回退 9%–18%，已撤销并保留 raw。
- **结果（prepared Linear，负值表示候选更快）。**

| M / K / N | 尾列 | 基线 median ms | 候选 median ms | AB 中位变化 | A/A 最大绝对波动 |
|---|---:|---:|---:|---:|---:|
| 7 / 512 / 65 | 1 | 0.009540 | 0.008609 | −9.76% | 5.23% |
| 16 / 512 / 71 | 7 | 0.022751 | 0.012899 | −41.45% | 20.53% |
| 16 / 512 / 72 | 8 | 0.034253 | 0.021193 | −31.73% | 16.55% |
| 16 / 512 / 73 | 9 | 0.019620 | 0.014505 | −23.21% | 5.27% |
| 16 / 512 / 79 | 15 | 0.025718 | 0.014991 | −38.75% | 4.79% |
| 16 / 4096 / 79 | 15 | 0.203091 | 0.134298 | −32.15% | 8.14% |
| 4 / 4096 / 79 | 15 | 0.047780 | 0.031238 | −33.33% | 12.15% |
| 64 / 4096 / 4097 | 1 | 37.386432 | 36.045671 | −1.05% | 7.38% |
| 64 / 4096 / 4111 | 15 | 34.206068 | 32.650728 | −1.65% | 3.19% |

- **对齐 N 控制组。** 4 对首轮为 16/512/64 +6.95%（A/A 7.44%）、16/4096/4096 −4.40%（1.71%）、64/4096/4096 −5.02%（0.12%）；8 对复测的中位变化为 +0.69%（A/A 37.71%）、+0.98%（34.46%）、−1.27%（37.36%）、−1.38%（40.85%），均在噪声内。反汇编确认 16×16 核心四个行实例的指令/长度与基线一致（仅栈偏移变化），尾块主循环 0 YMM 栈访问。
- **raw：** `benchmark-results/operators/gemm/20261216T082649Z_c2481462_54h5mmi_ncontig-masked-tail-outlined/`（`metadata.json`、`bench.cpp`、源码快照、`source.patch`、`library.sha256`、`linear_results.json`、`aligned_focus.json` 及日志）。被撤销的内联尾块实验在 `benchmark-results/operators/gemm/20261216T082522Z_c2481462_54h5mmi_ncontig-masked-tail/`。
- **结论。** Accepted（本机 N 连续尾列，测试/基准覆盖尾宽 1/7/8/9/15，方向性收益；小 N 代表形状 −10%～−41%，大 N 尾列约 −1%～−2%；对齐 N 无稳定回退）。Release 全量单测 5423 项通过（排除缺 fixtures 的 `CliMatrix/*`），`clang-format` 与文档链接检查通过。

## 合并 N 连续 Nx16 与共享 Nx16 微内核的验证

- **决策与范围。** 评估将 `AccumulateF32NContigTileNx16Avx2` 合并进 `AccumulateF32TileNx16Avx2`：统一模板增加 `rhs_k_stride` 参数（默认 `kGemmAvx2NR`），B 统一用 `_mm256_loadu_ps` 与 `b_row += rhs_k_stride`，`KUnroll` 支持 1/2/4。用独立实验库对 F32 blocked、packed-B、A32×B16、A16×B16 和 N 连续消费者做反汇编对比及 prepared Linear A/B。
- **身份与边界。** Core Ultra 9 285H / WSL2 / GCC 14.2.0 Release（`-O3 -DNDEBUG -mavx2 -mfma -fno-lto`）。基线为合并前双模板工作树，候选为统一模板实验库；只替换受影响 GEMM 对象的实验共享库，其余对象相同。`bench_consumers.cpp` 覆盖 F32 K 连续、packed-B、W16 F16、A16 F16 prepared Linear，N 连续使用此前 harness；每进程预热 2 次、`CLOCK_PROCESS_CPUTIME_ID` 5 批次中位数（目标 50 ms）、`taskset -c 2`；每形状 4 对 AB/BA + 2 对 A/A，边界形状追加 8 对 AB/BA + 3 对 A/A。库 SHA-256 与结果在 raw。
- **反汇编对比。** F32 blocked `<6,1>` 24 条/0 YMM 栈访问、`<4,4>` 69→68/0、`<2,4>` 38/0；packed-B `<6,4>`/`<4,4>`/`<2,4>` 91/65/38 次不变；A32×B16 97/69/38 不变；A16×B16 `<6,4>` 从 97 条/3 次 YMM 栈访问降到 85 条/0 次，`<4,4>` 69→65，`<2,4>` 38→37；N 连续 Nx16 循环保持 50/35/41/18 条、0 栈访问。
- **A/B 结果（负值表示统一模板更快；ms）。** 首轮 4 对：F32 blocked 16/4096/4096 +2.83%（A/A 6.51%）、64/4096/4096 +5.15%（37.88%）、13/512/512 +5.45%（5.29%）；packed-B 16/4096/4096 +1.96%（4.62%）、64/4096/4096 −3.10%（10.91%）；W16 16/4096/4096 +8.64%（10.83%）、64/4096/4096 −0.87%（11.61%）、49/512/512 −0.49%（9.72%）；A16 16/4096/4096 +0.52%（0.41%）、64/4096/4096 +1.62%（3.98%）、49/512/512 +4.32%（6.85%）；N 连续 16/4096/4096 +2.19%（5.98%）、64/4096/4096 −0.43%（18.36%）、16/512/79 +0.61%（3.17%）。8 对定向复测：F32 13/512/512 +0.43%（3.84%）、16/4096/4096 −1.90%（6.37%）、64/4096/4096 +1.04%（16.28%）；W16 16/4096/4096 +3.76%（8.42%）；A16 49/512/512 −2.80%（12.28%）、16/4096/4096 +1.88%（9.52%）；packed-B 16/4096/4096 −2.83%（8.81%）。所有复测变化均落在各自 A/A 波动范围内，反汇编无语义/溢写退化。
- **raw：** `benchmark-results/operators/gemm/20261216T101526Z_c2481462_54h5mmi_ncontig-merge-shared-nx16/`（`metadata.json`、`bench_consumers.cpp`、`results.json`、`focused_results.json`、日志、变体源码快照、`library.sha256`）。
- **结论。** Accepted（合并）。统一模板保留固定 stride 默认参数与运行期 stride 支持，共享消费者无稳定性能回退且 A16 6 行循环溢写消除；已在工作树将 N 连续 Nx16 路径切到 `AccumulateF32TileNx16Avx2`，删除 `AccumulateF32NContigTileNx16Avx2`。Release 全量单测 5423 项通过，聚焦 233 项通过，格式化与文档链接检查通过。

## FP32 AVX2 N 连续路径的 plan 与小 M 策略

- **决策与范围。** 将 N 连续路径从固定的“16 列主体 + masked 8 列尾块”改为 shape plan：`PlanF32NContigAvx2` 在 `kMaskedTailOnly`（`N<16`）、`kTinyM`（`M<=3, N>=16`：32 列 × 精确 1/2/3 行，`KC=64`，余下 <32 列由独立 16 列块 + masked 尾块覆盖）和 `kBlockedPanel`（`M>=4, N>=16`：原 16 列 × 6/4/2/1 行，`KC=128`）之间选择；选核谓词由 `M>=4,K>=128,N>=64` 改为 `K>=8`、`M==1?N>=64:N>=8`。目标是让小 M（含原被 scalar 挡住的 M=1/2/3）获得专门 AVX2 策略，同时避免 `N<8` 或单行 `N<64` 等 scalar 更快的极窄形状回退。生产路径为注册的 `cpu::linear_f32_w32_avx2_fma` prepared Linear，N 连续权重 `[N,K]`、strides `{1,N}`，计时包含完整执行期。
- **身份与边界。** Core Ultra 9 285H / WSL2 / GCC 14.2.0 Release（`-O3 -DNDEBUG -mavx2 -mfma -fno-lto`），commit `575fb4df` 加已有未提交 masked 尾变量重命名差异。基线库为改动前 `d4e4fde8...`，测量候选库为 `38dfb1bf...`，删除辅助 lambda 并把 `AccumulateF32TileNx32Avx2` 移入 `gemm_avx2_internal.h` 后最终库为 `cc241152...`（小 M 与 Nx8 tile 热循环仍 0 YMM 栈访问；完整 SHA-256、源码快照与 `source.patch` 在 raw）。每进程预热 2 次，`CLOCK_PROCESS_CPUTIME_ID` 5 个批次中位数（目标 50 ms），`taskset -c 2`；正式矩阵 25 个形状各 4 对 AB/BA + 2 对 A/A，聚焦 8 个形状各 8 对 AB/BA + 3 对 A/A；两侧均通过独立 harness 抽样 double oracle 校验。
- **反汇编与结构。** `AccumulateF32TileNx32Avx2<1,2>/<2,2>/<3,2>` 热循环 0 YMM 栈访问（Rows=3 使用单向量更新累加器避免 12 累加器溢写）；共享 `AccumulateF32TileNx16Avx2` 实例地址与机器码在基线与候选中一致；`RunNContigTinyMDriverAvx2` 以 `AM_NOINLINE` 保持独立，余列 helper 也独立于 blocked 入口，删除一层薄封装后由 `RunNContigPlanAvx2` 直接调用二者；`RunNContigDriverAvx2` 仍内联进 `RunGemmA32B32RhsNContigAvx2`（候选入口 0x27e 字节 vs 基线 0x243）。
- **结果：正式矩阵（prepared Linear，ms；负值表示候选更快）。**

| M / K / N | 基线 median | 候选 median | AB 中位变化 | A/A 最大绝对波动 |
|---|---:|---:|---:|---:|
| 1 / 4096 / 4096 | 5.45495 | 3.14817 | −35.86% | 9.54% |
| 1 / 4096 / 11008 | 13.5749 | 12.6656 | −7.17% | 5.49% |
| 1 / 512 / 512 | 0.022104 | 0.019775 | −5.37% | 67.41% |
| 1 / 4096 / 512 | 0.287867 | 0.250906 | −7.39% | 9.57% |
| 1 / 512 / 65 | 0.002514 | 0.002308 | −8.19% | 6.94% |
| 2 / 4096 / 4096 | 4.98886 | 3.65216 | −24.21% | 7.00% |
| 2 / 512 / 512 | 0.041573 | 0.022623 | −46.47% | 5.07% |
| 2 / 512 / 79 | 0.006643 | 0.003651 | −44.26% | 4.01% |
| 3 / 4096 / 4096 | 10.1556 | 4.09610 | −58.44% | 1.97% |
| 3 / 512 / 512 | 0.063403 | 0.024991 | −60.60% | 7.91% |
| 3 / 512 / 65 | 0.007150 | 0.002748 | −58.20% | 9.88% |
| 3 / 129 / 31 | 0.000933 | 0.000832 | −10.83% | 12.75% |
| 3 / 65 / 15 | 0.000366 | 0.000240 | −34.43% | 4.45% |
| 2 / 32 / 33 | 0.000182 | 0.000106 | −36.14% | 2.52% |
| 4 / 33 / 15 | 0.000220 | 0.000079 | −63.59% | 1.77% |
| 4 / 64 / 65 | 0.001072 | 0.000478 | −55.41% | 9.77% |
| 1 / 128 / 64 | 0.000373 | 0.000243 | −34.85% | 22.15% |
| 1 / 128 / 65 | 0.000410 | 0.000440 | +6.85% | 43.01% |
| 4 / 512 / 512 | 0.029948 | 0.030531 | +5.88% | 9.21% |
| 4 / 4096 / 4096 | 4.23554 | 4.52319 | +12.53% | 22.45% |
| 4 / 128 / 65 | 0.000841 | 0.000846 | +10.44% | 11.93% |
| 7 / 512 / 65 | 0.007183 | 0.006682 | +2.32% | 10.78% |
| 16 / 512 / 79 | 0.012709 | 0.013747 | +8.58% | 1.80% |
| 16 / 4096 / 4096 | 8.76140 | 8.80995 | +2.23% | 9.62% |
| 64 / 4096 / 4096 | 27.9417 | 27.8174 | +2.09% | 19.67% |

- **结果：聚焦 8 对复测（ms；负值表示候选更快）。**

| M / K / N | 基线 median | 候选 median | AB 中位变化 | A/A 最大绝对波动 |
|---|---:|---:|---:|---:|
| 1 / 4096 / 4096 | 4.90824 | 2.85241 | −42.58% | 4.32% |
| 2 / 4096 / 4096 | 5.30597 | 3.17385 | −39.26% | 12.96% |
| 3 / 4096 / 4096 | 10.0115 | 3.15729 | −68.49% | 7.78% |
| 4 / 4096 / 4096 | 4.68790 | 4.17903 | −1.77% | 13.51% |
| 16 / 4096 / 4096 | 10.0083 | 11.0366 | +10.27% | 24.46% |
| 64 / 4096 / 4096 | 27.4555 | 26.9630 | +3.35% | 17.90% |
| 4 / 128 / 65 | 0.000844 | 0.000768 | −4.69% | 12.65% |
| 1 / 128 / 65 | 0.000449 | 0.000476 | +6.01% | 5.92% |

- **解读。** 小 M 主形状与宽/窄 N 形状方向稳定：M=1/2/3 在 `K=N=4096` 的聚焦中位变化分别为 −42.58%/−39.26%/−68.49%，`M=3,K=512,N=512` 为 −60.60%，`M=3,K=512,N=65` 为 −58.20%，`M=2,K=512,N=79` 为 −44.26%，`M=4,K=64,N=65` 为 −55.41%。blocked 控制组与本轮无关的入口/策略代码共享同一组 16 列内核与主体循环指令；本轮 WSL2 控制组 A/A 波动偏大（正式 `1/512/512` 67.41%、聚焦 `16/4096/4096` 24.46%），`4/4096/4096` 聚焦 −1.77%、`16/4096/4096` 正式 +2.23%、`64/4096/4096` 正式 +2.09% 方向混合；`16/512/79` 正式 +8.58%（A/A 1.80%）单独列为 Needs More Data，不据此宣称回退或收益。`M=1,K=128,N=65` 等极小边界在 0.4 µs 量级，变化落在 A/A 范围；低于新谓词的 `M=1,N<64` 与 `N<8` 形状仍由 scalar 兜底。
- **raw：** `benchmark-results/operators/gemm/20261217T020218Z_575fb4df_54h5mmi_ncontig-plan-smallm/`（`metadata.json`、`bench.cpp`、`run_ab.py`、`baseline_source/`、`candidate_source/`、`source.patch`、`library.sha256`、`linear_results.json`、`focused_results.json`、`linear_ab.log`、`focused_ab.log`）。
- **结论。** Accepted（本机 prepared Linear：N 连续 plan 分派、小 M `kTinyM` 策略与收紧后的选核谓词；覆盖正式 25 形状与聚焦 8 形状；Release 全量单测通过、聚焦测试通过）。blocked 大形状控制与跨机器阈值需在裸机复核，仍为 Needs More Data。

## FP32 AVX2 小 M 余列共用 K panel 循环

- `kTinyM` 剩余 17～31 列时，在同一个 KC=128 循环内执行完整 `Nx16` 块和剩余的 masked `Nx8` 块，以减少第二次遍历 K 的循环开销。恰好 16 列使用编译期特化移除 masked 分支。验收以独立 reference 对拍通过、对照形状在 A/A 噪声范围内为准。
- 基线为 `73476e39` 加起始工作树的参数重命名，候选补丁和两侧库的校验和保存在原始目录。环境为本机 WSL2、GCC 14.2.0 Release。用 `run_ab.py` 测量 `cpu::linear_f32_w32_avx2_fma` 的 N 连续权重热缓存路径，`taskset -c 2`，准备、绑定与 double oracle 校验在计时外。每进程预热 2 次，记录 5 个目标 20 ms 批次的 CPU 时间。正式矩阵 14 个形状各 6 对 AB/BA 和 3 对 A/A，聚焦 5 个形状各 8 对 AB/BA 和 4 对 A/A。
- 78 项 GEMM、Linear、MatMul 相关单测通过。小 M 对拍覆盖 `M=1/2/3, K=129`，新增 `N=49/56/57/63` 检查 32 列主体之后的混合余列和输出 padding。反汇编确认最终实现的恰好 16 列 K 循环和通用 masked driver 的指令与基线一致。
- 第一版在 K 循环内判断是否有 masked 列，`M/K/N=3/512/48` 聚焦中位延迟增加 6.84%（A/A 最大 9.76%，8 对中 7 对变慢）。特化后，该形状正式为 −1.98%、聚焦为 +1.21%（A/A 最大分别为 8.28% 和 23.19%）。混合余列的 `3/512/57`、`3/512/63` 聚焦分别为 +1.91% 和 +0.82%，对应 A/A 为 6.13% 和 7.53%。`3/129/31` 的正式中位延迟下降 9.40%，聚焦下降 7.50%，聚焦 A/A 为 11.54%。
- 原始记录位于 `benchmark-results/operators/gemm/20261217T063951Z_73476e39_54h5mmi_ncontig-remainder-k/`，含两版候选、构建身份、运行脚本、独立进程采样、反汇编及测试 XML。结论为 **Accepted（余列循环重构）**。性能变化在本机复测噪声内，提速结论为 **Needs More Data**。

## FP32 AVX2 K 连续 3×2 尾列直接从寄存器归约

- 在 `ComputeF32KContigRemainderTileAvx2<3, 2>` 中显式命名 6 个 YMM 累加器和水平归约后的标量。每个输出沿用原有 K8 FMA、水平归约和标量 K 尾顺序。目标是降低 `N=2/3` 的短 K 延迟，以 reference 对拍通过、去掉 YMM 栈流量、对照形状无超出 A/A 波动的可复现回退为验收条件。
- 基线为 `73476e39` 加起始工作树差异，候选使用同一配置。GCC 14.2.0 Release，WSL2 guest CPU 2，单线程。用 `run_ab.py` 执行注册的 `cpu::linear_f32_w32_avx2_fma`，权重逻辑形状 `[N,K]`、strides `{K,1}`，热缓存。选核、绑定、抽样 double oracle 与输出校验均在计时外。正式矩阵 17 个形状各 6 对 AB/BA 和 3 对 A/A，聚焦矩阵 8 个形状各 8 对 AB/BA 和 4 对 A/A。每进程预热 2 次，取 5 个目标 20 ms 的 CPU 时间批次中位数，聚焦复测使用至少 2 ms 的试跑校准批次数。
- 96 项 GEMM、Linear、MatMul 相关测试通过。新增对拍覆盖 K8 和 K16 边界、padded stride、独立 2 列以及 4 列主体之后的 2/3 列余数。两轮每个 A/B 对的全输出哈希相同。反汇编显示该实例从 1225 B 降至 1001 B，去掉了 192 B 的栈上清零及 6 次 YMM 写回和后续重读。
- `M/K/N=3/16/2` 的配对中位延迟正式下降 10.41%、聚焦下降 16.61%，A/A 最大波动分别为 13.75% 和 6.40%。`3/8/2` 聚焦下降 14.75%，A/A 最大波动 9.21%。`3/257/6` 聚焦下降 7.17%，A/A 最大波动 9.21%。控制形状 `3/129/4` 聚焦增加 6.04%，A/A 最大波动 10.05%。正式矩阵的 `3/4096/4098` 变化为 −0.48%，A/A 最大波动 4.91%。
- 原始数据位于 `benchmark-results/operators/gemm/20261217T071239Z_73476e39_54h5mmi_kcontig-residual-3x2/`，含补丁、共享库校验和、测试 XML、反汇编、脚本和逐进程样本。结论为 **Accepted（本机 3×2 栈流量优化）**，短 K 窄输出在聚焦复测中受益，常规大投影的提速结论为 **Needs More Data**。

## FP32 AVX2 K 连续尾列共用寄存器累加模板

- 用同一个 `ComputeF32KContigRemainderTileAvx2<Rows, Cols>` 实现六种行列组合，按编译期维度裁剪加载、累加和写回。基线为 `73476e39` 加起始工作树的 3×2 特化和 N 连续余列改动。最终候选用独立的 3×2 转发入口控制内联，该入口在 Release 中为 998 B，基线特化为 1001 B，两侧均无 YMM 栈读写。
- 使用同机 WSL2、GCC 14.2 Release、`taskset -c 2`，测试注册并绑定后的 `cpu::linear_f32_w32_avx2_fma`，权重 K 连续且热缓存。每进程预热 2 次，经过至少 2 ms 的校准后取 5 个目标 20 ms 批次的 CPU 时间。正式矩阵 20 个形状各 6 对 AB/BA 和 3 对 A/A，复测 7 个形状各 8 对 AB/BA 和 4 对 A/A。
- 96 项相关单测通过，其中尾列对拍涵盖六种行列组合、K8/K16 前后及行 stride padding。所有配对的全输出哈希一致。全部内联的初版在 `M/K/N=3/512/2` 上延迟增加 7.22%（A/A 3.06%）。保留调用边界后，该形状正式矩阵为 +0.47%，聚焦为 +6.00%（A/A 分别为 5.31% 和 9.61%）。最终版 `12/513/34` 正式为 +18.42%、聚焦为 −0.94%（聚焦 A/A 9.42%）。`1/129/1` 和 `3/16/2` 聚焦变化分别为 +9.03% 和 +3.77%，均在各自 A/A 波动内。
- 原始记录位于 `benchmark-results/operators/gemm/20261217T071855Z_73476e39_54h5mmi_kcontig-residual-template/`，含两版候选、基线补丁、共享库校验和、汇编、逐进程样本与测试 XML。结论为 **Accepted（共用模板与保留 3×2 调用边界）**，性能结论限于本机复测覆盖的形状和噪声范围。

## FP32 AVX2 K 连续 3×2 尾列直接调用共用模板

- 移除 3×2 转发入口，基线为上一轮保留入口的库，重建后的候选与上一轮内联候选的共享库校验和一致。96 项相关单测通过，所有 A/B 对的全输出哈希一致。
- 沿用上一轮 GCC 14.2 Release、WSL2 guest CPU 2 和 K 连续 prepared Linear 热缓存计时。用 `run_ab.py` 对 7 个形状各采集 8 对 AB/BA 和 4 对 A/A。`M/K/N=3/16/2` 与 `3/512/2` 的配对中位延迟分别增加 1.97% 和 1.96%，各自 A/A 最大波动为 20.37% 和 44.09%。`12/513/34` 和 `3/4096/4098` 的变化分别为 −1.59% 和 −0.85%。本轮全部变化均落在各自 A/A 波动内。
- 原始记录位于 `benchmark-results/operators/gemm/20261217T072618Z_73476e39_54h5mmi_kcontig-residual-direct-call/`。结论为 **Accepted（删除转发入口）**，适用性能证据为本机聚焦对照。

## FP32 AVX2 K 连续三行尾块按 B 列累加后两行

- 在 `ComputeF32KContigRemainderTileAvx2` 的 K8 循环中，共享 B 向量加载和第一行计算。编译期选择三行或两行，三行分支按 B 列更新后两行。各输出沿用原来的 K 累加顺序。基线为 `2c6ff9c4` 加改动前的工作树差异，验收条件为独立 reference 对拍、3×2 K8 循环及归约无 YMM 栈读写、聚焦性能处于 A/A 波动范围。
- 同机 GCC 14.2 Release、WSL2 guest CPU 2，复用热缓存 K 连续 prepared Linear 计时。9 个形状各采集 8 对 AB/BA 和 4 对 A/A，每进程取 5 个目标 20 ms 批次。96 项相关单测通过，所有配对的全输出哈希一致。两侧的 3×2 K8 循环均有 6 条向量 FMA，循环和水平归约均无 YMM 栈读写。
- 配对中位延迟变化为 −2.96% 至 +2.88%，均在各自的 A/A 波动内。`M/K/N=3/16/2` 为 +2.64%（A/A 最大 4.71%），`3/512/2` 为 −2.96%（A/A 最大 10.18%）。原始记录位于 `benchmark-results/operators/gemm/20261217T084415Z_2c6ff9c4_54h5mmi_kcontig-remainder-row-branches/`。结论为 **Accepted（行数分支改造）**，提速结论为 **Needs More Data**。

## FP32 AVX2 K 连续尾块统一标量与 K8 行数分支

- 标量 K 尾共享 B 加载和第一行计算，三行分支按 B 列更新后两行，两行分支只更新第二行。每个输出沿用原来的 K 累加顺序。基线为上一条记录的候选库，候选以相同配置构建。
- 同机 GCC 14.2 Release、WSL2 guest CPU 2，沿用 K 连续 prepared Linear 的热缓存计时。8 个形状各采集 8 对 AB/BA 和 4 对 A/A，每进程取 5 个目标 20 ms 批次。96 项相关单测通过，所有 A/B 对的全输出哈希一致。
- 配对中位延迟变化为 −4.10% 至 +4.82%，均处于各自的 A/A 波动内。`M/K/N=3/15/2` 带 7 个标量 K 元素，变化为 −3.38%（A/A 最大 15.64%）。原始记录位于 `benchmark-results/operators/gemm/20261217T085947Z_2c6ff9c4_54h5mmi_kcontig-scalar-tail-row-branches/`。结论为 **Accepted（标量尾行数分支调整）**，提速结论为 **Needs More Data**。

## FP32 AVX2 K 连续四列微核共用行数模板

- 将 1×4、2×4、3×4 归并到 `ComputeF32KContigTileNx4Avx2<Rows>`。单行保留 K16 双累加链、可选的 K8 步和链合并顺序，双行和三行保留 K8 逐列复用 B。各实例共用归约、标量 K 尾和写回逻辑。验收条件为 reference 对拍和输出哈希一致，K 热循环无 YMM 栈读写，性能变化在相应 A/A 波动范围内。
- 基线为上一条记录的候选库，使用同机 GCC 14.2 Release、WSL2 guest CPU 2。复用 K 连续热缓存的 prepared `cpu::linear_f32_w32_avx2_fma` 计时。20 个形状各 6 对 AB/BA 和 3 对 A/A，每进程取 5 个目标 20 ms 批次。
- 96 项相关单测通过，所有 A/B 对的全输出哈希一致。1×4、2×4、3×4 热循环分别为 13、17、22 条指令，与基线一致，均无 YMM 栈读写。配对中位延迟变化为 −3.45% 至 +6.30%，均在各自 A/A 波动内。`M/K/N=3/4096/4096` 为 +0.09%（A/A 最大 2.17%），`3/8/4` 为 +6.30%（A/A 最大 9.37%）。
- 原始记录位于 `benchmark-results/operators/gemm/20261217T091954Z_2c6ff9c4_54h5mmi_kcontig-nx4-template/`。结论为 **Accepted（四列微核模板归并）**，性能判断限于本机测量形状。

## FP32 AVX2 K 连续余列 K16 双累加链

- 验证 K16 双链能否缩短窄 tile 的 FMA 依赖。先在全部六种行列组合上试验，再把启用范围收窄到 `1×1`、`1×2`、`2×1` 且 `K >= 16`。以 reference 容差通过、K 热循环无 YMM 栈读写、重复的窄输出收益高于 A/A 波动且对照形状无可重复回退为验收条件。
- 基线为 `f52dee1f` 加 `baseline.patch` 中的工作树改动。`candidate.patch` 启用全部组合，`selected.patch` 仅启用上述三种组合。三者使用同机 WSL2 guest CPU 2、单线程 GCC 14.2 Release（`-O3 -mavx2 -mfma`）。构建 `AetherMind` 和 `aethermind_unit_tests`，先运行 `CPUKernelGemmAvx2.KContigRemainderTilesMatchReference`，最终版本共通过 117 项 GEMM、Linear、MatMul 相关单测。
- 两轮均用 `run_ab.py` 和 `shapes.txt` 测试 29 个形状，收窄版设置 `GEMM_AB_CANDIDATE=selected`。通过注册的 `cpu::linear_f32_w32_avx2_fma` 执行 K 连续 prepared Linear，准备、绑定和独立 FP64 对拍均在计时之外。每形状 8 对交错 AB/BA、4 对 A/A，每进程取 5 个目标 20 ms 的 CPU 时间批次。窄输出逐元素对拍，宽输出抽样对拍。改变累加顺序的形状允许在容差内出现不同的 FP32 位模式。
- 最终版三种双链循环分别有 2、4、4 条 YMM FMA，每次推进 K16，均无 YMM 栈读写。下表中 A/B 为配对中位延迟变化，A/A 为配对变化的最大绝对值。

| M/K/N | 基线 / 候选中位延迟（ns） | A/B | A/A |
|---|---:|---:|---:|
| `1/512/1` | 87.87 / 54.66 | −38.53% | 4.98% |
| `1/512/2` | 84.21 / 55.28 | −33.83% | 15.69% |
| `2/512/1` | 81.84 / 54.55 | −34.00% | 28.21% |
| `1/4096/1` | 507.43 / 269.51 | −46.21% | 26.09% |
| `1/4096/2` | 514.11 / 309.04 | −40.41% | 14.04% |
| `2/4096/1` | 531.78 / 338.13 | −37.14% | 36.76% |

- 全部组合启用时，`3/16/2` 回退 +13.15%（A/A 11.91%），且 `2/4096/2`、`3/4096/1`、`3/4096/2` 的变化处于各自 A/A 波动内。收窄后，`2/4096/2` 首轮 +4.58%（A/A 4.06%），复测 +2.23%（A/A 4.95%）。`1/16/1` 两轮分别为 +10.30% 和 +2.75%，均处于各自 A/A 波动内。`2/4096/1` 复测 −34.07%（A/A 9.49%）。三组 `K=4096` 宽投影对照的变化在 −1.23% 至 +1.57%，均处于各自 A/A 波动内。
- 原始记录位于 `benchmark-results/operators/gemm/20261218T022642Z_f52dee1f_54h5mmi_kcontig-remainder-dual-chain/`，含补丁、构建环境和校验和、测试 XML、反汇编与逐进程测量。结论为 **Accepted（仅启用 `1×1`、`1×2`、`2×1` 的 K16 双链）**。全部组合启用为 **Rejected**。收益限于本机测量的窄输出形状。

## FP32 AVX2 K 连续 2×2 余列启用 K16 双累加链

- 对比目前使用 K8 单链的 `2×2`，验证将它纳入双链后的窄输出和带 Nx4 主体的性能。基线为 `f52dee1f` 加 `baseline.patch`，共享库校验和与上一条记录的收窄版一致。`candidate.patch` 从 K=16 启用 `2×2` 双链，`short-k-single.patch` 将门槛设为 K=32，短 K 走 K8 单链。
- 同机 GCC 14.2 Release、WSL2 guest CPU 2、单线程。沿用 `run_ab.py`、`shapes.txt` 和热缓存 FP32 K 连续 prepared `cpu::linear_f32_w32_avx2_fma`，绑定和 FP64 对拍在计时外。两版分别测 24 和 27 个形状，每形状取 8 对 AB/BA、4 对 A/A，每进程 5 个目标 20 ms 的 CPU 时间批次。最终版再按相同方式复测 7 个形状。
- 初版 `2/31/2` 的 8 对均较慢，配对中位回退 +18.48%（A/A 最大绝对值 11.58%）。设 K=32 门槛后，首测 +1.69%（A/A 14.57%），复测 +4.09%（A/A 9.13%）。下表均为最终版首测数据。`2/512/2` 复测 −27.46%（A/A 10.44%），`2/4096/2`、`2/4097/2`、`2/11008/2` 复测分别为 +0.04%、+3.36%、+3.11%，均在各自 A/A 波动内。宽投影和其余 tile 对照的正向延迟变化也处于 A/A 波动内。

| M/K/N | 基线 / 候选中位延迟（ns） | 配对 A/B | A/A 最大绝对值 |
|---|---:|---:|---:|
| `2/512/2` | 84.46 / 59.01 | −29.84% | 10.62% |
| `2/512/6` | 158.00 / 134.03 | −15.85% | 24.03% |
| `2/2048/2` | 276.16 / 168.20 | −39.77% | 11.46% |
| `2/4096/2` | 570.42 / 551.95 | −3.09% | 16.76% |
| `2/11008/2` | 1525.32 / 1593.79 | +1.34% | 23.89% |

- 两版通过 `CPUKernelGemmAvx2.KContigRemainderTilesMatchReference`，最终版通过 117 项 GEMM、Linear、MatMul 相关单测。最终版 `2×2` 双链循环每 K16 执行 8 条向量 FMA，没有 YMM 栈读写。首测短 K 的输出哈希与基线一致，双链结果通过 FP64 容差对拍。
- 原始记录位于 `benchmark-results/operators/gemm/20261218T025106Z_f52dee1f_54h5mmi_kcontig-2x2-dual-chain/`，含补丁、构建和测试记录、库校验和、反汇编及逐进程样本。结论为 **Accepted（`2×2` 在 K≥32 时使用双链）**。K=16 门槛为 **Rejected**，原因是短 K 回退。

## FP32 AVX2 K 连续三行余列按 B 列组织 K8 循环

- 三行余列先按 B 的第一列更新三行，再在同一个 `Cols == 2` 编译期分支内加载第二列并更新三行。基线为 `f52dee1f` 加 `baseline.patch`，源码补丁和共享库校验和与上一条记录的最终版一致。接受条件为 reference 对拍、输出位模式一致、K8 循环无 YMM 栈读写，以及热缓存实际路径无超出 A/A 波动的可重复回退。
- 同机 GCC 14.2 Release、WSL2 guest CPU 2、单线程。用 `run_ab.py` 和 `shapes.txt` 测试 16 个 K 连续 prepared `cpu::linear_f32_w32_avx2_fma` 形状，随后复测 3 个形状。每形状 8 对 AB/BA、4 对 A/A，每进程 5 个目标 20 ms 的 CPU 时间批次。准备、绑定和独立数值对拍均在计时之外。
- 117 项 GEMM、Linear、MatMul 相关单测通过，所有 A/B 对的全输出哈希相同。`3×2` K8 循环两侧均为 14 条指令，其中 6 条向量 FMA，没有 YMM 栈读写。`3×1` 所在的驱动汇编一致。首轮配对中位延迟变化为 −2.70% 至 +6.71%，均在各自 A/A 波动内。`3/512/2` 为 −1.33%（A/A 10.65%），`3/4096/2` 为 −2.25%（A/A 12.07%）。`3/17/2`、`3/512/1`、`3/512/6` 复测分别为 −2.43%、−2.77%、−0.42%，均在各自 A/A 波动内。
- 原始记录位于 `benchmark-results/operators/gemm/20261218T030543Z_f52dee1f_54h5mmi_kcontig-3row-group-columns/`，含补丁、测试 XML、共享库校验和、反汇编和逐进程样本。结论为 **Accepted（合并三行 K8 循环中的第二列分支）**。

## FP32 AVX2 K 连续一行和两行余列统一双链门槛

- 将 `1×1`、`1×2`、`2×1` 的 K16 双链门槛从 16 改为 32，与 `2×2` 共用门槛和 K8 余段循环。基线为 `f52dee1f` 加 `baseline.patch`，源码补丁和共享库校验和与上一条记录的候选一致。验收条件为独立 reference 对拍、双链主循环无 YMM 栈读写，以及短 K 和长 K 对照无超出 A/A 波动的可重复回退。
- 同机 GCC 14.2 Release、WSL2 guest CPU 2、单线程。用 `run_ab.py` 和 `shapes.txt` 测试 33 个热缓存 FP32 K 连续 prepared `cpu::linear_f32_w32_avx2_fma` 形状，另取 8 个形状复测，再复测一次 `1/4096/2`。每形状 8 对 AB/BA、4 对 A/A，每进程 5 个目标 20 ms 的 CPU 时间批次。准备、绑定和独立 FP64 对拍均在计时外。
- `K=16～31` 的 15 个测点中，`1×1`、`1×2`、`2×1` 的配对中位延迟变化分别为 −5.72% 至 +1.44%、−14.14% 至 +0.01%、−5.73% 至 +4.20%。`1/31/2` 由 29.38 ns 降至 24.93 ns，配对变化 −14.14%（A/A 最大绝对值 5.15%），复测 −11.47%（A/A 6.04%）。`1/4096/2` 两轮为 +6.17% 和 +2.93%，A/A 分别为 7.25% 和 8.15%。`1/4096/4098` 首测 +4.80%（A/A 5.76%），复测 +0.68%（A/A 14.07%）。全部测量中的正向延迟变化均在相应 A/A 波动内。
- 117 项 GEMM、Linear、MatMul 相关单测通过。`K=16～31` 的小 tile 改变了浮点累加顺序，结果符合 FP64 对拍容差。区间之外的所有 A/B 输出哈希一致。三种小 tile 的 K16 主循环指令数与基线一致，均无 YMM 栈读写。
- 原始记录位于 `benchmark-results/operators/gemm/20261218T031634Z_f52dee1f_54h5mmi_kcontig-uniform-k32/`，含补丁、测试 XML、共享库校验和、反汇编和逐进程样本。结论为 **Accepted（一行和两行余列统一用 K=32 门槛）**。

## FP32 AVX2 K 连续一行和两行余列直接展开 K8 计算

- 将 `accumulate8` lambda 的调用展开到 K16 循环的两个 K8 块和 K8 余段循环中。基线为 `c6f3e98d`，候选为该提交加 `candidate.patch`。验收条件为独立 reference 对拍、输出位模式一致、向量热循环无 YMM 栈读写和生产路径无可重复的性能回退。
- 同机 GCC 14.2 Release、WSL2 guest CPU 2、单线程。用 `run_ab.py` 和 `shapes.txt` 测试 24 个热缓存 FP32 K 连续 prepared `cpu::linear_f32_w32_avx2_fma` 形状，并复测 3 个形状。每形状 8 对 AB/BA、4 对 A/A，每进程 5 个目标 20 ms 的 CPU 时间批次。准备、绑定和独立 FP64 对拍在计时之外。
- 117 项 GEMM、Linear、MatMul 相关单测通过，所有 A/B 对的全输出哈希一致。四种 tile 的 K8 和 K16 热循环指令数一致，`2×2` 的 K16 循环交换了首个输出的两条累加链所用的寄存器，热循环均无 YMM 栈读写。首测配对中位延迟变化为 −5.02% 至 +5.88%。`3/512/2` 首测 +5.88%（A/A 最大 5.73%），复测 −3.89%（A/A 24.38%）。`1/512/2` 和 `2/512/2` 复测分别为 +1.18% 和 +1.72%，均在各自 A/A 波动内。
- 原始记录位于 `benchmark-results/operators/gemm/20261218T040157Z_c6f3e98d_54h5mmi_kcontig-direct-fma/`，含补丁、测试 XML、共享库校验和、反汇编和逐进程样本。结论为 **Accepted（直接展开 K8 计算）**。

## FP32 AVX2 K 连续余列按输出组织 K16 双链

- K16 循环对同一个输出成对更新两条累加链，并让两个 K8 块共用行列编译期条件。基线为 `c6f3e98d` 加 `baseline.patch`，源码补丁和共享库校验和与上一条记录的候选一致。验收条件为 reference 对拍、输出位模式一致、向量热循环无 YMM 栈读写和实际调用无可重复的性能回退。
- 同机 GCC 14.2 Release、WSL2 guest CPU 2、单线程。用 `run_ab.py` 和 `shapes.txt` 测试 23 个热缓存 FP32 K 连续 prepared `cpu::linear_f32_w32_avx2_fma` 形状，并复测 5 个形状。每形状 8 对 AB/BA、4 对 A/A，每进程 5 个目标 20 ms 的 CPU 时间批次。准备、绑定和独立 FP64 对拍在计时之外。
- 117 项 GEMM、Linear、MatMul 相关单测通过，所有 A/B 对的全输出哈希相同。`2×2` 双链仍是 19 条循环指令，其中 8 条为向量 FMA，四种 tile 的 K16 主循环均无 YMM 栈读写。首测配对中位延迟变化为 −17.37% 至 +7.27%，各测点中延迟增幅均位于 A/A 波动内。`2/512/2` 和 `2/4096/2` 分别为 −1.40% 和 +1.43%。`2/4096/1` 首测和复测分别为 −17.37%（A/A 11.16%）和 −17.76%（A/A 23.14%）。`1/512/1` 首测 +7.27%（A/A 14.52%），复测 +4.40%（A/A 7.56%）。
- 原始记录位于 `benchmark-results/operators/gemm/20261218T041533Z_c6f3e98d_54h5mmi_kcontig-group-k16-outputs/`，含补丁、测试 XML、共享库校验和、反汇编和逐进程样本。结论为 **Accepted（按输出合并 K16 循环中的双链更新）**。

## FP32 AVX2 K 连续余列按 B 列组织标量 K 尾

- 标量循环先计算第一列，再在同一个 `Cols == 2` 分支加载第二列并更新有效行。各行的 A 标量供两列复用。基线为 `c6f3e98d` 加 `baseline.patch`，源码补丁和共享库校验和与上一条记录的候选一致。接受条件为 reference 对拍、输出位模式一致、向量热循环无额外栈读写和实际调用无可重复的性能回退。
- 同机 GCC 14.2 Release、WSL2 guest CPU 2、单线程。用 `run_ab.py` 和 `shapes.txt` 测试 28 个热缓存 FP32 K 连续 prepared `cpu::linear_f32_w32_avx2_fma` 形状，覆盖六种 tile 和 1～7 个标量尾元素，并复测 3 个形状。每形状 8 对 AB/BA、4 对 A/A，每进程 5 个目标 20 ms 的 CPU 时间批次。准备、绑定和独立 FP64 对拍在计时外。
- 117 项 GEMM、Linear、MatMul 相关单测通过，所有 A/B 对的全输出哈希一致。向量主循环的指令数一致，均无 YMM 栈读写。`2×2` 和 `3×2` 实例的函数体分别从 969 B、1016 B 降至 927 B、969 B。首测配对中位延迟变化为 −10.50% 至 +4.12%，均在各自 A/A 波动内。`2/7/2`、`3/7/2`、`3/39/2` 复测分别为 −3.06%、+3.97%、+2.85%，A/A 分别为 16.55%、7.64%、6.92%。
- 原始记录位于 `benchmark-results/operators/gemm/20261218T043826Z_c6f3e98d_54h5mmi_kcontig-scalar-tail-by-column/`，含补丁、测试 XML、共享库校验和、反汇编和逐进程样本。结论为 **Accepted（按列合并标量 K 尾）**。
- 后续将标量 K 尾改为外层按 `Rows` 分支、内层按 `Cols` 判断。GCC Release 共享库与本节受测候选逐字节一致，117 项相关单测通过。验证记录位于 `benchmark-results/operators/gemm/20261218T044705Z_c6f3e98d_54h5mmi_kcontig-scalar-tail-by-row/`。

## FP32 AVX2 N 连续五层直连宏分块

- 单线程 N 连续 FP32 的 registered/prepared Linear 和 MatMul 对照原 `Kc → Nr → Mr` 与候选 `Nc → Kc → Mc → Nr → Mr`。两侧使用相同的 `KC=128`、微核和尾块。验收要求独立 FP64 对照通过、有限输出与基线逐位一致、收益超出组内 A/A 且控制组无可重复回退。
- 基线为 `c1e20b0c` 加原有小 M 步幅局部变量改动，见 raw `baseline.patch`。候选只替换 GEMM 翻译单元，使用同一 GCC 14.2 Release 配置（`-O3 -DNDEBUG -mavx2 -mfma -fno-lto`）。`default` 使用重构后的三层路径。候选库在同一个注册入口强制选择五层主体，小 M 与尾列仍按原策略。descriptor 为 `cpu::linear_f32_w32_avx2_fma` 或 `cpu::matmul_f32_avx2_fma`，两者均为 plain。
- `bench.cpp` 经 `CpuBackend::PrepareKernel` 和同一 params builder 绑定。`run_ab.py screen` 比较仅 `NC=128`、仅 `MC=96`、以及 `NC=128/256/512` 与 `MC=48/96/192` 的选点。`run_ab.py qualified` 对三层重构和 `NC=128/512, MC=96` 每形状采 4 对交错独立进程 AB/BA 与 4 对 A/A。固定 guest CPU 2，每进程预热后采 5 次 CPU 时间。准备、绑定、逐位哈希与抽样 FP64 对照在计时外。Streaming 轮转至少两份权重且总权重字节不少于 48 MiB。PMU 工具缺少匹配的 WSL2 内核版本，未采计数器。

| Prepared 路径与 M / K / N | 三层重构 | NC128 / MC96 | NC512 / MC96 | A/A 最大绝对变化 |
|---|---:|---:|---:|---:|
| Linear hot，16 / 4096 / 4096 | −2.52% | +61.20% | +21.21% | 44.36% |
| Linear hot，64 / 4096 / 4096 | −1.72% | +23.85% | +7.85% | 30.60% |
| Linear hot，128 / 4096 / 4096 | −0.96% | +13.32% | +3.97% | 3.33% |
| Linear hot，128 / 4096 / 4096，B 行距 4109 | −3.29% | −3.59% | +6.63% | 11.14% |
| Linear hot，512 / 4096 / 4096 | +0.57% | −21.53% | −21.36% | 0.77% |
| Linear streaming，64 / 4096 / 4096 | −5.82% | +25.70% | +14.61% | 14.43% |
| MatMul hot，128 / 4096 / 4096 | +1.93% | +13.92% | +4.37% | 18.08% |

表中使用各 A/B 对的延迟变化中位数，负值表示候选更快。`run_ab.py large-m-followup` 按同一协议复测 `NC=128, MC=96`。在 `M=512, K=N=4096`，streaming Linear 降低 23.23%（A/A 最大 19.76%），hot MatMul 降低 21.98%（A/A 最大 12.03%），两者各 4 对方向一致。Hot Linear 在 `M=384` 降低 21.22%（A/A 最大 20.76%），变化与噪声边界接近。

所有 A/B 对的全输出哈希一致，抽样 FP64 对照通过。Release 912 项聚焦测试在默认分派和强制五层主体的实验库中均通过。使用同一 ASan/UBSan 构建的库和 GEMM、MatMul 测试对象链接聚焦程序，11 项测试通过。沙箱中的 LeakSanitizer 无法检查进程，聚焦测试以 `detect_leaks=0` 运行。GCC 输出的 `4×16` 和 `6×16` K2 微核分别为 671 和 919 字节，基线与两种候选五层库的对应函数体逐字节一致，主循环分别执行 16 和 24 条 FMA，均无 YMM 栈访问。

**Rejected（全局启用）。** `M=512` 组有稳定收益，`M=16` 与 `M=128` 的部分大投影有回退，带 padding 的相邻布局也未达收益门禁。保留 `NC=128, MC=96` 的独立候选。可启用的形状和步幅范围仍需更宽的测量矩阵及跨机复核，生产入口采用三层驱动。

- 原始记录位于 `benchmark-results/operators/gemm/20261221T015744Z_c1e20b0c_54h5mmi_ncontig-macro-blocks/`，保留源文件、库校验和、进程样本、构建与复现实验脚本。

后续实现已将生产入口的 `kBlockedPanel` 主体切换到 `NC=128, KC=128, MC=96` 的五层驱动。上述裁决和数据对应切换前的实验版本。[当前实现说明](../cpu-gemm-optimization.md#fp32-avx2-n-连续直连五层循环)

## FP32 AVX2 N 连续五层驱动的临时 B 打包

- 基线为 `9cd67ba6` 的生产五层直连驱动。实验库仅替换 GEMM 翻译单元。两侧均使用 `NC=128, KC=128, MC=96` 和相同的微核源码。候选在每个 `(Nc, Kc)` 把有效 B 元素复制成 `[16 列块][K][16 列]` 面板，供所有 `Mc` 复用。A 保留原始行距，尾块继续走原路径。缓冲为 64 KiB，按 64 字节对齐。GCC 报告候选驱动的栈帧上限为 66,000 字节。
- GCC 14.2 Release（`-O3 -DNDEBUG -mavx2 -mfma -fno-lto`），WSL2 guest CPU 2，单线程。`bench.cpp` 通过真正注册的 `cpu::linear_f32_w32_avx2_fma` 和 `cpu::matmul_f32_avx2_fma` 绑定 N 连续 FP32 plain 视图。每形状 4 对独立进程 AB/BA、3 对 A/A，每进程预热后取 5 批 CPU 时间中位数。计时包括算子内每次复制，权重初始化、绑定和数值对照在计时外。Streaming 轮转至少两份 B，总大小至少 48 MiB。
- 15 组基准的全输出和 padding 哈希在所有 A/B 对中相同，抽样 FP64 对照通过。启用候选库后 912 项 Release 聚焦测试通过。另对候选翻译单元和 harness 开启 ASan/UBSan，8 个经过真实绑定的最短有效存储、宏块和尾块用例通过，输出哈希与 Release 基线相同。沙箱运行使用 `detect_leaks=0`，此处仅记录 ASan/UBSan 结果。

| Prepared 路径 | M / K / N | B 行距（FP32 元素） | 五层直连 ms | 打包 B ms | 配对延迟变化中位数 | A/A 最大绝对变化 |
|---|---|---:|---:|---:|---:|---:|
| Linear hot | 16 / 128 / 512 | 512 | 0.0271 | 0.0330 | +21.99% | 15.99% |
| Linear hot | 16 / 4096 / 4096 | 4096 | 18.1113 | 12.8270 | −29.55% | 11.17% |
| Linear hot | 64 / 4096 / 4096 | 4096 | 41.9024 | 28.1738 | −29.51% | 18.47% |
| Linear hot | 128 / 4096 / 4096 | 4096 | 74.5777 | 45.5749 | −38.57% | 17.24% |
| Linear hot | 128 / 4096 / 4096 | 4109 | 42.3051 | 42.6480 | +0.77% | 23.93% |
| Linear hot | 512 / 4096 / 4096 | 4096 | 294.2788 | 196.9632 | −31.36% | 3.98% |
| Linear streaming | 64 / 4096 / 4096 | 4096 | 38.7235 | 25.4322 | −34.37% | 8.46% |
| Linear streaming | 128 / 4096 / 4096 | 4096 | 69.9372 | 44.4107 | −36.03% | 15.53% |
| Linear hot | 64 / 4096 / 11008 | 11008 | 85.0487 | 63.9853 | −25.05% | 3.68% |
| MatMul hot | 128 / 4096 / 4096 | 4096 | 66.5782 | 51.2872 | −22.96% | 53.40% |
| MatMul streaming | 192 / 1024 / 2048 | 2048 | 9.6835 | 7.1996 | −24.17% | 22.37% |

两列耗时为每侧进程中位数的中位数。负的配对变化表示打包版本耗时下降。原始样本、候选补丁、共享库校验和、测试、反汇编和复现命令保存于 `benchmark-results/operators/gemm/20261221T054006Z_9cd67ba6_54h5mmi_ncontig-b-only/`。

正常编译时，GCC 将固定 B 步幅的微核内联进打包驱动。为检查收益是否依赖内联，两侧另用 `[[gnu::noipa]]` 调用同一组微核，核对 `1×16`、`2×16`、`4×16`、`6×16` 的已链接机器码逐字节一致。每形状仍为 4 对 A/B 与 3 对 A/A。`128/4096/4096` 在 B 行距 4096 时，Linear 降低 26.52%（A/A 最大 3.04%），MatMul 降低 24.01%（A/A 最大 3.34%）。同一 Linear 形状将 B 行距改为 4109 后增加 4.66%（A/A 最大 3.97%）。本机无匹配的 `perf` 工具，计时结果用于比较整条路径，无法定量归因到 TLB、缓存组冲突或预取。

正常编译的复测每形状采 6 对 A/B、3 对 A/A。`16/128/512` 的 Linear 增加 13.25%（A/A 最大 10.44%），`128/4096/4096` 的 padded Linear 变化为 −2.10%（A/A 最大 4.83%），同形状 B 行距 4096 的 MatMul 降低 22.80%（A/A 最大 5.03%）。

**Accepted（所测大 K、大行距形状的单机性能证据）。** 长 K 的 Linear 和 MatMul 在 B 行距为 4096 时有可复现收益，短 K 有回退，带 padding 的对照收益落在波动内。保留为独立实验，默认启用范围和生产工作区尚待验证。

## FP32 AVX2 N 连续临时 B 打包的生产分派

- 基线为 `9cd67ba6` 的生产五层直连。先用上节的强制打包实验库扫描 30 组形状与步幅，再以相同的 registered/prepared Linear 和 MatMul 对照生产分派。较短的 `16/1025/2055` 加 padding 形状出现回退，较大的 `8/2048/3072` Linear hot 与 streaming 在第一轮均有收益。当前启用范围为 `M>=8, K>=2048, N>=3072`、`b_k_stride>=N` 且 B 字节行距为 1 KiB 的倍数。B 行重叠或广播时使用直连路径。
- GCC 14.2 Release、WSL2 guest CPU 2、单线程。每形状 4 对独立 AB/BA 与 3 对 A/A，每进程采 5 批 CPU 时间。计时覆盖实际已准备的算子调用，包括临时 B 打包。提交前的工作树补丁、共享库校验和、原始进程样本和复现命令位于 `benchmark-results/operators/gemm/20261221T054909Z_9cd67ba6_54h5mmi_ncontig-b-packing-dispatch/`。

| Prepared 路径与 M / K / N | B 行距（元素） | 直连 ms | 生产分派 ms | 配对中位变化 | A/A 最大绝对变化 |
|---|---:|---:|---:|---:|---:|
| MatMul hot，8 / 2048 / 3072 | 3072 | 3.0983 | 2.5023 | −18.85% | 5.53% |
| Linear hot，16 / 3072 / 3072 | 3072 | 6.2129 | 4.8131 | −23.21% | 10.71% |
| Linear hot，16 / 11008 / 4096 | 4096 | 47.1154 | 32.3241 | −31.44% | 23.39% |
| Linear hot，64 / 4096 / 4096 | 4096 | 33.4734 | 24.3954 | −27.39% | 7.49% |
| Linear streaming，128 / 4096 / 4096 | 4096 | 70.5171 | 47.0225 | −34.47% | 3.08% |
| Linear hot，97 / 4097 / 4095 | 4096 | 49.0699 | 34.3142 | −30.38% | 5.23% |
| Linear hot，128 / 4096 / 4096 | 4109 | 42.0241 | 41.7145 | +0.56% | 4.59% |
| Linear hot，16 / 128 / 512 | 512 | 0.0197 | 0.0205 | +3.62% | 5.31% |

- 最终 16 组 A/B 的输出哈希相同，抽样 FP64 对照通过。扩大带 padding 的数值测试以覆盖实际打包及 M/N/K 尾块，Release 913 项聚焦测试通过。ASan/UBSan 插桩 GEMM 翻译单元及 prepared harness，9 个边界用例通过，含 B 行重叠和广播。沙箱运行使用 `detect_leaks=0`。GCC `-fstack-usage` 报告打包驱动为 66,000 字节，直连驱动为 160 字节，两者均有界。
- **Accepted（上述生产分派）。** 长 K 的代表性形状与切换边界有收益，短 K、相邻步幅和下界外的直连控制组未出现超出组内 A/A 的可重复回退。数据适用于所测单机的 prepared 路径。

## FP32 AVX2 N 连续高 M 窄列分派

- 基线为 `a4f803da` 加工作树原有的单行 tiny-M 改动，两侧使用相同微核。边界扫描先让 `M>=128, K>=8, N<8` 进入现有 `kMaskedTailOnly`。在 `128/8/4` 上，MatMul 配对中位耗时增加 10.02%，4 对均变慢，A/A 最大变化为 5.54%。进一步扫描 K 与 M 边界后，生产分派保留 `N=4, M<512, K<32` 的 scalar 四列块。连续单列 B 的 K 连续优先级也适用于高 M。
- GCC 14.2 Release、WSL2 guest CPU 2、单线程。最终 22 组通过注册的 `cpu::linear_f32_w32_avx2_fma` 和 `cpu::matmul_f32_avx2_fma` 绑定 plain FP32。每形状 4 对独立 AB/BA 与 3 对 A/A，每进程取 5 批 CPU 时间的中位数。计时覆盖完整 prepared 调用，绑定和逐元素 FP64 校验在计时外。比较参考容差与输出 padding，允许 scalar 和 FMA 因归约顺序产生末位差异。初次扫描中 Linear 零 B 行距被绑定合同拒绝，后续用支持广播 B 的 MatMul 复核。

| Prepared 路径与 M / K / N | 原分派 ms | 新分派 ms | 配对中位变化 | A/A 最大绝对变化 |
|---|---:|---:|---:|---:|
| MatMul，128 / 8 / 2 | 0.0006 | 0.0003 | −48.51% | 9.62% |
| MatMul，128 / 8 / 4 | 0.0003 | 0.0003 | −0.06% | 7.00% |
| Linear，128 / 8 / 4 | 0.0004 | 0.0004 | +0.08% | 13.99% |
| MatMul，128 / 32 / 4 | 0.0010 | 0.0009 | −13.39% | 13.25% |
| Linear，512 / 8 / 4 | 0.0015 | 0.0012 | −20.13% | 18.77% |
| Linear，129 / 129 / 7，B 行距 16 | 0.0236 | 0.0034 | −85.49% | 12.27% |
| Linear，2048 / 1024 / 5 | 2.1742 | 0.6048 | −71.67% | 8.62% |
| MatMul，2048 / 1024 / 5 | 2.4258 | 0.5841 | −73.91% | 6.79% |

- Release 916 项聚焦测试通过，包括 `M=128` 的实际 MatMul 掩码 FMA 和跨 K 面板的最短有效 B 存储边界。GEMM 翻译单元及 harness 的 ASan/UBSan 对照通过 10 个边界用例，含 B 广播和带 padding 的视图。沙箱运行使用 `detect_leaks=0`。原始样本、补测、库校验和、补丁和命令位于 `benchmark-results/operators/gemm/20261221T084752Z_a4f803da_54h5mmi_ncontig-tall-narrow/`。
- **Accepted（所列生产分派）。** 高 M 的极窄 N 复用现有 AVX2 尾核，四列短 K 的实测退化形状继续用 scalar。最终直连控制组的配对中位变化均在 A/A 波动内，结论限于所测 prepared 路径。

## FP32 AVX2 tiny-M 奇偶步共用累加更新

- 基线为 `e9d6dee7` 加原有 tiny-M 局部整理，补丁保存在原始记录。将第一行的四个累加器作为 `process_k` 的参数，偶数步和奇数步分别传入自己的四个寄存器。两步各推进一次 B，奇数 K 尾步与面板末尾的合并顺序保持一致。
- GCC 14.2 Release 的 `1×32` K2 热循环仍为 14 条指令、8 个独立 FMA 目标寄存器，且无 YMM 栈访问。`2×32` 和 `3×32` 的函数体逐字节一致。916 项 Release 聚焦测试通过，所有 prepared A/B 对的全输出哈希一致。
- 单线程固定 WSL2 guest CPU 2。注册的 FP32 plain Linear 热缓存与权重轮转共测 8 组，每组 4 对 AB/BA 和 3 对 A/A，每进程采 5 批 CPU 时间。`1/4097/4097` 首轮增加 5.75%（A/A 3.42%），独立复测 8 对后为 −0.27%（A/A 10.61%）。`1/8/64` 首轮 −9.39%，同样复测后为 −0.99%（A/A 51.89%）。其余测点的变化均在组内 A/A 波动内。
- **Accepted（合并奇偶步的重复实现）。** 汇编保持原热循环结构。双链合并前后的整算子表现没有可重复的差异。源文件、补丁、库校验和及逐进程样本位于 `benchmark-results/operators/gemm/20261222T013957Z_e9d6dee7_54h5mmi_tinym-merge-k-step/`。

## FP32 AVX2 共享 16 列主体的行循环

- 基线为 `ad3c86e3` 加原有 N 连续主体的 `3×16` K2 改动。候选将 K 连续微面板、K 连续宏面板和 N 连续主体的 `6/4/3/2/1` 行分解提取到 `RunF32Nx16RowsAvx2`，沿用各路径的 K 展开、步长和尾块处理。
- GCC 14.2 Release（`-O3 -DNDEBUG -mavx2 -mfma -fno-lto`），WSL2 guest CPU 2，单线程。经注册的 `cpu::linear_f32_w32_avx2_fma` 和 `cpu::matmul_f32_avx2_fma` 执行 plain FP32 prepared 调用，每进程取 5 批 CPU 时间的中位数。首轮每形状 4 对 AB/BA 和 3 对 A/A，定向复测为 8 对和 4 对。计时包含调用内的临时打包，绑定和数值对照在计时外。
- Release 918 项 GEMM、Linear、MatMul 和 Flash Attention 相关测试通过。全部 72 对 A/B 的输出及 padding 哈希一致，每个进程通过抽样 FP64 对照。行函数内联到各驱动。GCC 在候选中用通用 B 步长的 `6×16` K1 实例替代 K 连续的常量传播实例，两版 K1 热循环均为 24 条指令和 12 条 FMA。`6×16`、`4×16`、`3×16` 的 K2 热循环分别为 51、36、29 条指令，两版所检循环的 YMM 栈访问均为零。

| Prepared 路径与 M / K / N | 基线 ms | 候选 ms | 配对中位变化 | A/A 最大绝对变化 |
|---|---:|---:|---:|---:|
| K 连续微面板，Linear hot，15 / 1025 / 1025 | 0.3990 | 0.3981 | −2.06% | 7.82% |
| K 连续微面板，MatMul hot，16 / 4096 / 4096 | 7.4148 | 7.4034 | +1.73% | 14.86% |
| K 连续宏面板，Linear hot，513 / 513 / 81 | 0.3729 | 0.3480 | −4.41% | 2.70% |
| K 连续宏面板，Linear hot，512 / 1024 / 1024 | 8.8366 | 8.3951 | −3.70% | 24.44% |
| N 连续直连，Linear hot，99 / 129 / 145 | 0.0357 | 0.0382 | +4.90% | 60.09% |
| N 连续直连，MatMul hot，51 / 1025 / 2049 | 2.2822 | 2.0774 | −7.82% | 5.38% |
| N 连续打包，Linear hot，99 / 2049 / 3089 | 12.5778 | 12.7075 | +0.40% | 19.31% |
| N 连续打包，MatMul streaming，15 / 2048 / 3072 | 3.4150 | 3.3271 | −3.09% | 4.87% |

- **Accepted（提取行分块循环）。** 首轮超出对照波动或对照波动偏大的三组形状均已复测，配对中位变化分别为 K 连续 `513/513/81` 的 +1.18%、N 连续 `99/129/145` 的 +2.22%、N 连续 `51/1025/2049` 的 −3.66%，各自在同组 A/A 波动内。源码补丁、命令、汇编、库校验和及全量样本位于 `benchmark-results/operators/gemm/20261223T093033Z_ad3c86e3_54h5mmi_nx16-row-driver/`。

## FP32 AVX2 五层驱动共享

- 基线为 `ad3c86e3` 加工作树中的 `RunF32Nx16RowsAvx2` 提取和原有 N 连续三行微核。候选用三个编译期实例共享 `RunF32MacroPanelDriverAvx2`，分别处理 K 连续打包、N 连续打包和 N 连续直连。B 每个 `(Nc, Kc)` 面板打包一次并供各 `Mc` 复用。实例沿用各自的块尺寸、面板累加顺序和尾块分派。
- GCC 14.2 Release，单线程固定 WSL2 guest CPU 2。注册的 plain FP32 Linear 和 MatMul 首轮每形状采 4 对 AB/BA 与 3 对 A/A，复测采 6 对与 4 对。每进程取 5 批 CPU 时间的中位数，计时含临时打包。918 项聚焦测试通过，60 对 A/B 的输出及 padding 哈希一致，每个进程的抽样 FP64 对照通过。
- 反汇编确认三个实例独立生成，两个打包实例分别保留 128 KiB 和 64 KiB B 缓冲，直连实例直接引用 B。检查的 `6×16` K1、`6×16` K2、`4×16` K2 和 `3×16` K2 热循环保持各自的指令数与 FMA 数，均为零 YMM 栈访问。
- ASan/UBSan 插桩 GEMM 翻译单元与 prepared harness，两侧采用相同的 `-O1` 和插桩选项。8 个边界用例通过，覆盖紧凑 K 尾、N 尾、B 行广播和 B 行重叠，两侧在同一构建配置内的输出哈希一致。K 连续用例的 Release 与插桩输出哈希存在差异，首轮混用构建配置的结果保存在原始记录中。沙箱执行使用 `detect_leaks=0`。

| Prepared 路径与 M / K / N | 基线 ms | 候选 ms | 配对中位变化 | A/A 最大绝对变化 |
|---|---:|---:|---:|---:|
| K 连续微面板，Linear hot，15 / 1025 / 1025 | 0.3862 | 0.4155 | +2.56% | 11.28% |
| K 连续五层，Linear hot，513 / 513 / 81 | 0.3713 | 0.3779 | +2.52% | 5.22% |
| K 连续五层，Linear hot，512 / 1024 / 1024 | 8.6132 | 9.0173 | +4.87% | 17.16% |
| K 连续五层，Linear hot，1024 / 4096 / 4096 | 302.2740 | 307.0719 | +1.41% | 3.02% |
| N 连续直连，Linear hot，99 / 129 / 145 | 0.0321 | 0.0332 | +4.04% | 13.28% |
| N 连续直连，MatMul hot，51 / 1025 / 2049 | 2.0918 | 2.0808 | −1.67% | 3.98% |
| N 连续直连，Linear hot，99 / 4096 / 4096（B 行距 4109） | 32.7699 | 31.6208 | −0.77% | 5.10% |
| N 连续打包，Linear hot，99 / 2049 / 3089（B 行距 3328） | 12.1595 | 13.0470 | +0.27% | 95.62% |
| N 连续打包，MatMul streaming，15 / 2048 / 3072 | 3.4146 | 3.2661 | −4.35% | 5.25% |

- **Accepted（共享五层驱动）。** 定向复测的配对中位变化为 K 连续微面板 `15/1025/1025` 的 −3.49%、K 连续五层 `512/1024/1024` 的 −2.05%、N 连续打包 `99/2049/3089` 的 −1.15% 和 K 连续五层 `1024/4096/4096` 的 +0.71%，均处于同组 A/A 波动内。源码补丁、命令、汇编、库校验和和逐进程样本位于 `benchmark-results/operators/gemm/20261223T093840Z_ad3c86e3_54h5mmi_shared-five-layer-driver/`。

## FP32 AVX2 提取 B 宏面板准备函数

- 基线为 `9bd8abd2` 加工作树中的 B 策略、微面板寻址和 N 连续 `std::memcpy` 改动。候选将每个 `(Nc, Kc)` 面板的 K 连续转置、N 连续复制和 N 连续直连提取到 `PrepareBMacroPanelAvx2`，按实际 `kc` 计算打包偏移。
- GCC 14.2 Release，单线程固定 WSL2 guest CPU 2。注册的 plain FP32 Linear 与 MatMul 首轮每形状采 4 对 AB/BA 和 3 对 A/A，定向复测采 8 对和 4 对。每进程取 5 批 CPU 时间的中位数，计时含临时打包。
- 918 项相关单测通过。全部 56 对 A/B 的输出及 padding 哈希一致，每个进程通过抽样 FP64 对照。同配置 ASan/UBSan 插桩的 GEMM 翻译单元与 prepared harness 对照通过 8 个边界用例，覆盖短 K 面板、N 尾和 B 行广播与重叠。沙箱执行使用 `detect_leaks=0`。
- 反汇编确认准备函数内联。所检查的 `6×16` K1、`6×16` K2、`4×16` K2 和 `3×16` K2 热循环指令数及 FMA 数与基线一致，YMM 栈访问为零。N 连续直连驱动的指令序列作地址归一化后一致。

| Prepared 路径与 M / K / N | 基线 ms | 候选 ms | 配对中位变化 | A/A 最大绝对变化 |
|---|---:|---:|---:|---:|
| K 连续转置，Linear hot，513 / 513 / 81 | 0.4051 | 0.3996 | −2.73% | 17.81% |
| K 连续转置，Linear hot，512 / 1024 / 1024 | 9.5639 | 9.5692 | +0.11% | 10.62% |
| N 连续直连，Linear hot，99 / 129 / 145 | 0.0340 | 0.0346 | −1.06% | 31.59% |
| N 连续直连，MatMul hot，51 / 1025 / 2049 | 2.0041 | 2.0531 | +8.17% | 5.88% |
| N 连续打包，Linear hot，99 / 2049 / 3089（B 行距 3328） | 14.4790 | 13.5472 | −1.36% | 12.88% |
| N 连续打包，MatMul streaming，15 / 2048 / 3072 | 3.6332 | 3.6649 | +0.02% | 8.03% |

- **Accepted（提取 B 宏面板准备）。** N 连续直连 MatMul `51/1025/2049` 复测为 −6.14%，A/A 最大变化为 18.47%。其余三组复测的配对中位变化也落在同组 A/A 波动内。源码补丁、命令、汇编、校验和及逐进程样本位于 `benchmark-results/operators/gemm/20261224T034250Z_9bd8abd2_54h5mmi_prepare-b-macro-panel/`。

## FP32 AVX2 K 连续 4/2/1 列共用微核模板

- 基线为 `307b7532` 加工作树原有的五层驱动注释。候选合并 `ComputeF32KContigTileAvx2<Rows, Cols>` 的指针准备、归约、标量 K 尾和写回，`Rows` 取 1/2/3，`Cols` 取 4/2/1。保留 `1×4` 和窄列实例各自的 K16 双链合并时机。
- GCC 14.2 Release（`-O3 -DNDEBUG -mavx2 -mfma -fno-lto`），单线程固定 WSL2 guest CPU 2。经注册的 plain FP32 Linear 和 MatMul 执行 K 连续 prepared 调用，首轮 13 组各采 4 对 AB/BA 和 3 对 A/A，定向复测 5 组各采 8 对和 4 对。每进程取 5 批 CPU 时间，准备、绑定和 FP64 对照在计时外。
- 918 项相关单测通过，尾列对拍覆盖 K32 门槛、K40 的剩余 K8 和 4/2/1 列组合。273 组带 padding 的边界视图和 92 对 A/B 的全输出哈希一致。ASan/UBSan 插桩 GEMM 翻译单元与 prepared harness，同配置的 11 个用例通过，执行使用 `detect_leaks=0`。
- 反汇编中，`1×4` K16、`2×4` K8、`3×4` K8、`2×2` K16、`3×2` K8 热循环分别为 13、17、22、19、14 条指令，与基线相同，均无 YMM 栈访问。

| Prepared 热缓存路径与 M / K / N | 基线 µs | 候选 µs | 配对中位变化 | A/A 最大绝对变化 |
|---|---:|---:|---:|---:|
| Linear，1 / 4096 / 4096 | 2526.352 | 2432.318 | −4.78% | 17.44% |
| Linear，2 / 4096 / 4096 | 2588.351 | 2667.324 | +3.96% | 8.79% |
| Linear，3 / 4096 / 4096 | 2916.216 | 2979.846 | +1.47% | 7.22% |
| Linear，1 / 40 / 2 | 0.023 | 0.026 | +7.40% | 18.02% |
| MatMul，2 / 32 / 1 | 0.016 | 0.017 | +7.39% | 19.79% |
| Linear，2 / 512 / 2 | 0.067 | 0.071 | +9.50% | 14.03% |
| Linear，3 / 512 / 2 | 0.122 | 0.111 | −8.08% | 15.98% |
| MatMul，3 / 40 / 4 | 0.029 | 0.026 | −12.96% | 26.86% |
| MatMul，3 / 40 / 7 | 0.049 | 0.049 | −0.66% | 79.96% |

- **Accepted（合并直读微核模板）。** 五组定向复测的配对中位变化在 −9.38% 至 +3.44% 之间，均落在同组 A/A 波动内。原始样本、源码补丁、命令、反汇编和校验和位于 `benchmark-results/operators/gemm/20261224T062807Z_307b7532_54h5mmi_kcontig-tile-merge/`。

## FP32 AVX2 K 连续微核共用 K16 双链

- 基线为 `307b7532` 加工作树中的 4/2/1 列微核合并及行块改名。候选让 `1×4` 与 `1/2×1/2` 共用 K16 循环和具名第二链。窄列实例在 `K>=32` 启用双链，先合并再执行 K8 尾步。`1×4` 在合并前执行可选的 K8 尾步。
- GCC 14.2 Release，单线程固定 WSL2 guest CPU 2。注册的 plain FP32 Linear 和 MatMul 执行 K 连续 prepared 调用，首轮 9 个形状各采 4 对 AB/BA 与 3 对 A/A，定向复测 4 个形状各采 8 对与 4 对。每进程采 5 批 CPU 时间，计时之外执行绑定和抽样 FP64 对照。
- 918 项相关单测通过，294 组带 padding 的边界输入及 68 对 A/B 的全输出哈希一致。同配置 ASan/UBSan 插桩通过 11 个用例，涵盖 K24、K32、K40 及不足一向量的 K 尾。执行使用 `detect_leaks=0`。Release 反汇编中，`1×4` 与 `2×2` 的 K16 热循环分别为 13 和 19 条指令，各有 8 条向量 FMA，均无 YMM 栈访问。

| Prepared 热缓存路径与 M / K / N | 基线 µs | 候选 µs | 配对中位变化 | A/A 最大绝对变化 |
|---|---:|---:|---:|---:|
| Linear，1 / 24 / 4 | 0.040 | 0.042 | +8.40% | 12.66% |
| Linear，1 / 4096 / 4096 | 2388.814 | 2467.797 | +1.78% | 9.67% |
| Linear，1 / 40 / 2 | 0.025 | 0.025 | −4.65% | 3.78% |
| MatMul，2 / 32 / 1 | 0.017 | 0.014 | −15.77% | 16.81% |
| Linear，2 / 31 / 2 | 0.031 | 0.032 | +2.77% | 44.47% |
| Linear，2 / 512 / 2 | 0.066 | 0.064 | −3.64% | 28.19% |
| MatMul，2 / 40 / 2 | 0.020 | 0.019 | −4.24% | 13.96% |

- **Accepted（共用 K16 双链循环）。** 定向复测的配对中位变化为 `1/24/4` 的 −10.16%、`1/40/2` 的 +1.28%、`2/32/1` 的 −6.93% 和 `2/40/2` 的 +4.68%，均处于各自的 A/A 波动内。源码补丁、命令、反汇编、库校验和及逐进程样本位于 `benchmark-results/operators/gemm/20261224T073630Z_307b7532_54h5mmi_kcontig-shared-k16/`。

## FP32 AVX2 K 连续双链微核共用 K8 更新

- 基线为 `307b7532` 加工作树中已合并的 K16 双链。候选用局部 `accumulate_k8` 更新主链，`1×4` 在双链合并前执行可选的一个 K8，窄列在双链分支结束后循环处理 K8。窄列短 K 仍由该循环完成全部向量步。
- GCC 14.2 Release，单线程固定 WSL2 guest CPU 2。通过注册的 plain FP32 Linear 和 MatMul 执行 K 连续 prepared 调用。首轮每形状采 4 对 AB/BA、3 对 A/A，定向复测采 8 对和 4 对。每进程采 5 批 CPU 时间，准备、绑定和 FP64 对照在计时外。
- 918 项相关单测、294 组带 padding 的逐位对照和 84 对 A/B 通过，A/B 全输出哈希一致。ASan/UBSan 对同配置的 11 个边界用例通过，执行使用 `detect_leaks=0`。
- K8 lambda 已内联。GCC 将 `1×4`、`1×2` 和 `2×1` 生成为独立微核函数。`1×4` 的可选 K8 仍有四条向量 FMA，并在向量加法合并前执行。`2×2` 的 K8 热循环仍为 13 条指令，含四条向量 FMA，YMM 栈访问为零。两版 `1×4`、`2×2` 的 K16 热循环仍为 13、19 条指令。

| Prepared 热缓存路径与 M / K / N | 基线 µs | 候选 µs | 配对中位变化 | A/A 最大绝对变化 |
|---|---:|---:|---:|---:|
| Linear，1 / 24 / 4 | 0.036 | 0.037 | −9.68% | 65.13% |
| Linear，1 / 40 / 4 | 0.042 | 0.039 | −5.41% | 121.05% |
| Linear，1 / 4096 / 4096 | 4151.357 | 5376.158 | +17.02% | 44.10% |
| Linear，1 / 40 / 2 | 0.041 | 0.046 | +14.19% | 7.58% |
| Linear，2 / 31 / 2 | 0.052 | 0.052 | −0.04% | 8.52% |
| MatMul，2 / 40 / 2 | 0.038 | 0.031 | −17.21% | 73.49% |

- **Accepted（共用 K8 更新）。** 复测六组配对中位变化均落在同组 A/A 波动内，其中 `1/4096/4096` 为 +2.90%（A/A 4.80%），`1/40/2` 为 −6.67%（A/A 47.33%）。源码补丁、命令、汇编、库校验和及逐进程样本位于 `benchmark-results/operators/gemm/20261224T082310Z_307b7532_54h5mmi_kcontig-k8-step/`。

## FP32 AVX2 Nx16 Rows=1/2 偶奇双链

- 决策与范围：为共享 `AccumulateF32TileNx16Avx2` 的 Rows=1/2 增加第二组偶奇 K 累加器，把 2/4 条输出链扩为 4/8 条，降低 K 循环的 FMA 延迟限制。基线为 `64654ea9` 加工作树原有 `gemm_a32_b32_avx2.cpp` 格式改动；候选在 `gemm_avx2_internal.h` 中按偶/奇交替更新 `s*`/`o*`，余量走 2 步配对与单步补齐，写回前合并第二链；Rows=3/4/6、Nx8 和 Nx32 路径不变。
- 身份：GCC 14.2 Release（`-O3 -DNDEBUG -mavx2 -mfma -fno-lto`，WSL2 guest CPU 2，单线程）。`build_variants.py` 从两侧源码树重编 5 个包含 `gemm_avx2_internal.h` 的 GEMM 翻译单元并以原 `link-command.txt` 链接；注册的 plain FP32 Linear 与 MatMul 以 prepared 方式调用 `cpu::linear_f32_w32_avx2_fma` / `cpu::matmul_f32_avx2_fma`。
- 命令与边界：首轮 14 个形状各采 4 对交错 AB/BA 与 3 对 A/A，目标批次 20 ms；定向复测 10 个形状采 8 对与 4 对，补充确认 3 个形状采 8 对与 4 对，目标批次 30 ms。每进程取 5 批 CPU 时间中位数；准备与绑定在计时外。偶奇合并改变 FP32 K 累加顺序，A/B 过程校验采样 FP64 oracle、padding guard 与 kernel 名称，未要求输出哈希一致；控制形状须保持相同哈希。
- 正确性：918 项 GEMM/Linear/MatMul/AttentionFlash 相关单测及 `CPUKernelGemmAvx2.KContigRemainderTilesMatchReference` 通过。348 组带 padding 的边界输出（含 K 面板累积、N 尾、行/列余块）在基线与候选中均通过采样 FP64 对照，其中 160 组哈希一致、188 组因偶奇合并改变末位；同配置 ASan/UBSan 插桩全部 5 个 GEMM 翻译单元与 prepared harness 的 12 个边界用例通过，执行使用 `detect_leaks=0`。
- 汇编与结构：GCC 将 `Rows=1/2, KUnroll=4` 热循环分别生成为 17/39 条指令和 8/16 条向量 FMA，FMA 目标寄存器分别从 3/7 增至 4/11（对应 2/4 条输出链扩为 4/8 条），均无 YMM 栈访问；其他 16 个已发射 Nx16（Rows=3/4/6）、Nx8、Nx32 实例地址归一化指令与基线一致。

| Prepared 热缓存路径与 M / K / N | 基线 µs | 候选 µs | 配对中位变化 | A/A 最大绝对变化 |
|---|---:|---:|---:|---:|
| K 连续微面板，Linear，11 / 1024 / 1024（Rows=1 尾） | 370.48 | 323.28 | −12.69% | 5.61% |
| K 连续微面板，Linear，14 / 1024 / 1024（Rows=2 尾） | 390.53 | 362.02 | −7.45% | 20.51% |
| K 连续微面板，Linear，12 / 1024 / 1024（控制） | 342.40 | 335.06 | −2.11% | 13.87% |
| K 连续直连，Linear，9 / 1024 / 1024（控制） | 211.52 | 217.69 | +3.07% | 6.40% |
| N 连续 tiny-M，Linear，1 / 4096 / 80 | 17.36 | 17.26 | −1.44% | 7.21% |
| N 连续 tiny-M，Linear，1 / 4096 / 95 | 24.79 | 25.24 | +0.61% | 6.61% |
| N 连续 tiny-M，MatMul，2 / 4096 / 17 | 6.95 | 6.72 | −4.86% | 6.34% |
| N 连续 tiny-M，MatMul，2 / 4096 / 31 | 11.91 | 11.36 | −7.66% | 5.59% |
| N 连续 tiny-M，Linear，1 / 4096 / 64（控制） | 12.67 | 12.96 | +2.65% | 8.85% |
| N 连续 blocked，Linear，5 / 1024 / 128（Rows=1 尾） | 17.50 | 13.72 | −21.80% | 38.73% |
| N 连续 blocked，Linear，8 / 1024 / 128（Rows=2 尾） | 21.76 | 18.91 | −13.51% | 10.72% |
| N 连续 blocked，Linear，4 / 1024 / 128（控制） | 10.49 | 10.49 | +1.96% | 36.82% |
| N 连续 blocked，Linear，6 / 1024 / 128（控制） | 13.31 | 13.76 | +2.42% | 12.55% |
| N 连续打包，Linear，8 / 2048 / 3072（B 行距 3328，Rows=2 尾） | 3320.04 | 2963.72 | −11.83% | 7.37% |

- **Accepted（Rows=1/2 偶奇双链）。** 定向复测中 K 连续微面板 `11/1024/1024` 为 −7.39%（A/A 5.24%）、复测确认 −9.50%（A/A 7.31%）；`14/1024/1024` 为 −10.23%（A/A 17.08%）、确认 −4.54%（A/A 8.70%）；N 连续 blocked `5/1024/128` 为 −19.07%（A/A 6.85%）、`8/1024/128` 为 −10.81%（A/A 5.14%）、确认 −11.72%（A/A 11.00%）；N 连续打包 `8/2048/3072` 为 −5.33%（A/A 3.70%）。tiny-M 大 K 余列（`2/4096/16` +0.22%、`2/4096/31` −0.95%、`1/4096/80` −2.66%，A/A 7.19%~7.58%）受 B 流式带宽限制，变化在 A/A 内且无回退；`12/1024/1024`、`4/1024/128`、`6/1024/128`、`1/4096/64`、`9/1024/1024` 等控制形状保持相同输出哈希且变化位于 A/A 内。源码补丁、命令、测试日志、反汇编、库校验和及逐进程样本位于 `benchmark-results/operators/gemm/20261224T094715Z_64654ea9_54h5mmi_nx16-r12-dual-chain/`。
