# GEMM 基准记录 · DESKTOP-QHIHOGQ

| 项 | 值 |
|---|---|
| CPU | Intel Core i9-12900H，WSL2 报告 20 个逻辑 CPU |
| OS / kernel | Ubuntu 24.04 LTS，Linux 6.18.58.1-microsoft-standard-WSL2 |
| Compiler / build | GCC 14.2，Release `-O3 -DNDEBUG`，AVX2 源文件使用 `-mavx2 -mfma -fno-lto` |

## FP32 AVX2 单行内核迁入 GEMM

- 范围：K 连续权重、FP32、单线程。将四列一组的单行内核移入 GEMM，保留累加和归约顺序。检查准备后的 Linear Decode 以及七行 GEMM 的奇数尾行。[实现](../../../../src/backend/cpu/kernels/gemm/gemm_a32_b32_avx2.cpp)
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

## FP32 AVX2 K 连续小 M 改用 3×4 直连微核

- 范围：K 连续权重、FP32、单线程。用不打包 3×4 主微核、2/1 行余数 kernel 与 2/1 列余数 kernel 替换 RowPair 驱动；保留原有形状选路阈值与 16 列 N 分组，将策略统一为 `kUnpacked`，并以 `n_blocking` 区分 full-N 与 16 列分组。[实现](../../../../src/backend/cpu/kernels/gemm/gemm_a32_b32_avx2.cpp)
- 基线为 `3a892a9a` 干净工作树；候选为同 commit 加当前工作树补丁（删除 RowPair 符号/策略，新增 3×4/2×4/1×4 与 2/1 列余数微核）。两侧均使用 GCC 14.2 Release 同配置；Linear 均选中 `cpu::linear_f32_w32_avx2_fma`。
- 命令：`cmake --build build-release --target aethermind_unit_tests aethermind_benchmark -j` 构建；运行 `python3 <raw>/collect.py`，固定 guest CPU 2，A/A 与 A/B 各 6 对独立进程，交替顺序。每进程重复 3 次，最短计时 0.025 s。表中耗时为 CPU 时间。`M=4,K=N=4096` 首轮配对 +5.0% 后用 `python3 <raw>/collect_m4.py` 做 6 对定向复测。
- correctness：Release 聚焦 GEMM/Policy 测试 97 项通过；反汇编确认 3×4 主循环使用 12 个累加器、3 个 A 向量、1 个复用的 B 临时寄存器且无 YMM 栈访问。[GEMM 测试](../../../../tests/unit/backend/cpu/kernels/test_cpu_gemm_avx2.cpp)
- raw 为 `benchmark-results/operators/gemm/20261214T151539Z_3a892a9a_desktop-qhihogq_unpacked-direct-3x4/`，包含两侧工作树补丁、二进制、命令、JSON、总结与校验和。

| 路径 | M × K × N | 基线中位数（ns） | 候选中位数（ns） | A/B 配对中位耗时变化 | A/A 绝对变化（中位 / 最大） |
|---|---|---:|---:|---:|---:|
| AVX2 GEMM | 2 × 4096 × 4096 | 2732107.3 | 2751889.3 | −0.9% | 2.8% / 5.3% |
| AVX2 GEMM | 4 × 4096 × 4096 | 3475131.5 | 3715946.2 | +5.0% | 2.5% / 5.8% |
| AVX2 GEMM（定向复测） | 4 × 4096 × 4096 | 3603567.4 | 3656387.6 | −0.3% | 2.3% / 11.1% |
| AVX2 GEMM | 7 × 4096 × 4096 | 5110505.8 | 4750759.8 | −6.6% | 2.8% / 11.6% |
| AVX2 GEMM | 8 × 4096 × 4096 | 5294122.0 | 4857543.9 | −7.2% | 3.2% / 14.5% |
| AVX2 GEMM（对照） | 16 × 4096 × 4096 | 10124046.8 | 10277211.5 | −0.6% | 5.8% / 11.6% |
| Linear hot | 1 × 4096 × 4096 | 2601971.4 | 2568632.4 | +0.8% | 6.6% / 27.3% |
| Linear hot | 1 × 33 × 31 | 75.4 | 65.0 | −14.4% | 3.5% / 11.7% |
| Linear hot | 2 × 32 × 33 | 108.3 | 105.5 | −3.4% | 2.9% / 11.5% |
| Linear hot | 2 × 512 × 512 | 12120.2 | 12660.9 | +1.3% | 6.4% / 10.0% |
| Linear hot | 4 × 512 × 512 | 24888.9 | 23551.0 | −7.1% | 4.6% / 9.0% |
| Linear hot | 8 × 512 × 512 | 44948.4 | 42309.5 | −4.9% | 6.0% / 37.9% |
| Linear hot | 8 × 7 × 19 | 501.1 | 500.8 | +0.1% | 3.0% / 23.3% |
| Linear streaming | 1 × 4096 × 4096 | 2653393.5 | 2628915.7 | −1.3% | 3.0% / 5.3% |

Accepted（直连小 M 微核替换）。M=1/M=2 与 M=16 对照落在 A/A 噪声内；M=4..8 的中小形状以及 M=7/8 大形状配对中位改善或保持。M=4 大形状首轮 +5.0% 在定向复测中为 −0.3% 且逐对方向混合，判定为噪声。WSL2 下单样本 A/A 最大可达 37.9%，不据个别小形状宣称统计显著收益；未观察到稳定回退。

后续整理：移除 `F32UnpackedNBlocking` 与 `F32Avx2Plan::n_blocking`，把 full-N 与 16 列分块并入 `F32Avx2Strategy`（`kFullN` / `kSplitN`），选路阈值与执行路径不变。

后续整理：删除 `fold_odd_row` 阈值，所有奇数 M 的 `m_full=args.m`，最后一行统一由 blocked 驱动的 1×16 core 在同一 B-panel pass 内完成。同二进制内临时运行时开关对比（CPU 2 固定，3 次交替进程 × 7 次重复，中位 CPU 时间，输出与 scalar 校验）：fold 在 11×4096×4096 / 13×4096×4096 / 33×4096×4096 快 10%–20%，在阈值外的 11×1024×4096 / 11×2047×1024 / 11×2048×1023 / 11×4096×512 也快 7%–13%；仅 K/N 均较小的 11×512×512、11×1024×512、15×512×512 上 no-fold 略快 4%–6%（绝对差数微秒），1024 级基本持平。

后续整理：`RunKContigSplitNKDriverAvx2` 默认循环顺序改为 `nb(16) → kb(512) → 行`（原 `kb → nb → 行`）。同二进制内临时开关对比（CPU 2 固定，交替进程 × 5 次重复，中位 CPU 时间，输出与 scalar 校验）：10×4096×4096 / 11×4096×4096 / 16×4096×4096 / 32×4096×4096 / 64×4096×4096 快约 7%–18%，11×4096×11008 / 11×11008×4096 快约 15%–20%，11×1024×4096 快约 10%；256×4096×4096 / 512×4096×4096 快约 10%–11%，1024×4096×4096 持平；仅 11×512×512 上 `kb` 外层略快约 9%（绝对差约 10 µs），11×4096×1024 基本持平。

后续整理：`AccumulateF32Tile6x16Avx2` 的累加器由 `RowSum acc[6]` 改为显式命名的 12 个 `__m256`，保持 K=1 展开与逐行归约顺序。反汇编（GCC 14.2 Release）：热循环每条 K 步仍有 12 条 FMA、6 次 `vbroadcastss`、2 次 B 加载，但 YMM 栈写由 12 条降为 0；函数体 158→108 行。prepared Linear hot 交替进程 A/B（CPU 2 固定，3 次重复取中位）：M=16/K=4096/N=4096 −5.2%、M=64 −6.8%、M=512 −10.3%、M=512/K=N=512 −4.9%、M=128/K=N=512 −4.9%；M=32/K=N=512 与 M=16/K=11008/N=4096 处于噪声范围（后者含单次离群进程）。

后续整理：共享核心 `AccumulateF32TileNx16Avx2<Rows>` 改为按 `Rows` 的 `if constexpr` 分支显式命名累加器（1/2/4/6 行），并直接对跨步 A 行做标量广播；删除 `LoadA` 模板参数、适配包装层与不再使用的 DupA 候选。反汇编（GCC 14.2 Release）YMM 栈访问：`Rows=4` 56→0、`Rows=2` 26→0、`Rows=6` 100→4（余下 4 条是 K4 调度下 2 个累加器的寄存器压力溢出）。全量单测 5391 项通过。

## FP32 AVX2 N 连续小 M 余列新增 3 行 Nx16/Nx8 微核

- 范围：N 连续权重、FP32、单线程 hot prepared Linear。为 `AccumulateF32TileNx16Avx2` 与 `AccumulateF32NContigTileNx8Avx2` 增加 3 行实例；`M=3` 的 N 连续小 M 余列不再拆成 2+1 行，而是分别用单个 3×16 或 3×8 微核覆盖整个 16 列余块和 8 列尾块；`RunNContigTailCol8Avx2` 的行分解扩展为 6/4/3/2/1。[实现](../../../../src/backend/cpu/kernels/gemm/gemm_a32_b32_avx2.cpp)
- 身份：基线为 `e0dd98fb` 的 `gemm_a32_b32_avx2.cpp` 目标文件与当前其余 Release 对象重新链接；候选为同 commit 加当前工作树补丁。GCC 14.2 Release（`-O3 -DNDEBUG -mavx2 -mfma -fno-lto`），两侧库校验和见 raw `library.sha256`（baseline `b8af0640...`，candidate `6b066915...`）。
- 命令与边界：`g++ -std=gnu++20 -O3 -DNDEBUG -Iinclude -Isrc <raw>/bench_ncontig.cpp -Lbuild-release/src -lAetherMind -o <raw>/bench_ncontig`；`python3 <raw>/run_ab.py` 固定 guest CPU 2，按 `LD_LIBRARY_PATH` 切换两侧共享库。权重逻辑 `[N,K]`、strides `{1,N}`（物理 `[K,N]` 行主序），输入 K 连续、输出 N 连续；实际注册并绑定 `cpu::linear_f32_w32_avx2_fma` 的 prepared 调用，热缓存复用同一权重与 prepared 参数。每进程预热 3 次，`CLOCK_PROCESS_CPUTIME_ID` 采集 5 个目标 20 ms 批次的单次调用中位数；每形状 4 对交错独立进程 AB/BA + 2 对基线 A/A，抽样全输出与独立 double oracle 对照通过（2e-4 绝对/相对阈值）。
- correctness：Release 聚焦 GEMM/Linear/MatMul 测试 893 项通过；反汇编确认 `AccumulateF32TileNx16Avx2<3, 4>`、`AccumulateF32NContigTileNx8Avx2<3, 4, false/true>` 均无 YMM 栈访问，3 行 Nx8 分别使用 7/9 个 YMM。
- 结果（prepared Linear N 连续，ns；负值表示候选更快）：

| M × K × N | 基线中位数（ns） | 候选中位数（ns） | A/B 配对中位耗时变化 | A/A 绝对变化（中位 / 最大） |
|---|---:|---:|---:|---:|
| 3 × 512 × 15 | 1778.1 | 1193.8 | −32.50% | 2.88% / 4.15% |
| 3 × 512 × 17 | 1930.8 | 1288.6 | −33.34% | 1.09% / 1.44% |
| 3 × 512 × 31 | 2698.6 | 1797.5 | −33.82% | 0.66% / 0.91% |
| 3 × 512 × 47 | 2775.2 | 2108.3 | −24.06% | 1.35% / 1.70% |
| 3 × 512 × 48 | 2075.5 | 1664.0 | −20.11% | 1.58% / 2.78% |
| 3 × 512 × 49 | 2845.6 | 2246.1 | −21.58% | 1.60% / 1.81% |
| 3 × 512 × 63 | 3724.1 | 2719.4 | −27.73% | 0.58% / 0.81% |
| 3 × 512 × 65 | 2826.4 | 2469.2 | −12.68% | 0.56% / 0.94% |
| 3 × 4096 × 31 | 19406.6 | 12127.4 | −37.46% | 1.50% / 2.48% |
| 3 × 4096 × 47 | 20879.2 | 15363.2 | −26.90% | 1.89% / 2.96% |
| 3 × 1024 × 1023 | 98306.2 | 95132.2 | −3.74% | 9.16% / 15.17% |
| 3 × 512 × 64（对照） | 1833.1 | 1842.1 | +0.42% | 17.18% / 27.84% |

- raw：`benchmark-results/operators/gemm/20261219T151428Z_e0dd98fb_desktop-qhihogq_ncontig-3row/`（`candidate.patch`、`library.sha256`、`bench_ncontig.cpp`、`run_ab.py`、`results.json`、`processes.jsonl`、`run_ab.log`）。
- 结论：Accepted（`M=3` 小 M 余列 3 行微核；热 prepared Linear）。尾列占主导的 `M=3` 形状配对中位耗时下降 12.7%–37.5%，全部 4 对方向一致且显著超过同组 A/A 波动；未受影响的 `3×512×64` 对照方向落在 WSL2 A/A 噪声内，未观察到稳定回退。`3×1024×1023` 仅余列 31/1023 被优化且 A/A 最大 15.17%，判为 Needs More Data；跨机和裸机收益仍需复测。

## FP32 AVX2 N 连续 8 列尾块奇偶双累加链

- 范围：N 连续权重、FP32、单线程 hot prepared Linear。为 `AccumulateF32NContigTileNx8Avx2` 的每个 `(row, 8-lane vector)` 增加偶数/奇数 K 步两条独立累加链，`KUnroll=4` 内按 even/odd/even/odd 推进，余数步沿用奇偶链，store 前合并两条链；目标是把 `M=3` 尾块从 3 条链（约 37.5% FMA 峰值）提升到 6 条链（约 75%）。[实现](../../../../src/backend/cpu/kernels/gemm/gemm_avx2_internal.h)
- 身份：基线为上一条“3 行单链”候选库（`6b066915...`），候选为同一 `e0dd98fb` 工作树上叠加奇偶双链后的库（`64641344...`）；两侧均用 GCC 14.2 Release（`-O3 -DNDEBUG -mavx2 -mfma -fno-lto`），校验和见 raw `library.sha256`。
- 命令与边界：`python3 <raw>/run_ab.py` 复用 `bench_ncontig`，固定 guest CPU 2、通过 `LD_LIBRARY_PATH` 切换两侧库，实际注册并绑定 `cpu::linear_f32_w32_avx2_fma` 的 prepared 调用，N 连续权重 `[N,K]`、strides `{1,N}`，热缓存；每进程预热 3 次，`CLOCK_PROCESS_CPUTIME_ID` 采集 5 个目标 20 ms 批次的单次调用中位数；每形状 4 对交替独立进程 AB/BA + 2 对基线 A/A，全输出与 double oracle 对照通过（2e-4 阈值）。
- correctness：Release 聚焦 GEMM/Linear/MatMul 测试 893 项通过；反汇编：`Nx8<3,4,false/true>` 使用 9/13 个 YMM、无栈访问；`Nx8<4,4,true>` 与 `Nx8<6,4,false/true>` 分别出现 2/2/4 次 YMM 栈操作。
- 结果（prepared Linear N 连续，ns；负值表示双链候选更快）：

| M × K × N | 基线中位数（ns） | 候选中位数（ns） | A/B 配对中位耗时变化 | A/A 绝对变化（中位 / 最大） |
|---|---:|---:|---:|---:|
| 3 × 512 × 15 | 1368.6 | 1045.2 | −23.83% | 9.93% / 17.45% |
| 3 × 512 × 17 | 1311.0 | 1128.0 | −14.99% | 8.28% / 16.29% |
| 3 × 512 × 31 | 1800.8 | 1442.0 | −18.53% | 2.75% / 3.04% |
| 3 × 512 × 47 | 2159.8 | 1916.1 | −11.29% | 3.39% / 3.84% |
| 3 × 512 × 48 | 1639.9 | 1665.7 | +2.02% | 4.95% / 7.54% |
| 3 × 512 × 49 | 2224.5 | 2072.8 | −7.64% | 4.83% / 5.12% |
| 3 × 512 × 63 | 2690.4 | 2421.3 | −10.00% | 1.42% / 1.80% |
| 3 × 512 × 65 | 2389.4 | 2367.0 | +0.05% | 3.40% / 5.15% |
| 3 × 4096 × 31 | 12083.4 | 9257.1 | −23.58% | 5.10% / 7.30% |
| 3 × 4096 × 47 | 14609.8 | 13439.6 | −7.67% | 4.54% / 6.61% |
| 4 × 512 × 15 | 1238.4 | 1018.8 | −17.56% | 1.44% / 1.79% |
| 6 × 512 × 15 | 1389.6 | 1224.6 | −11.84% | 1.51% / 1.55% |
| 9 × 512 × 17 | 3032.4 | 2934.2 | −4.47% | 0.71% / 1.42% |
| 3 × 512 × 64（对照） | 1902.5 | 1876.9 | −1.23% | 0.47% / 0.88% |

- raw：`benchmark-results/operators/gemm/20261219T161936Z_e0dd98fb_desktop-qhihogq_ncontig-nx8-dualchain/`（`candidate.patch`、`library.sha256`、`bench_ncontig.cpp`、`run_ab.py`、`results.json`、`processes.jsonl`、`run_ab.log`）。
- 结论：Accepted（Nx8 尾块奇偶双累加链；热 prepared Linear）。尾列主导形状配对中位耗时下降 7.7%–23.8%，`Rows=4/6` 尾路径在出现少量 YMM 栈操作的情况下仍下降 11.8%–17.6%；`3×512×48`（无 Nx8 tail，只走 Nx16 余块）与 `3×512×65`（仅 1 列 masked tail）变化落在 A/A 噪声内，`3×512×64` 对照 −1.23% 且方向混合，未观察到稳定回退。`3×512×15/17` 的 A/A 较高（最大 17.45%/16.29%），但 4 对方向均一致为负；跨机和裸机收益仍需复测。

## FP32 AVX2 小 M 余列拆分 16 列块与独立尾块遍历

- 范围：N 连续权重、FP32、单线程 hot prepared Linear。将 `RunNContigTinyMRemainder16WithTailAvx2<true>` 的单 K-panel 循环拆成独立的 16 列块遍历加 `RunNContigTailAvx2(args, n_full + 16)` 二次遍历；验证“复用尾块函数、简化模板”是否值得。[实现](../../../../src/backend/cpu/kernels/gemm/gemm_a32_b32_avx2.cpp)
- 身份：基线为上一条 Nx8 奇偶双链候选库（`64641344...`），候选为同一 `e0dd98fb` 工作树上叠加余列拆分后的库（`63293a60...`）；两侧均 GCC 14.2 Release（`-O3 -DNDEBUG -mavx2 -mfma -fno-lto`），校验和见 raw `library.sha256`。
- 命令与边界：`python3 <raw>/run_ab.py` 与 `python3 <raw>/run_focused.py` 复用 `bench_ncontig`，固定 guest CPU 2，通过 `LD_LIBRARY_PATH` 切换两侧库；实际注册并绑定 `cpu::linear_f32_w32_avx2_fma` 的 prepared 调用，N 连续权重 `[N,K]`、strides `{1,N}`，热缓存；每进程预热 3 次，`CLOCK_PROCESS_CPUTIME_ID` 5 个目标 20 ms 批次。正式矩阵每形状 4 对交替 AB/BA + 2 对 A/A，聚焦复测 8 对 AB/BA + 3 对 A/A；全输出与 double oracle 对照通过。
- correctness：Release 聚焦 GEMM/Linear/MatMul 测试 893 项通过。
- 结果（prepared Linear N 连续，ns；聚焦复测优先；负值表示拆分候选更快）：

| M × K × N | 基线中位数（ns） | 候选中位数（ns） | A/B 配对中位耗时变化 | A/A 绝对变化（中位 / 最大） |
|---|---:|---:|---:|---:|
| 3 × 512 × 17 | 1083.0 | 981.4 | −10.56% | 0.51% / 2.71% |
| 3 × 512 × 31 | 1452.9 | 1435.7 | −0.50% | 0.58% / 1.27% |
| 3 × 512 × 48（16 列对照） | 1614.1 | 1610.0 | −0.38% | 1.71% / 4.27% |
| 3 × 512 × 63 | 2339.5 | 2306.6 | −1.61% | 1.55% / 2.04% |
| 3 × 4096 × 23 | 6695.1 | 7840.9 | +16.37% | 3.07% / 3.16% |
| 3 × 4096 × 31 | 9090.3 | 10192.9 | +11.78% | 1.41% / 1.86% |
| 2 × 512 × 31 | 1298.2 | 1525.8 | +18.32% | 0.73% / 2.04% |
| 3 × 512 × 15（未改路径对照） | 826.6 | 726.0 | −12.76% | 2.05% / 2.99% |

- raw：`benchmark-results/operators/gemm/20261220T023359Z_e0dd98fb_desktop-qhihogq_ncontig-remainder-split/`（`candidate.patch`、`library.sha256`、`bench_ncontig.cpp`、`run_ab.py`、`run_focused.py`、`results.json`、`focused_results.json`、`processes.jsonl`、`focused_processes.jsonl`、`run_ab.log`、`focused.log`）。
- 结论：Rejected（性能优先；单 K-panel 循环保留）。拆分在大 K 的 `3×4096×23/31` 稳定回退 +16.4%/+11.8%，`2×512×31` 回退 +18.3%，原因与二次遍历 K 及尾列缓存局部性下降一致；`3×512×17` 的 −10.6% 及未改路径 `3×512×15` 的 −12.8% 可能包含函数布局/代码对齐效应，不能作为拆分收益。拆分能复用尾块逻辑，但默认生产路径应保留单 K-panel 循环；跨机复核仍为 Needs More Data。

## FP32 AVX2 N 连续小 M 主体 KC 64 尝试统一到 128

- 范围：N 连续权重、FP32、单线程 hot prepared Linear。将 `RunNContigTinyMDriverAvx2` 的 32 列主体从 `KC=64` 改为与尾块一致的 `KC=128`，并删除 `kNContigTinyMKC`；验证统一 K panel 是否有利。[实现](../../../../src/backend/cpu/kernels/gemm/gemm_a32_b32_avx2.cpp)
- 身份：基线为 `ada62066` 的 KC=64 共享库（`64641344...`），候选为仅改主体 KC=128 后的库（`469b817e...`）；均 GCC 14.2 Release（`-O3 -DNDEBUG -mavx2 -mfma -fno-lto`），校验和见 raw `library.sha256`。
- 命令与边界：`python3 <raw>/run_ab.py` 复用 `bench_ncontig`，固定 guest CPU 2、通过 `LD_LIBRARY_PATH` 切换两侧库，实际注册并绑定 `cpu::linear_f32_w32_avx2_fma` 的 prepared 调用，N 连续权重 `[N,K]`、strides `{1,N}`，热缓存；每进程预热 3 次，`CLOCK_PROCESS_CPUTIME_ID` 5 个目标 20 ms 批次；每形状 4 对交替 AB/BA + 2 对基线 A/A，全输出与 double oracle 对照通过。
- correctness：Release 聚焦 GEMM/Linear/MatMul 测试 893 项通过。
- 结果（prepared Linear N 连续，ns；负值表示候选 KC=128 更快）：

| M × K × N | 基线 KC=64 中位数（ns） | 候选 KC=128 中位数（ns） | A/B 配对中位耗时变化 | A/A 绝对变化（中位 / 最大） |
|---|---:|---:|---:|---:|
| 3 × 64 × 64 | 366.6 | 356.0 | −2.52% | 0.52% / 0.84% |
| 3 × 65 × 64 | 391.4 | 380.7 | −3.51% | 1.82% / 3.51% |
| 3 × 128 × 64 | 563.5 | 574.8 | +2.79% | 1.89% / 2.00% |
| 3 × 129 × 64 | 565.1 | 551.5 | −2.04% | 1.56% / 2.08% |
| 3 × 192 × 64 | 863.0 | 811.0 | −5.69% | 0.93% / 1.84% |
| 3 × 512 × 64 | 1768.2 | 1795.4 | +1.40% | 5.90% / 10.70% |
| 3 × 512 × 65 | 2297.7 | 2372.7 | +3.46% | 0.82% / 1.08% |
| 3 × 512 × 48 | 1622.8 | 1616.1 | −0.30% | 7.06% / 12.74% |
| 3 × 512 × 63 | 2442.6 | 2365.0 | −2.97% | 22.64% / 31.00% |
| 1 × 512 × 64 | 1527.1 | 1527.7 | −0.70% | 2.34% / 3.96% |
| 1 × 4096 × 4096 | 2512628.5 | 4949620.5 | **+97.70%** | 5.72% / 11.21% |
| 2 × 4096 × 4096 | 2711493.6 | 5344917.9 | **+95.04%** | 4.64% / 7.33% |
| 3 × 4096 × 4096 | 3148381.1 | 5869561.2 | **+86.48%** | 6.42% / 11.71% |
| 4 × 512 × 64（blocked 对照） | 2730.9 | 2728.0 | +0.50% | 5.63% / 10.20% |

- 解读：`N=4096` 时，KC=64 的 32 列主体一次 K panel 扫描的 B band 为 `64 × 4096 × 4B = 1 MiB`，可放入本机 P-core 1.25 MiB L2；KC=128 增至 2 MiB，超出 L2 后权重读取回退到更外层缓存，三个大形状出现 86%–98% 回退。小 N/K 形状的差异多在 A/A 噪声内（`3×512×63` A/A 最大 31%）。
- raw：`benchmark-results/operators/gemm/20261220T024552Z_ada62066_desktop-qhihogq_ncontig-smallm-kc128/`（`candidate.patch`、`library.sha256`、`bench_ncontig.cpp`、`run_ab.py`、`results.json`、`processes.jsonl`、`run_ab.log`）。
- 结论：Rejected（性能回退；保留小 M 主体 KC=64 与尾块 KC=128 的差异）。K panel 大小不是可无条件统一的实现细节：主体 32 列覆盖全 N 宽度时受 L2 容量限制，尾块只有 8/16 列且工作集小，128 仍合适；已回退源码并恢复 KC=64 库哈希 `64641344...`。

## FP32 AVX2 K 连续策略选择简化为单一 M/N 界（方案 B）

- 范围：K 连续权重、FP32、单线程 hot prepared Linear。评估将 K 连续策略选择从三分支简化为仅判断 `M >= 9 && N >= 16` 是否进入 `kSplitNK`，其余全部走 16 列 N 分块的原始 RHS 行路径（原 `kFullN` 形状也按 16 列循环，`M=9, N>16, K>=128` 从 `kSplitN` 改走 `kSplitNK`）。[实现](../../../../src/backend/cpu/kernels/gemm/gemm_a32_b32_policy.h)
- 身份：基线为 `189040e5` 工作树（含未提交的策略注释/等价重写，库校验和 `e0152b6f...`），候选为仅将 `PlanF32KContigAvx2` 改为方案 B 后的库（`4c1aef1d...`）；两侧均 GCC 14.2 Release（`-O3 -DNDEBUG -mavx2 -mfma -fno-lto`），校验和见 raw `library.sha256`；基线/候选源码见 raw `baseline_policy.h`、`baseline_worktree.patch`、`candidate.patch`。
- 命令与边界：`g++ -std=c++20 -O2 -Iinclude <raw>/bench_kcontig.cpp -L<raw>/baseline -lAetherMind -o <raw>/bench_kcontig`；`python3 <raw>/run_ab.py` 固定 guest CPU 2，通过 `LD_LIBRARY_PATH` 切换两侧库。实际注册并绑定 `cpu::linear_f32_w32_avx2_fma` 的 prepared 调用；权重逻辑 `[N,K]`、strides `{K,1}`（物理 `[N,K]` 行主序），输入 K 连续、输出 N 连续；热缓存；每进程预热 3 次，`CLOCK_PROCESS_CPUTIME_ID` 采集 5 个目标 20 ms 批次的单次调用中位数；每形状 4 对交替独立进程 AB/BA + 2 对基线 A/A，全输出与 double oracle 对照通过（2e-4 绝对/相对阈值）。
- correctness：`bench_kcontig` 对全部 18 个形状的全输出与 double oracle 对照通过。
- 结果（prepared Linear K 连续，ns；负值表示方案 B 候选更快）：

| M × K × N | 基线中位数（ns） | 候选中位数（ns） | A/B 配对中位耗时变化 | A/A 绝对变化（中位 / 最大） |
|---|---:|---:|---:|---:|
| 9 × 4096 × 4096 | 5179389.6 | 5666396.4 | +10.49% | 4.19% / 6.75% |
| 9 × 1024 × 4096 | 1160887.3 | 1371231.7 | +20.04% | 1.90% / 3.76% |
| 9 × 128 × 4096 | 127855.9 | 127806.4 | -0.95% | 3.98% / 5.90% |
| 9 × 4096 × 512 | 494653.3 | 622009.6 | +25.79% | 3.15% / 4.84% |
| 9 × 4096 × 17 | 16439.9 | 19655.2 | +19.32% | 6.09% / 6.60% |
| 1 × 4096 × 4096 | 2510708.6 | 2551892.4 | +1.12% | 1.77% / 2.82% |
| 1 × 4096 × 512 | 154822.5 | 157090.8 | +1.77% | 8.06% / 12.61% |
| 1 × 128 × 4096 | 39152.4 | 40225.4 | +2.72% | 5.28% / 5.43% |
| 2 × 4096 × 4096 | 2629171.6 | 2686627.5 | +2.95% | 1.04% / 1.90% |
| 2 × 128 × 4096 | 44909.9 | 44326.0 | +0.01% | 1.16% / 1.33% |
| 3 × 64 × 4096 | 28457.3 | 30693.1 | +7.50% | 3.24% / 5.34% |
| 4 × 64 × 4096 | 43649.3 | 38922.9 | -10.83% | 0.78% / 1.08% |
| 8 × 127 × 4096 | 179694.0 | 169520.7 | -6.33% | 4.14% / 5.24% |
| 4 × 4096 × 4096 | 3631987.8 | 3568382.2 | -1.81% | 2.61% / 3.82% |
| 8 × 4096 × 4096 | 5168234.5 | 5153618.6 | +1.75% | 0.02% / 0.03% |
| 16 × 4096 × 4096 | 7757475.2 | 7751407.7 | -0.03% | 2.89% / 4.11% |
| 16 × 512 × 15 | 2713.0 | 2704.6 | -0.52% | 0.21% / 0.28% |
| 9 × 4096 × 15 | 15859.8 | 15713.2 | -1.10% | 1.35% / 2.31% |

- 解读：方案 B 将 `M=9, K>=128, N>16` 改走 `kSplitNK` 后，大形状出现稳定回退（`9×4096×4096` +10.5%、`9×4096×512` +25.8%、`9×4096×17` +19.3%，`9×1024×4096` 配对波动较大但中位 +20.0%）；说明 `kSplitN` 的 3×4 原始行路径在 M=9 仍有实际收益。统一按 16 列循环后，`3×64×4096` 因只有一个 M 行块、缺少 B 复用收益而回退 +7.5%；`4×64×4096` 与 `8×127×4096` 因多个 M 行块共享 16 列 B 块分别改善 -10.8% 与 -6.3%，显示原 `kFullN`/`kSplitN` 的阈值在短 K 与多行块之间承担真实取舍。M<=2 形状变化基本落在 A/A 噪声内；`9×128×4096` 接近零变化。
- raw：`benchmark-results/operators/gemm/20261220T084316Z_189040e5_desktop-qhihogq_kcontig-plan-b/`（`bench_kcontig.cpp`、`run_ab.py`、`results.json`、`processes.jsonl`、`run_ab.log`、`candidate.patch`、`library.sha256`、`baseline_policy.h`、`baseline_worktree.patch`）。
- 结论：Rejected（方案 B 不采用，保持当前三策略 K 连续选路）。若仍需减少枚举分支，只能采用不改选路结果的合并方案并引入 `n_block` 参数，或以 benchmark 证据调整特定阈值；不能把所有原始行形状无条件统一为 16 列循环或把所有 `M=9` 形状送入 `kSplitNK`。已恢复基线源码策略。

## FP32 AVX2 Nx16 Rows=1 四累加链（8 累加器）候选评估

- 决策与范围：评估将 `AccumulateF32TileNx16Avx2<1, 4>` 从偶/奇 K 两组累加链（4 个 YMM 累加器）改为模 4 交错四组累加链（8 个 YMM 累加器），以期突破 4 链 FMA 延迟上限（4 周期延迟 × 2 FMA/周期需 8 条独立链）。机器 DESKTOP-QHIHOGQ，FP32，单线程。范围覆盖会调用 `<1, 4>` 的两类生产路径：KContig `kPackBMicroPanel`/`kPackBMacroPanel` 与 NContig `kBlockedPanel` 中的 1 行 M 尾块（经 `RunF32Nx16RowsAvx2`），以及 `M=1` NContig `kTinyM` 16 列余数块（`RunNContigRemainder16ColAvx2`）。接受条件：候选内层循环加速超出噪声，且 registered/prepared Linear 生产路径在 `<1>` 命中形状上的配对收益稳定超过 A/A 噪声且对照形状无系统性偏移。
- 身份：基线与候选均基于 commit `9d55d507` 加实验前未提交工作树（含上一轮独立的 `static_assert(Rows > 2 || KUnroll == 4)` 契约收紧和两个空行；该基线 diff 原样保存于 raw `baseline_worktree.patch`，恢复后 `git diff` 与其逐字节一致）。候选仅在 `Rows == 1` 分支改为 4 链（`s00/s01` 加 `c10..c31` 三组局部累加器、K4 主循环模 4 分配、尾步按位置落入前 3 链、平衡树合并），`Rows == 2` 与 `Rows >= 3` 源码不动。GCC 14.2 Release，编译参数经 `compile_commands.json` 核对为 `-O3 -DNDEBUG -std=gnu++20 -fPIC -mavx2 -mfma -fno-lto`（AVX2 GEMM 翻译单元）。基线库 SHA-256 `191bd93348ef8c8e...`，候选库 `b49272fbb554ac39...`（完整值见 raw `library.sha256`）。基线源码快照 `baseline_gemm_avx2_internal.h`、候选补丁 `candidate.patch` 均保留。机制复测用临时双模式库（SHA-256 `41c8c5d3065f3638...`），由临时补丁 `switch_patch.patch` 生成，测完已恢复纯候选源码；工作树现已恢复为实验前基线。选路验证 `routing_check` 直接调用 `SelectF32Avx2RhsContiguity`、`PlanF32KContigAvx2`、`PlanF32NContigAvx2` 并按 `RunF32Nx16RowsAvx2` 贪心 6/4/3/2/1 规则模拟 `<1>` 行数（raw `routing.json`）。
- 命令与边界：
  - 构建与单测：`cmake --build build-release --target aethermind_unit_tests -j`；`./build-release/tests/unit/aethermind_unit_tests --gtest_filter='*CPUKernelGemm*:*LinearA16*:*CPUKernelLinear*:*CPUKernelMatMul*:*CpuLinearOptimized*:*F32GemmAlignment*'`（候选与恢复后的基线各跑一次，日志 `focused_tests.log`、`restored_focused_tests.log`）。
  - 反汇编核对：`objdump -d -C -M intel` 对比 `noipa` 包装编译单元（`probe_rows1.cpp` 分别包含基线/候选头）和生产 `gemm_a32_b32_avx2.cpp.o` 中的 `AccumulateF32TileNx16Avx2<1, 4>` 实例（汇总 `disasm_probe_summary.json`）。基线与候选 K4 主循环均为 17 条指令、8 条 `vfmadd`，循环内 YMM 栈访问为 0；FMA 目标 YMM 寄存器数从基线 4 个（`ymm0..ymm3`）变为候选 8 个不同寄存器（`ymm1..ymm8`），整函数 YMM 栈存储为 0。
  - 生产路径独立进程 A/B：harness `bench_rows1.cpp` 经 `CpuBackend::PrepareKernel(OpType::kLinear, kPlain)` 绑定并断言描述符为 `cpu::linear_f32_w32_avx2_fma`；KContig 权重逻辑视图 `[N,K]` strides `{pitch,1}`（`pitch=K`），NContig 权重视图 `[N,K]` strides `{1,pitch}`（`b_n_stride=1, b_k_stride=pitch`）。通过 `LD_LIBRARY_PATH` 切换基线/候选库（`ldd` 已核实指向对应快照），`taskset -c 2` 固定 guest CPU 2（拓扑显示 CPU 2 与 CPU 3 为同一物理核的 SMT 兄弟）。热缓存，每进程预热 3 次，`CLOCK_PROCESS_CPUTIME_ID` 采 5 个目标 20 ms 批次的单次调用中位数。完整轮（raw `independent_process_ab/`）每形状 8 对交替 AB/BA + 4 对基线 A/A（共 24 个独立进程）。正确性门禁：全输出 `isfinite` + 覆盖首尾行、末 8 行、M 余数边界行与首尾/余数边界列的抽样 FP64 对照，误差判据为相对 L1 范数 `abs_err / sum|a_i*b_i| <= 1e-5`。测试输入乘 `0.013731F`（非二进制有限小数）使部分和在 FP32 下真实舍入、链顺序差异可在输出位中观察；不触发 `<1>` 的对照形状两侧输出 FNV-1a 哈希完全相同（`hash_eq=是`）而命中形状不同（`hash_eq=否`），由 runner 断言确认选路命中。首轮 4 个形状后因 KContig `pitch` 误填为 `N` 触发 harness 参数校验退出，部分结果和 traceback 保留于 raw `attempt1_partial/`，修正 `pitch=K` 并重跑完整轮。
  - 机制微核对照（非生产结论依据，用于解释机制）：`micro/bench_micro.cpp` 链接基线/候选两个 `AccumulateF32TileNx16Avx2<1, 4>` 包装函数（同二进制、同输入缓冲，`CLOCK_THREAD_CPUTIME_ID`），12 个 `A-B-B-A` 平衡块（负值为候选更快），固定 CPU 2。另做寄存器/加载消融诊断（`micro/diag/loop_diag.cpp`、`ablate.cpp`，固定 8 个不同累加器逐次增减 B 向量加载与 A 广播项）定位共享瓶颈。
  - 临时双模式同进程交错尝试：曾构建临时开关库（`g_rows1_k4_ab_mode` 在 K 循环外选分支，setter 在计时外设置），在同一进程内按 8–12 ms CPU 时间切片交错 A/B 与 A/A。其冒烟结果显示即便同代码 A/A 切片中位绝对差也有 2.4%–5.4%，短切片频率/调度抖动超过预期信号；正式裁决以独立进程 A/B 的噪声对照和微核机制对照为主。双模式 `.so` 中两个 17 指令 K4 内层循环均核对无 YMM 栈访问（`switch_disasm_summary.json`）。
- 结果：
  - correctness：候选库与恢复后的基线库上述聚焦单测均为 **676/676 通过**。完整轮 20 个形状 × 每形状 12 对共 240 对进程（480 次进程调用）全部通过全输出 `isfinite` 与 FP64 相对 L1 误差门禁，最大 `max_rel_l1_err` 为 `8.02e-07`（阈值 `1e-5`）；各形状两侧描述符均为 `cpu::linear_f32_w32_avx2_fma`，跨进程输出哈希一致，且命中 `<1>` 的形状基线/候选哈希不同、未命中 `<1>` 的对照形状哈希完全相同。
  - 反汇编与机制对照：候选 K4 主循环确实生成了 8 个不同累加目标、零栈溢出，但**微核内层吞吐并未提升**：

| 微核场景 | kc | B 行距（元素） | 基线中位数（ns/调用） | 候选中位数（ns/调用） | A-B-B-A 配对中位变化 | IQR |
|---|---:|---:|---:|---:|---:|---|
| L1_kmajor_kc512 | 512 | 16 | 242.70 | 241.77 | +0.309% | [-0.699%, +2.004%] |
| L1_kmajor_kc128 | 128 | 16 | 64.53 | 64.20 | -0.846% | [-2.617%, +1.216%] |
| strided_b4096_kc512 | 512 | 4096 | 1219.88 | 1248.56 | +3.762% | [+1.671%, +5.593%] |
| strided_b4096_kc128 | 128 | 4096 | 98.07 | 99.12 | +1.196% | [+0.114%, +2.398%] |

  - 瓶颈消融（固定 CPU 2，`CLOCK_THREAD_CPUTIME_ID`，各 5 次取最优 `ns/iter`，每次迭代 8 条 FMA）：
    - 纯寄存器 FMA（无加载）：4 链 `RegFma 4 acc (8 FMA/iter)            ns/iter=1.8350 (approx cycles @4.2GHz=7.71)`，8 链 `RegFma 8 acc (8 FMA/iter)            ns/iter=0.9154 (approx cycles @4.2GHz=3.84)` —— 去掉内存加载后 4 链确为延迟瓶颈，8 链可使内层吞吐翻倍（符合 FMA 延迟理论）。
    - 加入真实加载后（`ablate.cpp` 固定 8 个不同累加器）：纯 8 条内存操作数 FMA（8 次加载、0 广播）`V1: ns/iter=1.2006 -> approx cycles @4.4GHz=5.28`；微核真实模式（8 次 B 向量加载 + 4 次 A 广播 = 12 次加载喂 8 条 FMA）标准表达式 `V3: ns/iter=1.9732 -> approx cycles @4.4GHz=8.68`、分离局部变量表达式 `V4: ns/iter=1.5697 -> approx cycles @4.4GHz=6.91`（在 CPU 0 / 8 上数值一致）。即该模式的有效加载吞吐约 1.5–1.7 loads/周期，12 次加载本身就需要约 7–8 周期/迭代，恰好与 4 链 FMA 延迟下界（4 步 8 周期）重合——**加载端口吞吐先饱和，累加链不是该微核的限制因素**。
  - 生产路径独立进程 A/B（完整轮，配对中位变化负值表示候选更快）：

| 形状名 | 策略 | `<1>` 输出占比（模拟） | 基线中位数（ns） | 候选中位数（ns） | A/B 配对中位变化 | A/A 绝对变化（中位 / 最大） | 两侧输出哈希相同 |
|---|---|---:|---:|---:|---:|---:|---|
| k_m11_target | kPackBMicroPanel | 9.09% | 6286340.9 | 6159077.5 | -4.12% | 1.81% / 5.45% | 否 |
| k_m13_target | kPackBMicroPanel | 7.69% | 6732540.9 | 6580881.2 | -3.07% | 1.47% / 3.49% | 否 |
| k_m17_target | kPackBMicroPanel | 5.88% | 7974808.0 | 7898612.3 | -1.00% | 1.02% / 2.80% | 否 |
| k_m11_k1024_target | kPackBMicroPanel | 9.09% | 1453209.3 | 1422616.6 | -3.24% | 2.37% / 6.48% | 否 |
| k_m11_k1027_tail_target | kPackBMicroPanel | 9.09% | 339668.1 | 329569.0 | -2.93% | 1.09% / 3.25% | 否 |
| k_m11_n512_target | kPackBMicroPanel | 9.09% | 684014.8 | 687988.8 | -1.16% | 2.18% / 8.48% | 否 |
| k_m577_macro_tail | kPackBMacroPanel | 0.17% | 174078232.0 | 175142569.5 | +0.22% | 1.74% / 7.59% | 否 |
| k_m12_control | kPackBMicroPanel | 0.00% | 6432891.4 | 6371599.1 | -1.34% | 1.11% / 5.01% | 是 |
| k_m16_control | kPackBMicroPanel | 0.00% | 7599028.3 | 7591920.8 | +0.59% | 2.24% / 2.54% | 是 |
| k_m576_macro_control | kPackBMacroPanel | 0.00% | 169074880.5 | 166652855.0 | -0.59% | 1.32% / 2.08% | 是 |
| n_m1_n80_target | kTinyM | 20.00% | 23317.5 | 23026.2 | -1.22% | 0.64% / 6.78% | 否 |
| n_m1_n208_target | kTinyM | 7.69% | 70943.6 | 72411.8 | +1.78% | 2.61% / 8.34% | 否 |
| n_m1_n80_k1024_target | kTinyM | 20.00% | 4555.6 | 4569.6 | -0.03% | 1.09% / 2.09% | 否 |
| n_m1_n80_pitch256_target | kTinyM | 20.00% | 52788.6 | 52836.2 | -0.78% | 5.31% / 10.93% | 否 |
| n_m1_n64_control | kTinyM | 0.00% | 13923.0 | 13230.5 | -3.00% | 4.00% / 4.45% | 是 |
| n_m1_n96_control | kTinyM | 0.00% | 27862.3 | 27205.6 | -0.15% | 5.02% / 10.24% | 是 |
| n_m1_n4112_sparse | kTinyM | 0.39% | 3164373.5 | 3141678.9 | -0.55% | 1.62% / 11.05% | 否 |
| n_m97_btail_target | kBlockedPanel | 1.03% | 34685480.0 | 35094532.5 | +1.10% | 1.38% / 9.20% | 否 |
| n_m101_btail_target | kBlockedPanel | 0.99% | 36165021.0 | 38671526.5 | +7.99% | 1.18% / 11.49% | 否 |
| n_m96_control | kBlockedPanel | 0.00% | 38124240.0 | 34168725.5 | -2.56% | 0.26% / 1.58% | 是 |

  - 噪声与布局干扰分析：
    - 不执行 `<1>` 且两侧输出逐位相同的对照形状同样出现系统性 A/B 偏移：`n_m1_n64_control` 配对中位 **-3.00%**（A/A 中位 4.00%），`k_m12_control` **-1.34%**，`n_m96_control` 8 对 A/B 范围达 `[-22.64%, +5.97%]` 而 A/A 最大仅 1.58%。`nm` 对比两侧 `.so` 符号地址显示，`<1, 4>` 自身起始地址未变（shift +0），但候选代码体积变化使后续 `RunNContigTinyMDriverAvx2` 起始地址偏移 **+96 字节**，其起始偏移 mod 64 从 **16 变为 48**，改变了未改动热循环的对齐，足以解释 `M=1, N=64`（几乎全走 `TinyMDriver`）对照组的系统性偏移。
    - 多个形状存在非平稳跨进程漂移：如 `k_m13_target` 8 对 A/B 范围为 `[-17.14%, +1.48%]`，`n_m101_btail_target` 前 4 对为 `+12%～+32%`、后 4 对为 `-1.5%～+3.9%`。KContig 3 层 `<1>` 目标虽有 3 个形状落在 -2.9%～-3.2% 的配对中位，但与对照组偏移和 A/A 噪声处于同一量级，且微核机制对照直接证明内层没有加速，不能把这些差值归因于候选改进。
- raw：`benchmark-results/operators/gemm/20261224T165725Z_9d55d507_desktop-qhihogq_nx16-rows1-8acc/`（`baseline/`、`candidate/`、`library.sha256`、`baseline_worktree.patch`、`candidate.patch`、`baseline_gemm_avx2_internal.h`、`pure_candidate_backup/`、`switch_patch.patch`、`switch_lib/`、`disasm_probe_summary.json`、`switch_disasm_summary.json`、`focused_tests.log`、`restored_focused_tests.log`、`restored_baseline.sha256`、`independent_process_ab/`（`results.json`、`processes.jsonl`、`run_ab.log`、`routing.json`）、`attempt1_partial/`、`micro/`（`bench_micro.cpp`、`micro_results.jsonl`、`wrap_base.s`、`wrap_cand.s`、`diag/` 各诊断源码与结果文本）、`bench_rows1.cpp`、`routing_check.cpp`、`run_ab.py`、`build_bench.sh`）。
- 结论：**Rejected（不采用 8 累加器改动，已恢复基线源码）**。理由有三点相互印证：(1) 机制层面，`Rows=1` Nx16 每 4 个 K 步的 12 次加载（8 次 B 向量 + 4 次 A 广播）在加载端口上的耗时已与 4 链 FMA 延迟下界重合，8 累加器微核实测加速在 A/A 噪声内（L1 k-major B 下 +0.31% / -0.85%，跨步 B 下还略慢 +3.76% / +1.20%）；(2) 生产独立进程 A/B 中，不执行 `<1>` 的位一致对照形状出现同量级偏移，且受未改动驱动函数对齐移动（`RunNContigTinyMDriverAvx2` mod 64 由 16 变 48）和非平稳跨进程漂移污染，按 §6/§7.2 不能将观测差值判为收益（亦不满足 Accepted 门禁）；(3) 候选改动会改变浮点归约结合顺序（非逐位兼容），在没有真实收益的情况下不值得承担数值顺序变化与额外代码复杂度。已恢复实验前 `gemm_avx2_internal.h`，恢复后 `git diff` 与 `baseline_worktree.patch` 逐字节一致，重建 `libAetherMind.so` 的 SHA-256 与基线 `191bd93348ef8c8e...` 完全相同，恢复后 676 项聚焦单测通过。保留实验前已存在的 `static_assert(Rows > 2 || KUnroll == 4)` 契约收紧（它属于基线的一部分，不属于本候选）。若未来要继续降低 `Rows=1` 内层时间，方向应指向减少加载/FMA 比（例如更宽列块分摊 A 广播、或调整 N 分块让 1 行尾并入其他行块避免单独 Nx16 微核）而非增加累加链数，并需重新做机制与生产双层验证。

- 后续状态补充（用户明确决定落地）：用户明确要求采用上述 `Rows == 1` 4 链/向量（8 个 YMM）实现且不再跑 benchmark。已将纯候选代码（不含临时 `g_rows1_k4_ab_mode` 开关或 setter，与 `candidate.patch` / `pure_candidate_backup/gemm_avx2_internal.h` 完全一致）落地到 `src/backend/cpu/kernels/gemm/gemm_avx2_internal.h`，并同步更新 handbook 现行描述（`GEMM 内核.md`、`SIMD 优化内核.md`、`线性变换算子.md`）。落地代码重新构建 Release 并通过同一聚焦单测 676/676（日志 `landed_focused_tests.log`）。上文结论保留为本次 benchmark 评估的历史裁决，不影响当前代码已按用户决定采用该实现的事实。

## FP32 AVX2 Nx16/Nx8 行尾平衡拆分（7→4+3、5→3+2）候选评估

- 决策与范围：评估 `RunF32Nx16RowsAvx2` 与 `RunNContigRemainder8ColAvx2` 将贪心 6/4/3/2/1 改为 7 行拆 4+3、5 行拆 3+2（使 `Rows=1` 只覆盖单行尾块）后，对命中该拆分的生产路径 M 尾块形状（M=5/7/11/17 等）的影响。机器 DESKTOP-QHIHOGQ，FP32，单线程，prepared plain Linear（`CpuBackend::PrepareKernel`，全部形状断言 descriptor 为 `cpu::linear_f32_w32_avx2_fma`）。注意：K 连续 plain Linear 的 M=5/7 走 `kRawRowsBlockedN` 直连路径，不经过 Nx16 分解；因此 M=5/7 的拆分命中形状用 N 连续 `kBlockedPanel` 覆盖，K 连续 macro 尾块用 M=581/583（尾块 5/7）覆盖。接受条件：目标形状配对收益超出 A/A 与对照噪声；若出现稳定回退则不满足全局接受。
- 身份：基线为 commit `2a521ad9` 的 `src/backend/cpu/kernels/gemm/gemm_a32_b32_avx2.cpp` 加同一未提交工作树（含上一轮已落地的 `Rows=1` 4 链实现与文档）构建；候选仅为当前工作树 `gemm_a32_b32_avx2.cpp`（新增 `NextF32RowTileRows` 与 switch 分发，并同步 Nx8 尾块循环），其余源码完全相同。源码快照为 raw `baseline_gemm_a32_b32_avx2.cpp`、`candidate_gemm_a32_b32_avx2.cpp`，差分为 `decomposition.patch`，完整工作树差分为 `candidate_worktree.patch`。GCC 14.2 Release，`build-release` 下 `-O3 -DNDEBUG -std=gnu++20 -fPIC -mavx2 -mfma`。基线库 SHA-256 `1e30f1d46bb436f9cd1c576e28eb166b1ffcfe497454d17f5416b3b1635d0553`，候选库 `dd033113918e1746b26a1cd65048815f290a8bc424c5bca312a2595cc53b9d54`（`library.sha256`）。符号布局对比（`symbol_layout.txt`）：`RunKContigPackBMicroPanelDriverAvx2` 大小 0x359→0x378，`RunF32MacroPanelDriverAvx2<kPackNContigMacroConfig>` 0x5ce→0x61e，`<kRawNContigMacroConfig>` 0x3b4→0x3cf；后续驱动/微核起始地址出现 +0x30～+0x90 偏移，对照形状用于估计这类布局噪声。
- 命令与边界：
  - 构建与库切换：`cmake --build build-release --target AetherMind -j`；基线与候选分别用对应 `gemm_a32_b32_avx2.cpp` 构建并快照为 `baseline/libAetherMind.so` 与 `candidate/libAetherMind.so`，通过 `LD_LIBRARY_PATH` 切换（`ldd` 核实路径）。
  - 生产路径 harness：`bench_split.cpp` 经 `CpuBackend::PrepareKernel(OpType::kLinear, kPlain)` 绑定并调用冻结 driver；K 连续权重视图 `[N,K]` strides `{pitch,1}`（`pitch=K`），N 连续权重视图 `[N,K]` strides `{1,pitch}`（`b_n_stride=1, b_k_stride=pitch`）。`taskset -c 2`，每进程预热 3 次，`CLOCK_PROCESS_CPUTIME_ID` 采 5 个目标 20 ms（M≥512 macro 形状 50 ms）批次的单次调用中位数。
  - 配对方式：27 个形状，每形状 8 对交替 A→B/B→A 独立进程 + 4 对基线 A/A（共 648 个独立进程）；记录每对变化、A/A 绝对变化和输出哈希。正确性门禁：全输出 `isfinite`；按首尾行/末 8 行/分布行与首尾/余数边界列做 FP64 对照，判据 `abs_err / sum|a_i*b_i| <= 1e-5`；两侧路由由 `routing_check.cpp` 校验策略与 6/4/3/2/1 拆分变化（`routing.json`）。
  - 命中确认：目标形状两侧输出 FNV-1a 哈希均不相同（链顺序变化生效），对照形状与 A/A 两侧哈希相同；全部 27 形状两侧 descriptor 均为 `cpu::linear_f32_w32_avx2_fma`，216 对 A/B 与 108 对 A/A 全部通过正确性门禁，最大 `max_rel_l1_err` 为 `7.85e-07`（阈值 `1e-5`）。
- 结果（中位数单位 µs；配对变化负值表示候选更快；A/A 为基线自比绝对变化）：

| 形状名 | 策略 | 拆分变化 | 基线 µs | 候选 µs | A/B 配对中位 [范围] | A/A 绝对（中位 / 最大） | 两侧哈希相同 |
|---|---|---|---:|---:|---|---|---|
| k_m11_k512_n512_target | kPackBMicroPanel | 11:[6,4,1]->[6,3,2] | 81.34 | 83.40 | +3.56% [-2.62%, +4.38%] | 1.37% / 2.35% | 否 |
| k_m13_k512_n512_target | kPackBMicroPanel | 13:[6,6,1]->[6,4,3] | 88.08 | 93.42 | +7.16% [+4.29%, +13.88%] | 0.37% / 1.51% | 否 |
| k_m17_k512_n512_target | kPackBMicroPanel | 17:[6,6,4,1]->[6,6,3,2] | 106.86 | 108.42 | +1.38% [-13.08%, +5.95%] | 1.03% / 2.00% | 否 |
| k_m11_k4096_n4096_target | kPackBMicroPanel | 11:[6,4,1]->[6,3,2] | 6326.90 | 6485.44 | +2.68% [-4.80%, +8.07%] | 6.96% / 14.01% | 否 |
| k_m13_k4096_n4096_target | kPackBMicroPanel | 13:[6,6,1]->[6,4,3] | 6727.24 | 7108.59 | +5.20% [+2.80%, +8.57%] | 1.99% / 3.55% | 否 |
| k_m17_k4096_n4096_target | kPackBMicroPanel | 17:[6,6,4,1]->[6,6,3,2] | 7946.95 | 8096.50 | +2.19% [-2.59%, +7.22%] | 1.63% / 3.30% | 否 |
| k_m517_k1024_n256_macro_target | kPackBMacroPanel | 37:[6,6,6,6,6,6,1]->[6,6,6,6,6,4,3] | 2188.83 | 2175.37 | -0.99% [-3.71%, +1.84%] | 0.37% / 0.69% | 否 |
| k_m581_k1024_n256_macro_target | kPackBMacroPanel | 5:[4,1]->[3,2] | 2471.13 | 2468.53 | -0.15% [-5.26%, +2.10%] | 2.01% / 7.72% | 否 |
| k_m583_k1024_n256_macro_target | kPackBMacroPanel | 7:[6,1]->[4,3] | 2480.47 | 2473.66 | -1.65% [-8.84%, +3.58%] | 0.71% / 6.20% | 否 |
| n_m5_k512_n512_target | kBlockedPanel | 5:[4,1]->[3,2] | 51.35 | 39.24 | -23.43% [-27.24%, -21.00%] | 0.86% / 3.45% | 否 |
| n_m7_k512_n512_target | kBlockedPanel | 7:[6,1]->[4,3] | 55.93 | 44.41 | -20.71% [-23.32%, -19.18%] | 1.52% / 3.54% | 否 |
| n_m11_k512_n512_target | kBlockedPanel | 11:[6,4,1]->[6,3,2] | 78.41 | 65.59 | -15.92% [-18.55%, -7.42%] | 2.63% / 3.45% | 否 |
| n_m13_k512_n512_target | kBlockedPanel | 13:[6,6,1]->[6,4,3] | 80.81 | 70.39 | -12.23% [-15.19%, -10.17%] | 1.10% / 4.66% | 否 |
| n_m17_k512_n512_target | kBlockedPanel | 17:[6,6,4,1]->[6,6,3,2] | 103.95 | 92.44 | -11.87% [-17.10%, -6.28%] | 3.22% / 3.81% | 否 |
| n_m5_k4096_n4096_target | kBlockedPanel | 5:[4,1]->[3,2] | 8316.82 | 7876.88 | -5.72% [-12.86%, +0.08%] | 0.76% / 5.06% | 否 |
| n_m7_k4096_n4096_target | kBlockedPanel | 7:[6,1]->[4,3] | 8925.67 | 9040.98 | +1.71% [-0.64%, +4.55%] | 3.45% / 11.87% | 否 |
| n_m11_k4096_n4096_target | kBlockedPanel | 11:[6,4,1]->[6,3,2] | 10332.35 | 10286.37 | -0.27% [-1.88%, +2.08%] | 0.14% / 3.09% | 否 |
| n_m13_k4096_n4096_target | kBlockedPanel | 13:[6,6,1]->[6,4,3] | 10858.75 | 11167.12 | +3.13% [-0.28%, +5.57%] | 1.75% / 2.96% | 否 |
| n_m17_k4096_n4096_target | kBlockedPanel | 17:[6,6,4,1]->[6,6,3,2] | 12287.70 | 12174.58 | -0.27% [-5.51%, +3.71%] | 2.53% / 4.93% | 否 |
| n_m5_k1024_n79_rem_target | kBlockedPanel | 5:[4,1]->[3,2]; x8: 5:[4,1]->[3,2] | 9.74 | 9.45 | -3.18% [-6.44%, +3.70%] | 2.23% / 2.60% | 否 |
| n_m7_k1024_n79_rem_target | kBlockedPanel | 7:[6,1]->[4,3]; x8: 7:[6,1]->[4,3] | 11.66 | 12.25 | +5.06% [+3.37%, +6.48%] | 0.38% / 0.47% | 否 |
| k_m12_k512_n512_control | kPackBMicroPanel | — | 80.15 | 80.57 | +0.85% [-4.71%, +5.53%] | 0.88% / 1.52% | 是 |
| k_m12_k4096_n4096_control | kPackBMicroPanel | — | 6295.87 | 6361.50 | +1.11% [-1.51%, +6.29%] | 1.03% / 1.39% | 是 |
| k_m576_k1024_n256_macro_control | kPackBMacroPanel | — | 2448.79 | 2469.40 | +0.75% [-0.33%, +2.83%] | 1.96% / 4.26% | 是 |
| n_m6_k4096_n4096_control | kBlockedPanel | — | 8381.97 | 8204.63 | -1.91% [-5.99%, +0.73%] | 1.71% / 2.80% | 是 |
| n_m12_k512_n512_control | kBlockedPanel | — | 54.29 | 54.15 | +0.78% [-4.63%, +5.17%] | 2.39% / 2.82% | 是 |
| n_m6_k1024_n79_rem_control | kBlockedPanel | — | 8.71 | 8.68 | +0.27% [-5.72%, +19.18%] | 1.04% / 3.50% | 是 |

  - 结果解读：
    - **N 连续 `kBlockedPanel` 缓存驻留小 M（K=N=512）收益明确**：M=5/7/11/13/17 配对中位 **-23.43%～-11.87%**，8 对范围均落在负值区间（仅 n_m11 上界 -7.42%），A/A 中位 0.86%～3.22%，同形控制 n_m12_k512 仅 +0.78%；说明 N 连续小形状下消除单独 `Rows=1` 遍历的收益超出噪声。
    - **N 连续 streaming 大形状（K=N=4096）基本中性**：-5.72%～+3.13%，其中 n_m13 +3.13% 的 8 对范围 [-0.28%, +5.57%]、A/A 1.75%/2.96%，控制 n_m6 为 -1.91%，不能判为一致改善或回退（带宽限制下计算拆分差异被摊薄）。
    - **N 尾 8 列挂载（N=79）出现方向分裂**：n_m7 配对中位 **+5.06%**（8 对范围 [+3.37%, +6.48%]，A/A 仅 0.38%/0.47%，控制 n_m6 +0.27%）为稳定回退；n_m5 -3.18% 但 A/A 中位 2.23%、范围跨零，不能判为收益。
    - **K 连续 `kPackBMicroPanel` 的 M=11/13/17 出现稳定回退**：K=N=512 为 +3.56%/+7.16%/+1.38%，K=N=4096 为 +2.68%/+5.20%/+2.19%；对应控制 k_m12 为 +0.85%/+1.11%，M=13（旧 [6,6,1]→新 [6,4,3]）在两组 K/N 均超过控制与 A/A 噪声。机制上与 `Rows=3` 仅 6 条独立累加链（4-cycle FMA 延迟下约 1.5 FMA/cycle）而 `Rows=6/4` 具备 12/8 条链的差异一致；K 连续直连/打包 B 的布局下 `Rows=1`（4 链 8 累加器）并未呈现 N 连续小形状中的拖累效应。
    - **K 连续 macro 尾块（M=517/581/583）在噪声内**：受影响尾块只占 0.17%～0.34% 输出，观测 -0.15%～-1.65%，A/A 最大 7.72%，不作为支持或反对依据。
  - 噪声与布局：各形状 A/A 中位 0.37%～3.45%（streaming 最大单次 14.01%）；对照形状配对中位 +0.27%～+1.11%（n_m6 streaming -1.91% 在 A/A 1.71%/2.80% 范围内）。符号大小/地址变化见 `symbol_layout.txt`：未改动驱动与微核起始地址有 +0x30～+0x90 偏移，因此以同形控制与 A/A 共同约束判读；本次未采 cache counter，N 连续 cache-fit 的大幅收益与 K 连续回退的微架构归因需裸机与 counter 复核。
- raw：`benchmark-results/operators/gemm/20261225T161934Z_2a521ad9_desktop-qhihogq_nx16-balanced-row-split/`（`baseline/`、`candidate/`、`library.sha256`、`baseline.sha256`、`candidate.sha256`、`baseline_gemm_a32_b32_avx2.cpp`、`candidate_gemm_a32_b32_avx2.cpp`、`decomposition.patch`、`candidate_worktree.patch`、`bench_split.cpp`、`bench_split`、`build_bench.sh`、`routing_check.cpp`、`routing_check`、`run_ab.py`、`routing.json`、`results.json`、`processes.jsonl`、`run_ab.log`、`summary_table.txt`、`symbol_layout.txt`、`summarize.py`）。
- 结论：**Needs More Data（全局统一启用未通过；按路径分离裁决）**。(1) N 连续 `kBlockedPanel` 缓存驻留小 M（K=N=512）目标形状的 11.87%～23.43% 收益稳定超出 A/A 与对照，Accepted；(2) K 连续 `kPackBMicroPanel` M=11/13/17 的 1.38%～7.16% 回退在 M=13 上超过控制与 A/A 噪声，Rejected for that path；(3) 当前工作树在测量前后保持用户先前指示的全局实现，本记录未改源码；若按证据收窄，可仅在 N 连续主体保留 7→4+3、5→3+2（或为 `RunF32Nx16RowsAvx2` 增加按 RHS 布局/策略选择的拆分参数），并同步处理 N 尾 `N=79,M=7` 的 +5.06% 回退。待补项：裸机交错 A/B 复核、cache counter/反汇编机制确认、以及按路径收窄后的融合回归。

- 后续状态（用户决定撤回）：审阅完整 A/B 结果后，用户决定撤回该拆分逻辑。已恢复基线 `src/backend/cpu/kernels/gemm/gemm_a32_b32_avx2.cpp` 的 6/4/3/2/1 贪心拆分（含 `RunNContigRemainder8ColAvx2` 的 8 列尾块循环），并撤销相关 handbook/优化文档中的 7→4+3、5→3+2 现行描述；上文 benchmark 记录与 raw 产物保留为历史证据，不代表当前代码启用了该拆分。

## 移除 FP32 AVX2 GEMM 入口的 GCC sibling-call 调用边界宏

- 决策与范围：删除 `gemm_a32_b32_avx2.cpp` 中仅针对 GCC 的 `AM_GEMM_AVX2_KEEP_CALL_BOUNDARY` 宏及其在两个入口上的 `[[gnu::optimize("no-optimize-sibling-calls")]]` 属性，验证当前入口结构下 K/N 连续 prepared plain Linear 生产路径无性能回退。覆盖历史回归形状（`M=16,K=N=4096`、`M=32,K=N=512`）、删宏后由普通 `call` 变为尾 `jmp` 的低 M/N 余数路径，以及未改调用形式的 N 连续控制形状。FP32、单线程、hot 缓存重复调用；接受条件为各形状配对中位变化处于同组 A/A 噪声内且无稳定回退。历史 `54h5mmi-gemm.md` 记录的是引入该边界时的实验，本次按当前入口结构重新验证。
- 身份：基线 commit `05634620`（干净工作树，保留宏）构建的 `libAetherMind.so` SHA-256 `985fe0c4a3fa2e6a1c62233dac20ad2a0d48ba1f94d8bfbf1fc3a2081ba843d8`；候选仅删除上述宏、两处属性与 `#undef`（补丁 `macro_removal.patch`），库 SHA-256 `cf77e926030f90c68c21bcfeee70d71471def32e42b50d74747965ce1c508e8d`。两侧所有形状 descriptor 均为 `cpu::linear_f32_w32_avx2_fma`；GCC 14.2 Release、`-O3 -DNDEBUG -std=gnu++20 -fPIC -mavx2 -mfma -fno-lto`。入口反汇编对比见 `entry_call_summary.txt`：删除后 `RunF32MacroPanelDriverAvx2`、`RunKContigPackBMicroPanelDriverAvx2`、`RunNContigTinyMDriverAvx2` 仍为普通 `call`；仅 `M<=2` 的 `RunKContigRawRowsAvx2`、K 连续 N 尾以及 N 连续 remainder-only 分支变为尾 `jmp`。
- 命令与边界：`cmake --build build-release --target AetherMind aethermind_unit_tests -j` 分别构建两侧并快照 `baseline/libAetherMind.so`、`candidate/libAetherMind.so`，通过 `LD_LIBRARY_PATH` 切换。`bench_macro_removal.cpp` 经 `CpuBackend::PrepareKernel(OpType::kLinear, kPlain)` 绑定并调用生产入口；`taskset -c 2`；每进程先做一次正确性调用（全输出有限性 + FP64 抽样 `max_rel_l1_err <= 1e-5`）和 2 次预热，再用 `CLOCK_PROCESS_CPUTIME_ID` 采 5 个批次（目标 12/8/10/5 ms，随形状）取单次调用中位数。每个形状 8 对独立进程 AB/BA 交替 + 2 对基线 A/A + 2 对候选 A/A，共 9 形状、108 对、216 个进程；全部 A/B 与 A/A 两侧输出 FNV-1a 哈希相同，最大 `max_rel_l1_err = 7.56e-07`。聚焦单测 800 项通过（`*Gemm*:*Linear*:*MatMul*-*Inference*:*CliMatrix*`）。
- 结果（耗时为 µs；配对变化负值表示候选更快；A/A 为同实现自比绝对变化）：

| 形状名 | 布局/形状 | 删宏后入口代码生成 | 基线 µs | 候选 µs | A/B 配对中位 [范围] | A/A 绝对（中位 / 最大） | 两侧哈希相同 |
|---|---|---|---:|---:|---|---|---|
| k_m16_k4096_n4096_hist | k 16×4096×4096 | micro driver 仍为 `call` | 6762.19 | 6686.58 | -0.63% [-9.86%, +3.94%] | 2.08% / 3.45% | 是 |
| k_m32_k512_n512_hist | k 32×512×512 | micro driver 仍为 `call` | 153.83 | 155.55 | +1.67% [-4.09%, +4.06%] | 0.70% / 1.99% | 是 |
| k_m2_k4096_n4096_raw | k 2×4096×4096 | RawRowsFullN 变尾 `jmp` | 2488.20 | 2479.91 | +0.02% [-7.07%, +6.60%] | 3.56% / 4.76% | 是 |
| k_m1_k4096_n4096_raw | k 1×4096×4096 | RawRowsFullN 变尾 `jmp` | 2353.58 | 2263.51 | -0.94% [-11.20%, +4.64%] | 2.02% / 2.79% | 是 |
| k_m32_k512_n517_ntail | k 32×512×517 | micro driver 仍为 `call`；N 尾变尾 `jmp` | 162.32 | 162.55 | +0.45% [-7.26%, +4.48%] | 1.17% / 2.75% | 是 |
| k_m512_k1024_n517_macro_ntail | k 512×1024×517 | macro driver 仍为 `call`；N 尾变尾 `jmp` | 4189.35 | 4275.59 | +1.10% [-3.34%, +30.10%] | 0.62% / 4.19% | 是 |
| n_m96_k1024_n12_remainder | n 96×1024×12 | remainder-only 变尾 `jmp` | 28.92 | 29.06 | +0.17% [-1.96%, +2.70%] | 2.00% / 4.17% | 是 |
| n_m96_k1024_n128_wp1024 | n 96×1024×128 | raw N-contig macro driver 仍为 `call` | 205.22 | 204.56 | -0.30% [-15.54%, +4.88%] | 2.23% / 6.32% | 是 |
| n_m96_k1024_n128_wp128 | n 96×1024×128 | raw N-contig macro driver 仍为 `call` | 195.52 | 195.74 | +0.33% [-3.95%, +17.54%] | 1.03% / 5.09% | 是 |

  - 结果解读：9 个形状配对中位为 `-0.94%～+1.67%`，全部落在各自 A/A 波动内；历史回归形状 `m16`/`m32` 分别 `-0.63%`/`+1.67%`，未复现历史上的约 8% 回退。全量采集中 `k_m512` 与两个 N 连续控制形状存在非平稳离群对（最大 `+30.10%`/`-15.54%`/`+17.54%`），因此对 `k_m512` 及两个历史形状各补 8 对、目标 20 ms 的独立进程定向复测（`focused_retest.txt`）：`k_m512` 中位 `-1.22%`（`[-4.10%, +6.18%]`），`k_m32` `-1.67%`（`[-6.70%, -0.48%]`），`k_m16` `-0.81%`（`[-6.97%, +3.87%]`），均无回退。删宏后只有低 M raw-row、N 尾及 N 余数路径变为尾调用，其配对中位均在 A/A 范围内；核心 macro/micro driver 调用保持普通 `call`。
- raw：`benchmark-results/operators/gemm/20261227T025005Z_05634620_desktop-qhihogq_remove-sibling-call-macro/`（`baseline/`、`candidate/`、`baseline.sha256`、`candidate.sha256`、`baseline/gemm_a32_b32_avx2.cpp`、`candidate/gemm_a32_b32_avx2.cpp`、`macro_removal.patch`、`baseline/entry_disasm.txt`、`candidate/entry_disasm.txt`、`entry_call_summary.txt`、`bench_macro_removal.cpp`、`bench_macro_removal`、`run_ab.py`、`summarize.py`、`results.json`、`processes.jsonl`、`run_ab.log`、`focused_retest.txt`、`summary_table.txt`）。
- 结论：**Accepted（移除宏）**。当前入口结构下删除宏不改变主 K/N 连续 blocked/micro/macro driver 的普通调用边界，仅少数尾路径变为尾调用，生产 A/B 与 A/A、定向复测均无回退；聚焦单测 800 项通过。适用范围为本机 GCC 14.2 Release prepared plain Linear；旧机器记录保留其当时结论。
