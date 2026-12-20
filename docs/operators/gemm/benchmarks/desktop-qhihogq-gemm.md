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

- 范围：N 连续权重、FP32、单线程 hot prepared Linear。将 `RunNContigSmallMRemainder16WithTailAvx2<true>` 的单 K-panel 循环拆成独立的 16 列块遍历加 `RunNContigTailAvx2(args, n_full + 16)` 二次遍历；验证“复用尾块函数、简化模板”是否值得。[实现](../../../../src/backend/cpu/kernels/gemm/gemm_a32_b32_avx2.cpp)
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

- 范围：N 连续权重、FP32、单线程 hot prepared Linear。将 `RunNContigSmallMDriverAvx2` 的 32 列主体从 `KC=64` 改为与尾块一致的 `KC=128`，并删除 `kNContigSmallMKC`；验证统一 K panel 是否有利。[实现](../../../../src/backend/cpu/kernels/gemm/gemm_a32_b32_avx2.cpp)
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
