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

后续整理：移除 `F32UnpackedNBlocking` 与 `F32Avx2Plan::n_blocking`，把 full-N 与 16 列分块并入 `F32Avx2Strategy`（`kUnpackedFullN` / `kUnpackedNBlock16`），选路阈值与执行路径不变。

后续整理：删除 `fold_odd_row` 阈值，所有奇数 M 的 `m_full=args.m`，最后一行统一由 blocked 驱动的 1×16 core 在同一 B-panel pass 内完成。同二进制内临时运行时开关对比（CPU 2 固定，3 次交替进程 × 7 次重复，中位 CPU 时间，输出与 scalar 校验）：fold 在 11×4096×4096 / 13×4096×4096 / 33×4096×4096 快 10%–20%，在阈值外的 11×1024×4096 / 11×2047×1024 / 11×2048×1023 / 11×4096×512 也快 7%–13%；仅 K/N 均较小的 11×512×512、11×1024×512、15×512×512 上 no-fold 略快 4%–6%（绝对差数微秒），1024 级基本持平。

后续整理：`RunPackedPanelDriverAvx2` 默认循环顺序改为 `nb(16) → kb(512) → 行`（原 `kb → nb → 行`）。同二进制内临时开关对比（CPU 2 固定，交替进程 × 5 次重复，中位 CPU 时间，输出与 scalar 校验）：10×4096×4096 / 11×4096×4096 / 16×4096×4096 / 32×4096×4096 / 64×4096×4096 快约 7%–18%，11×4096×11008 / 11×11008×4096 快约 15%–20%，11×1024×4096 快约 10%；256×4096×4096 / 512×4096×4096 快约 10%–11%，1024×4096×4096 持平；仅 11×512×512 上 `kb` 外层略快约 9%（绝对差约 10 µs），11×4096×1024 基本持平。

后续整理：`AccumulateF32Tile6x16Avx2` 的累加器由 `RowSum acc[6]` 改为显式命名的 12 个 `__m256`，保持 K=1 展开与逐行归约顺序。反汇编（GCC 14.2 Release）：热循环每条 K 步仍有 12 条 FMA、6 次 `vbroadcastss`、2 次 B 加载，但 YMM 栈写由 12 条降为 0；函数体 158→108 行。prepared Linear hot 交替进程 A/B（CPU 2 固定，3 次重复取中位）：M=16/K=4096/N=4096 −5.2%、M=64 −6.8%、M=512 −10.3%、M=512/K=N=512 −4.9%、M=128/K=N=512 −4.9%；M=32/K=N=512 与 M=16/K=11008/N=4096 处于噪声范围（后者含单次离群进程）。

后续整理：共享核心 `AccumulateF32TileNx16Avx2<Rows>` 改为按 `Rows` 的 `if constexpr` 分支显式命名累加器（1/2/4/6 行），并直接对跨步 A 行做标量广播；删除 `LoadA` 模板参数、适配包装层与不再使用的 DupA 候选。反汇编（GCC 14.2 Release）YMM 栈访问：`Rows=4` 56→0、`Rows=2` 26→0、`Rows=6` 100→4（余下 4 条是 K4 调度下 2 个累加器的寄存器压力溢出）。全量单测 5391 项通过。
