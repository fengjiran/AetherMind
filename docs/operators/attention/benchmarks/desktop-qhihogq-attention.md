# Attention 基准记录 — desktop-qhihogq

| 项 | 值 |
|---|---|
| CPU | Intel Core i9-12900H，guest 20 logical CPUs / 10 cores / SMT 2，检测可用 AVX2/FMA/F16C，无 AVX-512，guest L3 报告 24 MiB |
| OS / kernel | WSL2，6.18.58.1-microsoft-standard-WSL2 |
| Compiler / build | GCC 14.2，Release `-O3 -DNDEBUG`，SIMD TUs 禁用 fast-math 与 FMA contraction |
| 备注 | 单线程；prepared 绑 guest CPU 2，模型绑 CPU 1。不能推导宿主 P/E 核类别、DRAM 带宽或跨机器阈值；无 PMU 样本。 |

## CPU-04 首段：两遍 causal Attention SIMD

- 基线：`0a18f48c` 的 reference build；候选：同 commit + CPU-04 工作树实现。同期 GEMM 格式差异没有改动运算。保留两份共享库及 SHA-256、构建输出、源码差异和独立精度 fixture。性能表用隔离修订前的 Release 二进制；最终修订防止 Debug 中 AVX 版浮点比较/exp helper 被 baseline 链接选用。Release 的短 Decode 和 Prefill 重测与 oracle 检查见 `final/smoke.json`，两份候选库的 hash 分别保存。
- Prepared：`taskset -c 2 ./attention-benchmark-final --benchmark_filter='^BenchmarkAttention/(.*/1/128/1|.*/1/4096/1|F32/1/4096/8|.*/64/64/1)$' --benchmark_min_time=1x --benchmark_repetitions=2`。实际 registry/params binding/invocation；32 Q heads、8 KV heads、head_dim 128。每次准备后检查所有 causal 输出；两组 A/A（四进程）和四组 AB/BA 交错（八进程）。Decode 的 4096/8 轮转 8 份 F32 K/V（256 MiB），每个计时 batch 完整访问八份，实际内存流量未测。其他组复用同一份 cache。

| Prepared 路径 | Decode 128 / hot | Decode 4096 / hot | Prefill 64 / hot |
|---|---:|---:|---:|
| F32 | 0.441 → 0.380 | 15.764 → 14.321 | 7.160 → 5.834 |
| A32 / KV FP16 | 14.551 → 0.478 | 485.001 → 16.900 | 259.799 → 8.029 |
| A32 / KV BF16 | 11.744 → 0.498 | 387.074 → 16.474 | 194.308 → 8.096 |
| BF16 A16 | 35.193 → 0.520 | 1119.439 → 16.411 | 569.577 → 11.018 |

表中为进程内 CPU 时间中位数再取四进程中位数，单位 ms。F32 4096 轮转 256 MiB：15.690 → 13.976 ms；F32 长 Decode/Prefill 的进程区间分离，但部分 F32 组的 A/A 离散接近差幅，不能据此设回退阈值。KV16/BF16 A16 的收益相对逐元素 reference；BF16 A16 还减少了重算 QK 与重复 widening，不能全部归因于指令宽度。

- 模型：独立合成的 1-layer Llama GQA（4 Q heads、2 KV heads、head_dim 128、hidden 512、vocab 128），相同精度/权重与 token 序列、O2/packed、生成 4 token。通过 `tools/run_model_benchmark.py` 走实际 Compile/Prepare、内部 ExecutionPlan 与公开 Generate；两个 context × 四精度 × 四对独立进程交错 A/B，每进程 1 warmup、3 repetitions。32 对报告通过 workload/轨迹对照，生成 token 与 KV 水位一致。O1/O2 两阶段 descriptor 另用 Load/plan 探针核对；O1 不在计时表内。最终库另复验四精度 × O1/O2 共 8 对短 context 的模型轨迹，见 `final/model-smoke/`。

| 模型路径 | 16-token prompt Generate（ms） | 256-token prompt Generate（ms） |
|---|---:|---:|
| F32 | 4.195 → 4.402 | 54.340 → 51.964 |
| A32 / KV FP16 | 8.647 → 3.981 | 854.216 → 68.552 |
| A32 / KV BF16 | 8.519 → 5.012 | 648.336 → 68.786 |
| BF16 A16 | 9.890 → 4.173 | 1036.958 → 71.550 |

F32 Generate 两个 context 的进程区间均重叠，端到端仍为 Needs More Data。该模型只用于执行与性能对照。模型级冻结校准 bundle 本地缺失，既有独立校准验收未重跑；代表性 checkpoint、超长模型 Prefill、其他硬件与 KV16 大工作集轮转未重新验收。

- 正确性：Release 聚焦集 **80/80**，含实际选核、2048-token Decode 与 causal Prefill 的 reference 对拍、stride/tail/fallback、Inf/overflow、非法 visibility 写出前拒绝、KV transaction 和 BF16/KV16 reduced model 回归。现有 glibc interposer 在 prepared Decode 调用中未检测到 malloc-family 调用。ASan/UBSan **26/26**（LSan 关闭）；独立 F16C=OFF、AVX2=OFF 构建各 **26/26**，并核对编译选项。禁用 AVX2 在本机验证 fallback，不代表物理无 AVX 的主机。
- Raw：`benchmark-results/operators/attention/20261118T155102Z_0a18f48c_desktop-qhihogq_cpu04-simd/`，本地 gitignored，无远端 retention。包括 fixture 生成脚本、两份库的 hash、prepared 全部 repetitions、模型报告与对照、失败尝试、测试日志及实际 kernel 名称。
- 结论：**Accepted（本机首段实现和所测生产路径）**，合法 feature/shape 选用 SIMD；F32 公开请求性能、代码路径之外的机器和模型规模仍需补证。继续 CPU-04 的 GQA/KV 复用；单独验证 scratch、归约与长 context。

## CPU-04 第二段：Decode GQA/KV 复用

- 基线使用 `0a18f48c` + 首段最终 SIMD 工作树的 Release 库。候选只替换兼容单 token Decode 的 compute body，保持相同 descriptor、精度、layout 和 KV contract。两阶段的库、hash、ISA 编译命令与源码快照均保存。初轮允许有历史的全部长度，复测版以 16 个可见 token 为启用下限。
- Prepared A/B：`taskset -c 2 ./attention-benchmark --benchmark_filter='^BenchmarkAttention/' --benchmark_min_time=0.012s --benchmark_repetitions=3`。同一 harness 走 registered/resolved + prepared params；独立 analytic guard 用相邻 query heads 的不同 Q 值检查 causal 输出。两组 A/A（四进程），再四组 AB/BA（八进程）。主表用 32 Q heads / 8 KV heads、head_dim 128。单位为 ms，先取进程内 CPU 时间中位数，再取四进程中位数。

| Prepared 路径 | Decode 16 / 单 KV 集合 | Decode 4096 / 单 KV 集合 | Decode 4096 / 四组轮转 |
|---|---:|---:|---:|
| F32 | 0.0456 → 0.0365 | 13.675 → 10.712 | 13.629 → 10.980 |
| A32 / KV FP16 | 0.0626 → 0.0448 | 16.436 → 11.610 | 16.361 → 11.883 |
| A32 / KV BF16 | 0.0615 → 0.0423 | 16.120 → 11.131 | 16.569 → 11.181 |
| BF16 A16 | 0.1110 → 0.0964 | 16.497 → 11.157 | 16.661 → 11.193 |

  4096 各组进程区间分离；轮转 working set 为 128 MiB（F32）或 64 MiB（KV16），不等同于 DRAM 流量。4096 / 2:1 GQA 的观察降幅为 28%～34%；1024 / 3:1 / head_dim 65 的 F32 区间重叠，其余组合降幅 16%～17%。MHA、无历史单 token 和 Prefill 32 作为回退对照，差异与各组波动重叠；不能用全局固定百分比判断回退。

- 模型 A/B：沿用上一段的 1-layer 合成 Llama GQA（4 Q heads / 2 KV heads、head_dim 128），64/512-token prompt，O2/packed，生成 64 token。用 `tools/run_model_benchmark.py`（guest CPU 1）计时真实 ExecutionPlan 和公开 Generate。每组四对交错进程，各 1 warmup + 3 repetitions。32 对报告通过逐步 token、生成轨迹和 KV 水位对照。下表为 512-token prompt，内部 Decode 累加 63 步 Execute 时间，Generate 为整个公开请求。

| 模型路径 | 内部 Decode 总时间（ms） | 公开 Generate 时间（ms） |
|---|---:|---:|
| F32 | 28.625 → 24.319 | 109.571 → 106.876 |
| A32 / KV FP16 | 30.715 → 24.308 | 138.604 → 130.350 |
| A32 / KV BF16 | 31.519 → 24.811 | 133.221 → 127.559 |
| BF16 A16 | 40.998 → 35.671 | 200.059 → 190.562 |

  512-token 内部 Decode 四组进程区间均分离；有些公开 Generate 组区间重叠，百分比不推广到不同模型/机器。短 prompt 各分组及 Prefill 对照见 `model-summary.csv`。未捕获 PMU 指标，未重跑冻结的模型数值校准 bundle。

- Score tile 备选：同一 Release 链接参数，另编译最多 256 个 token 的固定 2 KiB 配对 score tile，超出仍用两遍重算。与本段最终两遍版另做 A/A + 四对 prepared AB/BA；128-token 的局部延迟再降约 12%～17%，4096 没有独立收益。128-token prompt + 128-token generation 的 16 对模型报告均通过轨迹检查，但四种精度的内部 Decode 进程区间均重叠；只有 KV FP16 的公开 Generate 区间分离。未启用原型。Online softmax 会改变归约顺序，本轮未计时。
- 正确性：Release 聚焦集 **83/83**（数值对拍、16-token 边界、odd group/MQA、head tail、可见但不得读的后缀、NaN head 隔离、KV 事务、分配计数）；ASan/UBSan、禁用 F16C、禁用 AVX2 的聚焦集各 **29/29**，LSan 关闭。ISA build fixture 通过。
- raw：`benchmark-results/operators/attention/20261118T161423Z_0a18f48c_desktop-qhihogq_cpu04-decode/`。包含两轮 prepared A/B、score 原型及模型比较、全部 repetitions、库与测试日志。本地 gitignored，无远端 retention。
- 结论：**Accepted（本机已验证的 Decode GQA/KV 两遍路径）**。保留兼容阈值及 fallback；score tile 未达到生产提升门禁。下一段独立处理 Prefill query/key blocking。

## CPU-04 第三段：Prefill 双 query 行

- 基线为 `0a18f48c` + CPU-04 第二段工作树的 Release 库，与上段保存的最终库一致。候选在同一 AVX2 descriptor 内并行处理同一 head 的相邻 query 行，第一行只走公共 K/V 前缀，第二行单独处理多出的对角 token。首轮从 2 行启用；最终库保守设为 32 行。库、源码和 ISA 编译命令分别留存。
- Prepared A/B：guest CPU 2；同一个 `aethermind_benchmark --benchmark_filter=^BenchmarkAttention/... --benchmark_min_time=1x --benchmark_repetitions=2` 交替链接两份库。逐行、逐 head 的 analytic guard 在计时前验证 causal 输出。两组 A/A（四进程），再四组 AB/BA（八进程）。下表为最终库，32 Q / 8 KV heads，head_dim 128，单位 ms，先取进程内 CPU 时间中位数，再取四进程中位数。

| Prepared Prefill | 32 token | 128 token | 512 token |
|---|---:|---:|---:|
| F32 | 1.660 → 1.264 | 25.363 → 19.782 | 399.952 → 318.880 |
| A32 / KV FP16 | 2.235 → 1.465 | 33.294 → 24.191 | 557.428 → 373.588 |
| A32 / KV BF16 | 2.224 → 1.514 | 34.276 → 22.925 | 535.629 → 363.738 |
| BF16 A16 | 3.826 → 3.010 | 40.632 → 30.353 | 561.958 → 389.677 |

  31-token Prefill 与 128-context 单 token Decode 对照的进程区间重叠。129-token MHA / head_dim 65（奇数行与 head tail）四种精度进程区间分离。另在 guest CPU 4 用首轮候选做两对 AB/BA 长形状诊断：完整 2048/4096 Prefill 用 4 Q / 2 KV heads，F32 观察降幅约 23%/28%，BF16 A16 约 31%/34%；64 行、4096 context 的 wide 形状单独覆盖非零 `query_begin`。长诊断不是 4096-token 完整模型性能结论。未捕获 PMU，不推断实际 DRAM 流量。

- 生产模型：沿用 1-layer 合成 Llama GQA（4 Q / 2 KV heads，head_dim 128）。通过 `tools/run_model_benchmark.py` 在 guest CPU 1 运行真实 ExecutionPlan，使用 `--max-new-tokens 1` 单独测公开首 token 请求。最终库 O2/packed 的 64/512-token prompt 共 32 对交错进程报告，每进程 1 warmup + 3 repetitions。2047-token 另做 F32、BF16 A16 各两对，每进程 0 warmup + 2 repetitions；O1/plain 四精度做短请求轨迹复验。所有比较通过相同 token、轨迹与 KV 水位检查。

| O2 模型路径 | 512-token 内部首 token 请求（ms） | 512-token 公开 Generate(1)（ms） |
|---|---:|---:|
| F32 | 85.165 → 74.159 | 87.661 → 75.269 |
| A32 / KV FP16 | 110.293 → 84.903 | 109.370 → 86.616 |
| A32 / KV BF16 | 107.096 → 82.081 | 107.832 → 82.434 |
| BF16 A16 | 169.370 → 147.367 | 167.719 → 145.721 |

  512-token F32 的进程区间重叠，其余三组分离。2047-token 首 token 请求 F32 是 950.152 → 806.951 ms，BF16 A16 是 1509.433 → 1191.343 ms；样本限于两对独立进程。初轮最终库矩阵的 64-token F32 曾出现较大变慢中位数，进程区间重叠。待其他任务结束后，对 F32/BF16 A16 分别补采四进程 A/A 和四对 AB/BA（2 warmups + 11 repetitions），首 token 请求中位数变化均约 −0.9%，早期变慢未复现，短模型组不作性能结论。未重跑冻结的模型数值校准 bundle；合成模型的 token 一致性不等于代表性 checkpoint 的质量验收。

- 正确性：Release 聚焦集 **84/84**，含 31/32 行门槛、不同 Q/output 行 stride、长 KV 的有限值逐位对拍、MHA/odd tail、遮蔽的 NaN V、KV 事务和 malloc-family 计数。ASan/UBSan、禁用 F16C、禁用 AVX2 的聚焦集各 **30/30**；LSan 关闭，ISA build fixture 通过。既有 Decode 用同一配对代码的无对角尾部实例，无新增 planner workspace。
- Raw：`benchmark-results/operators/attention/20261118T163806Z_0a18f48c_desktop-qhihogq_cpu04-prefill/`，包含两轮 prepared、长形状诊断、模型报告与短请求独立复测、编译及测试日志；本地 gitignored，无远端 retention。
- 结论：**Accepted（本机已验证的 Prefill 双行路径）**。32 行及以上的兼容 Prefill 启用；更大分块、score strip 与 online softmax 由长 context profile 决定，保持独立验收。

## Flash-Decoding 单线程实验

- 对照为当前两遍 AVX2 路径，候选为 `ONLINE`（单片）和 `SPLIT`（串行计算并合并多个片）。源码为 `b4740e986d95` 加本次补丁，GCC 14.2、Release、AVX2/FMA，固定 WSL2 guest CPU 2，kernel `6.18.58.1-microsoft-standard-WSL2`。SmolLM2-135M revision `93efa2f097d58c2a74874c7e644dbc9b0cee75a2`，O2/packed，BF16 源权重转换为 FP32，FP32 activation 与 KV。每个 prompt 的第 `i` 个 token 为 `2+i%997`，`Generate(9)` 固定产生一枚 Prefill token 和八次 Decode 输出。
- `CPUFlashDecoding*.*:CPUKernelAttention*.*:CPUAttentionOnline*.*:KVCacheUpdateKernel.*:KVCacheUpdateKV16Transaction.*` 覆盖标量归约、AVX2 对拍、因果边界、padding、非有限值、事务和分配。在三份构建中各通过 77 项。GCC `-fstack-usage` 显示双 head 分片的主函数栈帧为 5,568 B，调用的片内函数另有 864 B，均为有界栈空间。
- 模型数值诊断在真实计划内捕获每步的 49,152 个 logits。比例使用逐分量绝对误差除以 `2e-5 + 2e-4 * abs(ref)`，每组比较 393,216 个分量。两种候选的逐步输入、Argmax token、公开 Generate 轨迹、提交水位均与基线一致。每种候选在每个长度各命中 480 次 Attention（内部计划与公开 Generate 各 240 次），无回放，所有步的 allocator requests 均为零。

| Prompt tokens | ONLINE 最大预算占用 | SPLIT 最大预算占用 | 超预算分量 |
|---:|---:|---:|---:|
| 16 | 0% | 0% | 0 |
| 512 | 33.8% | 33.8% | 0 |
| 2048 | 83.1% | 82.2% | 0 |

- 基线 profile 只在内部 Decode `Execute` 期间采样。2048-token prompt 的 118 个 PC 样本中，26 个落在两遍 Attention 计算函数内，14 个映射到第二遍的 QK 计算调用点。512-token prompt 对应 112、6、1 个样本。由此估计第二遍 QK 占 2048-token Decode 的约 12% CPU 采样，样本量仅供诊断。
- 单层 Decode 算子以同一个已注册 descriptor 准备并校验绑定，再分别直接计时两遍、单片和多片的计算入口。每个形状一对独立进程 A/A，每个候选各一对 A→B 和 B→A，每进程五个 repetitions，先取进程内墙钟中位数。下表取各自 A/B 进程中位数的中位数，A/A 差值以较小值为分母。输入是两种交替 score，首块含全局最大值。

| 可见 keys | 两遍（µs） | ONLINE（µs） | SPLIT（µs） | 两遍 A/A 差值 | ONLINE 配对降幅 | SPLIT 配对降幅 |
|---:|---:|---:|---:|---:|---:|---:|
| 16 | 5.86 | 3.64 | 3.79 | 1.3% | 37.3% / 38.2% | 36.2% / 37.1% |
| 513 | 185.70 | 107.58 | 112.67 | 2.5% | 41.4% / 42.8% | 38.0% / 41.8% |
| 2049 | 758.50 | 439.66 | 454.62 | 0.3% | 41.7% / 45.2% | 39.6% / 40.4% |
| 4096，轮转 4 组 KV | 1803.59 | 1136.29 | 1169.93 | 4.9% | 38.6% / 36.1% | 36.2% / 34.0% |

- 模型两遍基线由 `tools/run_model_benchmark.py` 运行并验收。每个 prompt 以两个独立进程跑 A/A，每进程 0 个完整请求预热、1 次记录。Decode 取进程内八步 `Executor::Execute` 的墙钟中位数，按 `kv_after` 保留每一步的可见长度。公开 `Generate(9)` 计入整个请求，不含模型准备。

| Prompt tokens | 两个进程的 Decode（ms/token） | Decode A/A 差值 | 两个进程的 Generate(9)（s） |
|---:|---:|---:|---:|
| 16 | 28.10 / 27.81 | 1.0% | 0.321 / 0.315 |
| 512 | 35.39 / 33.11 | 6.9% | 3.673 / 3.787 |
| 2048 | 52.71 / 52.48 | 0.4% | 34.441 / 33.648 |

- Raw：`benchmark-results/operators/attention/20261201T151240Z_b4740e98_desktop-qhihogq_flash-decoding/`，包括构建与测试命令、二进制和模型 SHA-256、测量脚本、原始 logits、选路与模型报告、PC 采样及汇总。
- 结论：**Accepted（单线程模型数值与算子级性能实验）**。局部计算缩短，但候选仍需真实模型配对计时和更广的数值校准，构建默认 `OFF`。

## Flash-Decoding 真实模型单线程 A/B

- 使用上一轮的 SmolLM2-135M 固定 revision、FP32/O2 packed、确定性 token 序列与三个 Release 动态库。计时使用同一 `aethermind_model_benchmark`，GCC 14.2、`-O3 -DNDEBUG`、AVX2/FMA、WSL2 guest CPU 2。两个 Prefill 实验选项均为 `OFF`。各进程均通过 runner 的二进制、模型、源码和机器身份校验。
- 每个 prompt 先以两个 `OFF` 进程测 A/A，再对 `ONLINE` 和 `SPLIT` 各做一对 A→B 与 B→A。每进程 0 次完整请求预热、1 次记录。主指标为每进程八步 Decode `Executor::Execute` 的墙钟中位数。表中的延迟取该候选两组配对进程的中位数。配对降幅为 `(OFF−候选)/OFF`，正值表示延迟缩短。`Generate(9)` 测量完整请求，源码与库的 SHA-256、全部进程和逐步数据均保存在原始产物中。

| Prompt | 候选 | Decode OFF → 候选（ms/token） | Decode 配对降幅 | Decode A/A 差值 | 公开 Generate(9) 配对降幅 |
|---:|:---|---:|---:|---:|---:|
| 16 | ONLINE | 27.54 → 26.39 | 0.7% / 7.6% | 3.7% | −0.5% / −14.3% |
| 16 | SPLIT | 27.46 → 27.10 | 0.7% / 1.9% | 3.7% | 1.5% / 3.0% |
| 512 | ONLINE | 32.58 → 33.19 | −10.9% / 7.2% | 1.8% | −3.7% / −1.0% |
| 512 | SPLIT | 32.54 → 30.06 | 6.6% / 8.5% | 1.8% | 2.4% / −2.7% |
| 2048 | ONLINE | 51.63 → 41.98 | 18.2% / 19.2% | 2.4% | −0.9% / −2.2% |
| 2048 | SPLIT | 51.32 → 40.83 | 18.8% / 22.0% | 2.4% | −0.4% / −0.2% |

- 2048-token 的六个 `OFF` 进程间最大 Decode 差值为 4.1%。四组配对的八步累计 Decode 耗时均下降 17.9%–20.7%，公开 `Generate(9)` 的耗时均略升。同组内部 Prefill 耗时上升 0.3%–1.9%，Prefill 占整请求的大部分时间。
- 512-token 首轮有一个 `SPLIT` 进程的最后一步耗时 87 ms，其余七步为 29–34 ms。保留该样本，再重复整组 A/A 与 A/B。补测的 Decode 中位数降幅为 `ONLINE` 3.1% / 9.4%，`SPLIT` 8.3% / 10.2%。补测 A/A 差值为 3.4%，六个 `OFF` 进程间最大差值为 10.0%。`SPLIT` 四组配对的 Decode 中位数均下降，`ONLINE` 的降幅跨进程不稳定。公开 `Generate(9)` 的配对差值方向不一致。
- 16-token 为核对首轮 `ONLINE` 的 14.3% 公开请求耗时升幅，额外采集一组 A/A 和两组 `ONLINE` 配对。补测的公开 `Generate(9)` 分别慢 1.8%、快 2.5%，首轮升幅未复现。
- 共 46 份独立进程报告。每个 prompt 长度下，各进程的逐步输入、生成序列和 KV 提交轨迹一致，最终水位为 `prompt_len + 8`。原始产物保存在 `benchmark-results/operators/attention/20261201T153229Z_b4740e98_desktop-qhihogq_flash-decoding-model-ab/`，包含采集和分析脚本、报告、逐步延迟、比较结果和校验和。
- **结论**。两种候选在本机 2048-token 单线程 Decode 上均超过同组 `OFF` 进程波动。更短历史的启用范围以及公开 `Generate(9)` 的收益均为 **Needs More Data**。

## AVX2 浮点 helper 隔离与 Decode 相消回归

- 使用 `b4740e986d95` 加工作树补丁。修复前的 Release 库上，三项有限值相消回归和 K/V 同址回归均失败。修复后 Attention、Flash-Decoding 和 KV 事务聚焦集 **81/81** 通过。GCC Debug 的两个 Attention AVX2 对象均未生成此前冲突的浮点 `std::max`、`std::isfinite` 定义。最终共享库中的这两个定义使用 SSE 指令。
- 复用上一节的 SmolLM2-135M、FP32/O2 packed 与 WSL2 guest CPU 2。512 和 2048-token prompt 每个候选各对拍八步 Decode 的 393,216 个 logits，均无超预算分量。逐步输入、生成 token 和 KV 水位一致，Decode 执行区间的 allocator requests 均为零。

| Prompt tokens | ONLINE 最大预算占用 / 回放 | SPLIT 最大预算占用 / 回放 |
|---:|---:|---:|
| 512 | 21.6% / 50.6% | 34.3% / 97.5% |
| 2048 | 64.1% / 57.5% | 75.4% / 98.2% |

- 回放比例按每次诊断的 4,320 个行/head 计算，包含内部执行计划与公开 Generate。GCC `-fstack-usage` 测得 `SPLIT` 双 head 合并函数的有界栈帧为 9,952 B，调用的片内函数另有 864 B。
- 用同一 Release 算子基准测修复前后，每种形状一组独立进程 A/A 和两组反向 A/B，每进程五次 repetitions。2049 个可见 key 的合成输入上，修复后 `ONLINE` 计时中位数由 437.67 增至 466.93 µs，两组上升 8.2% / 5.3%，A/A 差值为 2.7%。`SPLIT` 由 428.34 增至 478.85 µs，两组上升 14.0% / 9.7%，A/A 为 0.7%。默认两遍路径两组变化为 −0.7% / +0.6%。
- **结论**。已识别的正确性回归通过。上一节的真实模型延迟数据对应修复前实现。高回放率下的真实模型延迟为 **Needs More Data**。原始产物见 `benchmark-results/operators/attention/20261201T165546Z_b4740e98_desktop-qhihogq_attention-review-fixes/`。

## FlashAttention Prefill 复用 FP32 AVX2 点积

- A 为 `6512bfbc` 加 `ComputeFlashAttentionScores` 的工作树命名修改。B 在全可见块使用 `DotProductF32Avx2` 为实际条目计算 QK。两侧共用 GCC 14.2 Release 基准程序和 WSL2 guest CPU 2。算子走注册入口 `BenchmarkAttention/F32`，每形状一组 A/A、两组反向 A/B，每进程三次 repetition。表中取各侧配对进程的墙钟中位数，配对差值为 `(B−A)/A`。

| Query 行数 | 可见 keys | head_dim | Q/KV heads | A（ms） | B（ms） | A/A 差值 | 配对差值 |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 64 | 4096 | 128 | 32/8 | 88.77 | 96.64 | 1.4% | +10.3% / +7.5% |
| 129 | 129 | 65 | 8/8 | 0.96 | 1.03 | 0.2% | +8.8% / +5.0% |
| 512 | 512 | 64 | 9/3 | 9.54 | 10.14 | 0.7% | +1.0% / +12.3% |
| 2048 | 2048 | 64 | 9/3 | 129.28 | 138.90 | 3.0% | +1.4% / +14.2% |

- SmolLM2-135M 复用固定 revision、FP32/O2 packed 与确定性 token 序列，模型每个长度一组 A/A、两组反向 A/B，每进程一次 `Generate(1)` 记录。12 份报告均通过身份、首 token 与 KV 水位校验。2048-token 内部 Prefill 的配对变化为 +4.7% / +1.4%，A/A 差值为 10.3%。公开 `Generate(1)` 为 −0.1% / +3.3%，A/A 差值为 8.1%。512-token 公开路径为 +11.2% / +2.3%，A/A 差值为 8.2%。模型延迟为 **Needs More Data**。
- 90 项聚焦测试通过。独立诊断进程对拍 A/B 的首 token logits，使用 `2e-5 + 2e-4 * abs(A)` 逐分量比较。512-token 的 49,152 个分量均在预算内，最大预算占用 11.5%。2048-token 有 4 个分量超出预算，最大预算占用 114.8%，最大绝对差为 `4.01e-5`。两个长度的首 token 均一致。
- **结论**。共享点积省去了 score 阶段的条目补齐，四种算子形状的两组配对均观察到耗时增加，2048-token 模型对照有超预算分量。构建、计时脚本、原始数据和补丁见 `benchmark-results/operators/attention/20261208T162341Z_6512bfbc_desktop-qhihogq_flash-prefill-shared-dot/`。

## FlashAttention Prefill 的 24 × 64 × 64 QK 满块 GEMM 实验

- 在 `6d68a6f4` 上单独测量全可见块的 scaled QK。输入为固定种子的合成 FP32 数据，沿用 SmolLM2-135M 的 8 个 query 行、每组 3 个 Q heads、576 元素 query 行步幅，以及 KV 的 64 元素 token 步幅。A 按 key、条目的次序逐个调用 `DotProductF32Avx2`。B 每个 query tile 打包一次 Q，调用 `RunGemmA32W32Avx2Fma` 的 K-contiguous 6×16 分块路径直接写入 score 缓冲，再应用 scale。B 计入 Q 的打包、GEMM 内部 K 打包以及缩放。两侧都复用同一个输出块缓冲。
- 同一个 Release 程序在 WSL2 guest CPU 2 串行运行。两组 A/A 和四组交错 A/B，每进程五次 repetition，`--benchmark_min_time=0.15s`，预热 0.05 s。表中先取每进程墙钟中位数，再取各侧配对进程的中位数并除以 KV 块数。7 和 31 个 KV 块对应完整 512 和 2048-token Prefill 最后一个完整 query tile 的全可见块数。

| 一个 Q tile 处理的 KV 块数 | 逐点积（µs/块） | GEMM（µs/块） | 配对降幅 | 最大 A/A 差值 |
|---:|---:|---:|---:|---:|
| 1 | 5.486 | 2.175 | 59.3%–61.4% | 1.5% |
| 7 | 5.510 | 2.121 | 60.2%–62.7% | 1.2% |
| 31 | 5.526 | 2.121 | 60.8%–61.9% | 1.1% |

- 两条路径均通过独立 FP64 点积对拍。额外使用非定点随机 FP32 输入覆盖 31 个块，两条路径的最大绝对差分别为 `1.39e-7` 和 `4.16e-7`，全部分量满足 `1e-5 + 1e-4 × abs(ref)`。
- **Accepted（独立 QK 块实验）**。单块已观察到稳定收益。本轮结论覆盖本机合成 QK 块，包含打包和缩放。原始计时、数值对拍、构建命令及校验和见 `benchmark-results/operators/attention/20261208T164946Z_6d68a6f4_desktop-qhihogq_flash-qk-gemm-24x64x64/`。

## FlashAttention Prefill 全可见块 GEMM 的完整路径验证

- A 为 `6d68a6f4` 的现有逐点积路径。B 是仅替换 FlashAttention 翻译单元的实验构建。在默认浮点环境下，B 为 8 个 query 行、每行同组 3 个 heads、`head_dim=64` 的 tile 打包一次 Q，对全可见的 64-key 块调用 FP32 AVX2 GEMM。`scale` 在写出分数后应用，随后执行实际的在线 softmax 和加权 V。两侧使用同一套 Release benchmark 程序、GCC 14.2 与 WSL2 guest CPU 2。
- 算子从 CPU backend 注册入口 `BenchmarkAttention/F32` 调用完整 Attention Prefill。每形状一组 A/A、两组反向 A/B，每进程三次 repetition。真实模型使用固定版本 SmolLM2-135M、FP32/O2 packed 与相同 token 序列，每形状同样一组 A/A 和两组反向 A/B，每进程一次 `Generate(1)` 记录。表中取各侧配对进程的墙钟中位数，正降幅表示延迟下降。

| 路径 | Prompt tokens | A | B | 两组配对降幅 | A/A 差值 |
|:---|---:|---:|---:|---:|---:|
| 注册 Attention | 512 | 9.766 ms | 6.717 ms | 32.4% / 30.0% | 6.6% |
| 注册 Attention | 2048 | 133.013 ms | 80.913 ms | 39.3% / 39.0% | 2.3% |
| 模型内部 Prefill | 512 | 1.932 s | 1.803 s | 7.3% / 6.0% | 6.3% |
| 模型内部 Prefill | 2048 | 10.598 s | 9.344 s | 10.9% / 12.7% | 4.2% |
| 公开 Generate(1) | 512 | 1.960 s | 1.958 s | −2.6% / 2.9% | 21.3% |
| 公开 Generate(1) | 2048 | 11.129 s | 9.697 s | 12.8% / 12.9% | 4.4% |

- 两个构建各通过 90 项 Attention、点积与 KV 事务聚焦测试。12 个真实模型计时进程通过身份校验，首 token 分别为 89 和 56，KV 提交水位等于各自 prompt 长度。2048-token 的两组模型降幅都超过四个 A 样本间的最大差值。512-token 的模型级差异与本组波动的量级相近。
- 独立诊断进程确认每次 Prefill 的 GEMM 命中数为 512-token 的 20,160 块和 2048-token 的 357,120 块，Prefill Execute 的 allocator requests 为零。计时库与插桩库的 logits 逐位一致。按 `2e-5 + 2e-4 × abs(A)` 对拍首 token 的 49,152 个 logits，512-token 全部在预算内，最大预算占用 4.7%。2048-token 有 2 个分量超出预算，最大预算占用 122.5%，最大绝对差为 `4.12e-5`。首 token 和 KV 提交水位一致。
- **结论**。2048-token 的完整 Prefill 与公开 `Generate(1)` 都有可重复的耗时下降。当前 GEMM 候选尚未通过 2048-token 的 logits 预算。补丁、构建命令、原始计时、追踪及数值数据见 `benchmark-results/operators/attention/20261208T171015Z_6d68a6f4_desktop-qhihogq_flash-prefill-gemm-ab/`。

## Flash-Decoding score 阶段改用共享 FP32 AVX2 GEMM

- 决策与范围：把 `AccumulateDecodeSplit` 每个 64-key 块的 QK score 从逐 key 的 `Dot`/`DotPair` 改为一次 `RunGemmA32W32Avx2Fma`（`m = Heads`、`n = count`、`k = head_dim`，K-contiguous RHS，`m ≤ 2` 走行对内核），`scale` 与 max 统计移到 GEMM 之后的一趟；V 累加、最大值重缩放与 split 归约不变。范围为本机 FP32 Flash-Decoding 的 `DecodeOnlineCompute`（`RunFlashDecode<1>`）与 `DecodeSplitCompute`（`RunFlashDecode<kMaxDecodeSplits>`），head_dim 64/65/128，context 16–4096。
- 身份：A 为 `4508192c` 的 `attention_a32_kv32_flash_avx2.cpp`；B 为 `058cb3f6`（`a9f1d47b` 引入该改动，`058cb3f6` 只改文档）。两侧代码差异仅限该 TU 的 score 阶段。Release / GCC 14.2 / AVX2+FMA，同一 benchmark 可执行文件经 `LD_LIBRARY_PATH` 切换两库。库 SHA-256：A `e1b07324838c7fddd7a78c37dbec4e5f2c633a5759cdba66f40ab54f7070d381`，B `f98002a52f548e4f497bae30b9c8f132251e214b288cfb579ec32ebc3ad0cb1d`。
- 命令与边界：`LD_LIBRARY_PATH=<A|B> taskset -c 2 ./build-release/tests/benchmark/aethermind_benchmark --benchmark_filter='Decode(Split|Online)Compute' --benchmark_min_time=0.12s --benchmark_repetitions=3 --benchmark_format=json`。每进程 20 个基准 × 3 repetitions；一组 A/A（两进程）与四组交错 A/B（A→B、B→A 各两组，共八进程）。表中先取每进程 CPU 时间中位数，再取四组 A 进程与四组 B 进程的中位数，配对差值为 `(B−A)/A`，负值表示耗时下降；A/A 列只有一对进程，噪声估计有限。
- 正确性：`CPUFlashDecoding*` 10/10 与 `*Attention*:*FlashDecod*` 137/137 通过（Debug 单元测试，与 `RunAttentionF32Reference` 对拍，含非有限分数与 −inf 前缀传播用例）。
- raw：`benchmark-results/operators/attention/20261210T171108Z_058cb3f6_desktop-qhihogq_decode-qk-gemm-ab/`（JSON、进程日志、计时与分析脚本、两库 SHA-256）。

| 路径 | rows/context/sets/group/head_dim/kv_heads | A（ms） | B（ms） | 四组配对差值 | A/A |
|:---|:---|---:|---:|:---|---:|
| DecodeOnlineCompute | 1/16/1/3/64/3 | 0.0034 | 0.0015 | −55.5% / −57.2% / −52.4% / −55.5% | +0.7% |
| DecodeOnlineCompute | 1/128/1/3/64/3 | 0.0252 | 0.0103 | −57.2% / −61.9% / −58.4% / −58.5% | −0.3% |
| DecodeOnlineCompute | 1/513/1/3/64/3 | 0.0988 | 0.0408 | −58.5% / −59.4% / −57.6% / −60.0% | −3.2% |
| DecodeOnlineCompute | 1/513/1/3/65/3 | 0.1030 | 0.0449 | −57.1% / −54.3% / −56.1% / −53.1% | −0.0% |
| DecodeOnlineCompute | 1/513/1/3/128/3 | 0.1983 | 0.0666 | −66.8% / −65.8% / −68.7% / −65.8% | −1.8% |
| DecodeOnlineCompute | 1/520/1/3/64/3 | 0.0995 | 0.0417 | −56.5% / −58.9% / −57.0% / −60.3% | +0.3% |
| DecodeOnlineCompute | 1/2049/1/3/64/3 | 0.4063 | 0.1738 | −53.4% / −58.0% / −57.2% / −57.4% | +2.0% |
| DecodeOnlineCompute | 1/2056/1/3/64/3 | 0.3980 | 0.1707 | −56.6% / −56.4% / −57.6% / −56.0% | +7.5% |
| DecodeOnlineCompute | 1/4096/1/3/64/3 | 0.8280 | 0.3900 | −46.7% / −55.4% / −52.7% / −52.2% | +2.1% |
| DecodeOnlineCompute | 1/4096/4/3/64/3 | 1.2194 | 0.8571 | −34.3% / −28.1% / −27.6% / −32.1% | +5.5% |
| DecodeSplitCompute | 1/16/1/3/64/3 | 0.0033 | 0.0016 | −53.7% / −52.6% / −53.1% / −53.7% | −0.6% |
| DecodeSplitCompute | 1/128/1/3/64/3 | 0.0246 | 0.0103 | −57.1% / −58.6% / −59.3% / −57.7% | +2.0% |
| DecodeSplitCompute | 1/513/1/3/64/3 | 0.0990 | 0.0421 | −59.5% / −58.6% / −56.6% / −56.5% | +3.3% |
| DecodeSplitCompute | 1/513/1/3/65/3 | 0.1022 | 0.0456 | −54.9% / −54.4% / −54.6% / −56.4% | +1.6% |
| DecodeSplitCompute | 1/513/1/3/128/3 | 0.1958 | 0.0679 | −65.8% / −65.8% / −64.2% / −66.1% | +1.3% |
| DecodeSplitCompute | 1/520/1/3/64/3 | 0.1026 | 0.0425 | −58.8% / −58.3% / −58.1% / −59.0% | +3.0% |
| DecodeSplitCompute | 1/2049/1/3/64/3 | 0.3990 | 0.1760 | −54.8% / −56.0% / −53.6% / −57.7% | −0.3% |
| DecodeSplitCompute | 1/2056/1/3/64/3 | 0.4098 | 0.1863 | −54.3% / −52.8% / −55.9% / −54.6% | +4.7% |
| DecodeSplitCompute | 1/4096/1/3/64/3 | 0.8370 | 0.3989 | −53.1% / −51.8% / −54.0% / −51.9% | −4.1% |
| DecodeSplitCompute | 1/4096/4/3/64/3 | 1.2264 | 0.9040 | −23.9% / −26.8% / −26.8% / −26.5% | +1.8% |

- **结论**。**Accepted（算子路径）**。20 个形状的四组配对全部为负，降幅 23.9%–68.7%，均远超同组 A/A 差值（−4.1% 至 +7.5%）；`1/4096/4`（轮转四份 K/V）收益最小，为 23.9%–34.3%，与访存受限一致。本轮未覆盖真实模型的 Decode 延迟与 logits 预算（本机缺少 SmolLM2-135M 资产），模型级结论为 **Needs More Data**。
