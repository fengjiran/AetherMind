# Attention 基准记录 — desktop-54h5mmi

| 项 | 值 |
|---|---|
| CPU | Intel Core Ultra 9 285H；客体可见 16 logical CPU；AVX2/FMA/F16C |
| OS / kernel | Ubuntu 24.04.1 LTS / 6.6.87.2-microsoft-standard-WSL2 |
| Compiler / build | GCC 14.2.0；build，Release -O3 -DNDEBUG，C++20；sanitizer=none |
| 备注 | WSL2；prefill 样本 CV 偏高（系统噪声），数值为有限样本观测，不推导真实模型加速 |

## P3 KV16 prepared reference kernel baseline（Q=F32，K/V cache F16/BF16，F32 归约）

- commit：`592df0e4`，dirty；含 P3 步骤 1–10 工作树补丁。
- 命令：`./build/tests/benchmark/aethermind_benchmark --benchmark_filter=RegisterKv16 --benchmark_repetitions=3 --benchmark_report_aggregates_only=true`
- 几何：8 Q/KV heads，head_dim 128，visible context 1024；prepared params 一次构建，循环仅 `kernel.fn`（borrowed kv_read binding）；reference TU 禁 FMA contraction。
- 结果（median，n=3）：
  - attention_f16/1（decode）：~24ms（1 query × 1024 context）
  - attention_f16/128（prefill）：~2.0s，CV ~38%
  - attention_bf16/1：24.4ms
  - attention_bf16/128：~2.0s，CV ~37%
- raw：`benchmark-results/operators/kv_cache_update/20261112T081904Z_592df0e4-dirty_desktop-54h5mmi_kv16-baseline/`（与 KVUpdate 同一 run 的 JSON）
- 结论：Accepted（诊断 baseline）。scalar reference，compute-bound，prefill 受 WSL2 噪声影响（高 CV，仅作量级参考）。SIMD widening/F32 归约优化为后续工作，须另有 prepared/production/端到端证据与该机噪声 floor 判定，不以此 microbenchmark 推导模型收益。
## 训练权重 SmolLM2-135M 的长上下文 Prefill 与 Decode 基线

- 工作负载为 HuggingFaceTB/SmolLM2-135M，revision `93efa2f097d58c2a74874c7e644dbc9b0cee75a2`，30 层 GQA，9 Q / 3 KV heads，head_dim 64。BF16 权重在准备期转换为 FP32，activation 和静态 KV 均为 FP32。输入为确定性 token 序列，第 i 个为 `2 + i % 997`（i 从 0 开始）。固定生成 9 个 token，其中 8 次 Decode，不启用 EOS 提前停止。
- commit `292b74db6c317d7b4a90f8ee065be26d1ba8c4fa`，计时时源码干净。沿用文件头 WSL2、Release 和 GCC 环境，所有模型进程固定 guest CPU 2，O2/packed。runner 在启动前读取模型计算哈希。每种长度两个独立 timing 进程，各 1 次预热、1 次记录。另一个 profile 进程运行同一 workload，0 次预热、1 次记录，分别执行内部 plan 与公开 Generate，使用相同的 Release 动态库。
- 表中延迟给出两进程中位数及范围。Prefill 和 Decode 的计时边界是内部 `Executor::Execute`，Decode 先取每次请求内 8 步的中位数。公开 `Generate(9)` 包含请求准备、首 token 和后续 8 步，模型加载和权重准备单独计量。

| Prompt tokens | Prefill execute（s） | Decode execute（ms/token） | Generate(9)（s） |
|---:|---:|---:|---:|
| 512 | 2.73（2.62–2.85） | 29.14（27.51–30.77） | 3.09（2.85–3.34） |
| 2048 | 31.41（29.21–33.61） | 51.65（49.40–53.90） | 30.03（29.63–30.44） |

独立 profile 在每次 Execute 内累计 30 次 `RunAttentionF32Avx2` 的墙钟时长，以该阶段 Execute 总时长为分母。使用进程 CPU 定时器和 SIGPROF 采样，仅在 Prefill Attention 调用期间记录指令地址。依据本次库反汇编，Prefill 第二遍配对点积从 `0x122000` 起，到分数缩放 `0x1222ec` 前，包含对应的 K 读取、乘加与循环控制。分母包含同一 Attention 调用内的全部采样（含 expf）。最后一列是阶段墙钟占比乘以进程 CPU 采样占比的估计。

| Prompt tokens | Attention / Prefill | Attention / Decode | 第二遍 QK / Prefill Attention（命中 / 总样本） | 第二遍 QK / Prefill |
|---:|---:|---:|---:|---:|
| 512 | 40.3% | 20.6% | 29.4%（155 / 527） | ≈ 11.8% |
| 2048 | 75.3% | 51.3% | 41.6%（4780 / 11493） | ≈ 31.3% |

- 正确性检查覆盖两种长度的全部 timing 和 profile 报告。各自的 token 序列在公开和内部路径及跨进程间一致，每步提交水位递增 1，最终为 prompt 长度 + 8。
- Raw 保存在 `benchmark-results/operators/attention/20261130T020002Z_292b74db_desktop-54h5mmi_long-context/`（本地 gitignored）。`run.py`、`measure.sh`、各报告的 `invocation.json` 记录完整命令，`probe.cpp`、`f32.asm`、`profile-*.csv` 和 `analyze.py` 可复核采样与归因。库 SHA-256 为 `79c3c7644c25ed42a5a84d6bed4f4aceee30576c68a7d7b41a7cee80df7c2e8b`。
- **结论**：在本机 2048-token FP32 Prefill 上，第二遍 QK 的占比足以支持对分块 online softmax 做原型 A/B。实际净收益仍需在相同请求下验证，包括重缩放成本和数值差异。采样无法拆分计算与内存等待；此记录的性能结论限于本机、此模型和精度。

## SmolLM2 首 token 与同形状 Attention 基线

本组测量为 FlashAttention Prefill 候选建立 A/A 对照。环境沿用文件头，所有计时进程串行运行，固定在 WSL2 guest CPU 2。基线为 `109f7105` 加 F32 benchmark 形状补丁，实测 `libAetherMind.so` 的 SHA-256 与上一节相同。以下均为四个独立进程的中位数，括号内为进程中位数的范围。按运行顺序将第 1、2 次与第 3、4 次分成两对。A/A 差值取两次延迟之差的绝对值除以较小值；全组最大差值覆盖全部六种配对。

### 模型层

使用上一节同一 checkpoint revision 和输入公式，运行 `tools/run_model_benchmark.py`，参数为 `--preset o2-packed --weights convert-fp32 --activation-dtype f32 --kv-dtype f32 --max-new-tokens 1 --mode timing --warmup 1 --repetitions 1`。每个长度运行四个进程。每个记录样本先运行内部执行计划，再单独计时公开的 `InferenceSession::Generate` 调用；模型加载、权重转换、Compile 和 Prepare 单独计量。

| Prompt tokens | 公开 Generate(1)（s） | 内部 Prefill execute（s） | Generate 两对 A/A 差值 | Generate 全组最大差值 |
|---:|---:|---:|---:|---:|
| 512 | 2.63（2.60–2.90） | 2.55（2.49–2.77） | 9.0% / 0.3% | 11.6% |
| 2048 | 29.47（26.88–30.32） | 29.17（26.91–30.28） | 4.9% / 11.7% | 12.8% |

八份模型报告均通过仓库 verifier，同长度的四份报告通过 `--noise-floor` 身份校验。两个长度下，公开与内部路径分别生成首 token 89 和 56，与前次 Generate(9) 的首 token 一致。每份报告均记录 0 步 Decode，最终 KV 提交水位等于 prompt 长度。

### 算子层

使用同模型的 9 Q heads、3 KV heads、head_dim 64 和连续 FP32 数据。每个形状复用一组 KV，query 从位置 0 开始。通过 CPU backend 实际 prepare 和绑定，三个形状均选中 `cpu::attention_f32_kv32_avx2`；按现有 driver，16 行走逐行分支，512 和 2048 行走双行两遍分支。每个进程先用两种交替 logit 的解析结果校验每一行、每个输出分量，再计时单层 kernel 调用。取 Google Benchmark JSON 的墙钟 `real_time`，每个进程先取三次 repetition 的中位数。

| Prefill 行数 | 单层 Attention（ms） | 两对 A/A 差值 | 全组最大差值 |
|---:|---:|---:|---:|
| 16 | 0.0436（0.0432–0.0470） | 0.4% / 7.3% | 8.8% |
| 512 | 36.9（36.4–50.9） | 0.2% / 36.4% | 40.1% |
| 2048 | 617.1（597.7–628.1） | 2.8% / 4.3% | 5.1% |

```bash
taskset -c 2 build/tests/benchmark/aethermind_benchmark \
  --benchmark_filter='^BenchmarkAttention/F32/(16/16|512/512|2048/2048)/1/3/64/3$' \
  --benchmark_min_warmup_time=0.05 --benchmark_min_time=0.1s --benchmark_repetitions=3
```

**Accepted（现有路径基线）。** 后续候选以 2048-token 公开 Generate(1) 为主指标，交错重测 A/B 并同时复测 A/A。本组四个模型进程的最大相对差值为 12.8%；这是本次观测范围。512 行算子的四个进程中有一个中位数达 50.9 ms，保留全部样本，小幅差异需要更多配对。

原始记录位于 `benchmark-results/operators/attention/20261201T014832Z_109f7105_desktop-54h5mmi_prefill-aa/`（本地 gitignored）。`measure.py` 包含完整命令；`source.patch` 和 `sha256.txt` 标识源码与二进制；模型报告、算子 JSON、`model-noise-*.json` 和 `result.json` 保留每次运行与汇总数据。

## 单行 FP32 online softmax 数值校准

- 基于 `109f7105` 的测试目标补丁，Release / GCC 配置同文件头。被测原型为 64 维、64-key 块的单行 FP32 计算；对照调用库内的 `RunAttentionF32Reference`。测试作用域启用最近偶数舍入和渐进下溢，原型编译参数包含 `-fno-fast-math -ffp-contract=off`。
- 在现有 `build` 构建 `aethermind_unit_tests`，运行 `--gtest_filter='CPUAttentionOnlineSoftmax.*:CPUKernelAttention.*:CPUKernelAttentionSimd.*'`。10 个原型用例及 16 个既有 reference/SIMD 回归均通过。
- 固定种子 17、83、219，各覆盖 1、63、64、65、127、128、129、512、2048 个可见 key。Q 和 V 在 [-1,1] 内，K 的第一个分量按块抬升。27 行均通过分块计算完成。1728 个分量的最大绝对误差为 `5.96046448e-8`，每分量绝对误差除以自身预算的最大值为 `0.003909`。
- 初版仅按单个 V 的量级保护有限相消。2048-key 正负前缀回归的 reference 输出约为 `2.26723e-7`，初版输出为 `-1.96432e-5`，超出绝对门槛。增加对重缩放行的部分和量级检查后，该行按原顺序重算并通过同一门槛。
- **Accepted（标量数值原型）。** 这次验证覆盖上述校准数据和特殊值用例。AVX2 的输出、真实模型的回放率和端到端延迟留待对应候选验证。
- 原始记录位于 `benchmark-results/operators/attention/20261201T020655Z_109f7105_desktop-54h5mmi_scalar-contract/`，内含初版反例日志、最终源码补丁、编译命令及带误差指标的 GTest XML。

## 双行 AVX2 online Prefill 微内核

- 注：本节记录的是重写前的双行 pair 微内核（历史证据）。当前实现已改为（行 × GQA head）条目 tile，见下节初测；本节的数据与结论仅对应旧实现。
- 比较同一 Release 库内的现有 FP32 AVX2 计算入口 A 和 2 × 64 online 候选入口 B。源码为 `109f7105` 加 raw 中的工作树补丁，GCC 14.2、AVX2/FMA 可用，ISA 编译单元关闭 fast-math、FMA contraction 和 LTO。生产 descriptor 仍指向 A。两侧均经同一 descriptor 准备、绑定并验证合法调用，再直接计时计算函数。
- 单进程固定 guest CPU 2，9 Q / 3 KV heads、dim64，完整 causal Prefill，复用同组 KV。合成输入使用交替的两种 logits，各行先经过解析校验；长行的首块已含全局最大值。16 行时 A 走逐行两遍，512 和 2048 行时走双行两遍。含重缩放和回放的模型负载需单独测量。
- 独立进程顺序为 A/A、A→B、B→A。每进程每个形状 3 次 repetition，先取墙钟中位数；表中 A、B 各汇总两个对照进程，配对降幅按 `(A-B)/A` 算，A/A 差值以较小值为分母。

| Prefill 行数 | A（ms） | B（ms） | 两对延迟降幅 | A/A 差值 |
|---:|---:|---:|---:|---:|
| 16 | 0.0453 | 0.0389 | 14.0% / 14.4% | 3.8% |
| 512 | 37.52 | 26.79 | 22.6% / 34.3% | 1.1% |
| 2048 | 631.95 | 413.75 | 35.9% / 33.1% | 0.9% |

- 正确性覆盖块边界、单行 NaN/溢出回放、相消、对角 V 隔离、奇数行和 padded GQA。5 个新用例与已有 Attention 聚焦测试共 45 项通过。Linux malloc interposer 在三行 GQA 调用中记录零堆分配。双行 score 与分子数组共 1024 B，GCC `-fstack-usage` 给出的双行函数自身栈帧为 2184 B（dynamic,bounded），被调函数另计。
- **Accepted（直接调用的微内核候选）。** 本次结果支持进入真实执行计划 A/B，公开 `Generate(1)` 的延迟和训练权重下的回放率仍待验证。
- 原始目录为 `benchmark-results/operators/attention/20261201T063700Z_109f7105_desktop-54h5mmi_online-avx2/`。其中 `measure.py` 记录完整命令，JSON 保留全部 repetitions；另附源码补丁、编译与栈记录、二进制校验和及 GTest XML。

## Tile 化 FlashAttention Prefill 初测

- 范围：重写后的（行 × GQA head）条目 tile 内核对 `FlashPrefillCompute`，对照两遍基线 `TwoPassCompute`。同机 Release、GCC 14.2、AVX2/FMA/F16C；Google Benchmark 进程内 `median` 聚合，未固定 CPU affinity、未做独立进程 A/A 配对，属初测数据；模型级门禁与 G=3（9 Q / 3 KV heads）形状待补。
- 形状为 3 Q / 3 KV heads（GQA 分组 G=1）、head_dim 64、完整 causal Prefill，复用同组 KV。
- 命令：`./build/tests/benchmark/aethermind_benchmark --benchmark_filter='(FlashPrefillCompute|TwoPassCompute)/' --benchmark_min_time=0.3s --benchmark_report_aggregates_only=true`。

| Prefill 行数 | 两遍基线（ms） | Tile Flash（ms） | repetitions |
|---:|---:|---:|---:|
| 16 | 0.046 | 0.033 | 3 |
| 512 | 39.6 | 24.0 | 5（首轮 38.7 / 23.3，3 次） |
| 2048 | 635 | 372 | 3 |

- 正确性：`CPUKernelAttention*:CPUAttentionFlashPrefill*:CPUFlashDecoding*` 64 项通过；新增 tile 行边界（8/9/16/17 行）、对角块跨界、GQA（9/3 heads）与 head_dim 65 标量尾用例，malloc interposer 断言零堆分配。
- **Preliminary（初测）。** 结论仅覆盖直接入口延迟；配对 A/B、模型 logits 预算与长上下文 profile 仍待按 [算子开发与优化工作流](../../../guides/operator-development-workflow.md) 补齐。

## Score 归约改 lane 向量累加后复测

- 变更：满块 QK 点积由逐 lane 升序串行加改为 8 条目分组、每条目 lane 向量累加 + 每 key 一次水平归约；放弃与两遍 `Dot` 的逐位对齐，改为冻结容差预算验收。该轮 replay 与对角块仍走原升序 `Dot`（下一节删除 replay）。
- 范围与命令同上节；同机 Release、GCC 14.2、AVX2/FMA/F16C，Google Benchmark 进程内 `median` 聚合，5 repetitions。

| Prefill 行数 | 两遍基线（ms） | Tile Flash（ms） | 上节 Tile Flash（ms） |
|---:|---:|---:|---:|
| 16 | 0.045 | 0.032 | 0.033 |
| 512 | 38.5 | 13.1 | 24.0 |
| 2048 | 613 | 173 | 372 |

- 复跑确认（5 repetitions）：512 为 12.3 ms、2048 为 175 ms；同轮两遍基线波动到 45.5 / 656 ms（cv 13.8% / 15.3%），未固定 CPU affinity，绝对值以配对进程比较为准。

- 正确性：全部 Attention 相关单测 132 项通过；Flash 聚焦 23 项覆盖 GQA、tile 行边界、标量尾、特殊值分类与零分配。
- **Preliminary（复测）。** 仅覆盖直接入口延迟；模型 logits 预算、回放频率与独立进程配对 A/B 仍待补齐。

## 删除在线回放后复测

- 变更：FlashAttention Prefill 在线路径删除逐行 replay（`peak`/`rescaled`/`replay` 状态、非有限检测与两遍重算）；非有限 score/V 按主流语义传播，有限输出仍按冻结预算对两遍 reference 验收。对角块与 Decode 路径不受影响。
- 范围与命令同上节；同机 Release、GCC 14.2、AVX2/FMA/F16C，`median`，两次独立运行（5 与 7 repetitions）。

| Prefill 行数 | 两遍基线（ms） | 无回放 Tile Flash（ms） | 上轮带回放（ms） |
|---:|---:|---:|---:|
| 16 | 0.050 | 0.028 | 0.032 |
| 512 | 41.5 | 11.0–11.7 | 12.3–13.1 |
| 2048 | 654 | 159–175 | 173–175 |

- 正确性：全部 Attention 相关单测 129 项通过；Flash 聚焦 20 项覆盖 GQA、tile 行边界、标量尾、非有限传播分类与零分配。删除 3 项回放专用用例（相消恢复、参照顺序对拍）。
- 追加（score FMA）：`ComputeFlashPrefillScoreColumn` 的 chunk 累加改为 `fmadd`，V 累加与对角/两遍路径不变；传播合同允许单一舍入与中间溢出的吸收。同轮对照（7 repetitions）：16 行 0.028→0.028、512 行 12.3→11.2、2048 行 161→148 ms；首次 5-repetition 复跑为 12.2/158 ms，与 cv≈3% 的噪声量级一致。
- **Preliminary（复测）。** 未固定 CPU affinity；16/512 行约 8%–13% 提升，2048 行收益落在噪声内。模型 logits 预算与生成轨迹的重新验收仍是 O3/O4 剩余项。

## softmax 更新向量化尝试（已回退）

- 尝试：`UpdateOnlineSoftmax` 的块内 max 扫描与指数和改为 8 宽向量化，`expf` 保持标量。
- 同轮 A/B（9–11 repetitions）：16 行 0.028→0.029、512 行 10.9→10.9–11.6、2048 行 145→147–154 ms；回退后复测 0.028 / 10.6 / 142 ms。无可测收益：`expf` 主导该阶段，标量比较与加法链已被其延迟掩盖，向量化权重循环还引入了 delta/weight 的栈往返。
- 附带影响：指数和结合序变化会让两处位级对拍用例需要放宽为容差；收益为零时不保留这一合同代价。
- **Rejected。** 保留标量 `UpdateOnlineSoftmax`。若未来引入经独立数值验收的近似向量 `exp`，再与向量化归约一并评估。（后续：向量近似 exp 接入后已重测并采纳，见下节。）

## softmax 更新向量化（approx exp 之后）

- 决策与范围：向量近似 exp 已接入 FlashAttention Prefill 后，重新评估 `UpdateOnlineSoftmaxState` 的块内 max 扫描与指数和向量化（key 轴 8 lane；max 用 `_CMP_GT_OQ` + blend 保持标量 `>` 的 NaN 忽略语义，指数和 lane 累加后每块一次水平归约）。范围为本机 FP32 FlashAttention Prefill（`seq_len >= 32`、`head_dim >= 8`、Q/output 列连续）。
- 身份：基线库 SHA-256 `bd8c4e1743a828713757c3aeb7955d9ee596c97f2c8f45ecb8bdd3bf3a3d9bff`（与当前提交的标量实现逐字节一致），候选库 SHA-256 `b3842d27db23e5678217cd5953962ec67123a7a4879c2c63268ec5a40940fd2c`。均为 Release / GCC 14.2 / AVX2+FMA；同一 benchmark 可执行文件经 `LD_LIBRARY_PATH` 隔离两库，计时进程固定 guest CPU 2（`taskset -c 2`）。
- 命令与边界：`--benchmark_filter='.*/FlashPrefillCompute/.*' --benchmark_min_time=1.0s --benchmark_repetitions=5`，5 对交错独立进程（A→B、B→A、A→B、B→A、A→B）。
- 结果（配对降幅，负值为候选更快）：
  - 16 行：A 0.025–0.027 ms，B 0.025–0.027 ms，无变化。
  - 512 行：A 中位 8.39 ms（7.90–9.55），B 中位 7.25 ms（7.09–7.67）；5 对配对降幅 −7.8%、−19.7%、−9.3%、−21.2%、−14.1%，中位 −14.1%。
  - 2048 行：A 中位 105 ms（101–109），B 中位 91.1 ms（89.5–95.7）；5 对配对降幅 −14.8%、−8.0%、−16.4%、−10.7%、−12.9%，中位 −12.9%。
- 正确性：`*Attention*` **127/127** 通过，测试文件零改动；指数和结合序变化落在向量 exp 接入时已放宽的冻结预算内，`test_cpu_attention_simd.cpp` 的 flash 路径预算比较与 padding 逐字节检查均保留。
- **Accepted（本机 FP32 FlashAttention Prefill）。** 前一条「已回退」结论仅适用于精确 `expf` 时代；向量 exp 接入后该阶段成本结构改变，5 对方向全部一致。结论限于本机、本精度与已测形状，未做模型级 logits 轨迹对照。

## 真实 Prefill 分派与模型数值边界

- 范围：同一 SmolLM2-135M、FP32/O2/packed 工作负载，比较默认两遍 A 与 `AETHERMIND_EXPERIMENTAL_ONLINE_PREFILL=ON` 的严格分派 B。B 在后续块抬高最大值时回放受影响行；直接微内核的 `OnlineCompute` 仍代表允许重缩放的旧候选，不用其延迟代替 B。
- 注：本条记录中的 `OnlineCompute` 基准标签与 `AETHERMIND_EXPERIMENTAL_ONLINE_PREFILL` 开关均为当时名称；当前基准标签为 `FlashPrefillCompute`，FlashAttention Prefill 已默认启用。
- 身份：源码为 `109f7105` 加工作树补丁。本机重新构建的 A/B 动态库 SHA-256 分别为 `729b3d5fdb4f8e8ff5761b17e2d69d9ed16519604eccce3dbb9d879cb1a2f9d7` 与 `07a76a0afae4676e46d8f9a65282344207ef74e9a26fc4ef2cfad0541092ece9`，与数值验证构建逐字节一致。构建均为 Release、GCC 14.2、AVX2/FMA，计时进程固定 guest CPU 2。
- 正确性：A/B 构建各运行 `CPUAttentionOnline*.*:CPUKernelAttention*.*:KVCacheUpdateKernel.*:KVCacheUpdateKV16Transaction.*`，均 **69/69** 通过。真实 prepared 路径的 31/32/33 行边界表明 B 从 32 行命中；Decode 仍走原路径。
- 模型数值：512 和 2048-token 各生成 9 个 token，公开 `Generate` 与内部计划一致。B 的 18 份 logits（每次 Prefill 及 8 次 Decode）与 A 逐分量、逐位一致，`changed=0`、预算违例 `0`、argmax 差异 `0`；公开与内部输入也逐位一致。最终 KV 水位为 `prompt+8`，每次 Decode 提交递增 1。
- 回放：512-token 为 `57315 / 138240 = 41.5%`，2048-token 为 `311852 / 552960 = 56.4%`（按 Prefill 的 query-row/head 计数，Decode 不计）。旧的重缩放候选虽只回放 0.8% / 2.3%，但 512/2048-token 首步 logits 分别有 12 / 28379 个分量超出预算，故不满足模型数值门禁。
- 资源：两种长度的 B 在 Prefill Execute 与 8 次 Decode Execute 中均为零 allocator requests；无新增 planner workspace。
- raw：`benchmark-results/operators/attention/20261201T064735Z_109f7105_desktop-54h5mmi_online-plan/`（profile、logits、allocations、`analyze.py`）与 `benchmark-results/operators/attention/20261201T070400Z_109f7105_desktop-54h5mmi_online-e2e/`（重建身份、聚焦测试、计时）。前者 `boundary-results.json` 的 SHA-256 为 `d9dc41dd95213348bead4963d3dcafb87ca7b5be5465ec556868918bcefc22fb`。
- **结论：Accepted（真实执行计划与模型数值候选）。** 仅覆盖本机、FP32、head_dim 64 的已测形状；端到端性能另见下节，不据此启用生产默认。

### 真实 Prefill 端到端 A/B 验收

- 方法：A 为默认两遍构建，B 为严格回放分派构建。每个长度按 `aa1, aa2, a1, b1, b2, a2` 运行 6 个独立进程，形成一组 A/A 和两组顺序相反的 A/B；每个进程固定 guest CPU 2，1 次预热、1 次记录，公开 `Generate(1)` 与内部 Prefill 分开计量。12 个进程均通过 runner 的源码、模型、二进制、动态库与机器身份校验，生成 token 分别为 512-token 的 `89` 和 2048-token 的 `56`。
- 汇总保留全部样本；A、B 各取 4 个进程中位数。配对降幅为 `(A-B)/A`，负值表示 B 更慢；A/A 差值以较小值为分母。

| Prompt | 指标 | A 中位数 | B 中位数 | B 相对 A | 两组配对降幅 | A/A 差值 |
|---:|---|---:|---:|---:|---:|---:|
| 512 | Generate(1) | 3.094 s | 3.127 s | +1.0% | -8.2% / +5.8% | 2.5% |
| 512 | 内部 Prefill | 3.007 s | 3.357 s | +11.6% | -9.0% / -14.4% | 41.1% |
| 2048 | Generate(1) | 32.606 s | 40.748 s | +25.0% | -24.8% / -25.1% | 20.7% |
| 2048 | 内部 Prefill | 30.693 s | 40.219 s | +31.8% | -25.9% / -21.9% | 1.4% |

- 2048-token 的 A 范围为 Generate 28.898–34.885 s、Prefill 28.845–32.805 s；B 分别为 40.654–40.842 s、39.993–40.446 s，两组 B 均落在全部 A 样本之外。公开 Generate 的 A/A 噪声仍高（20.7%），但内部 Prefill 的 A/A 仅 1.4%，且两组 A/B 方向一致，故主指标没有达到收益门禁。512-token 的公开 Generate 配对方向不一致，保留为噪声范围内的回归检查；其内部 Prefill 两组均回退。
- 结论与微内核收益不一致的原因是当前 B 的策略：为保持模型数值合同，2048-token 有 56.4% 的 Prefill row/head 在最大值升高时回放，无法获得完整 score 缓存避免第二次 QK 的收益，同时增加 score 写入、状态检查与回放成本。
- raw：`benchmark-results/operators/attention/20261201T070400Z_109f7105_desktop-54h5mmi_online-e2e/`。`timing.py` 记录交错顺序，`timing-results.json` 与 `summary.json` 保存全部样本和配对差，`sha256.txt` 标识产物。
- **Rejected（当前严格回放策略的生产启用）。** 默认继续使用两遍内核，实验开关保持 OFF。C（双行完整 score 缓存）尚未实现；后续应先验证 C 能否在保留全局最大值与 token 归约顺序的同时消除回放，再决定是否进入块宽或扩展形状实验。

## 双行完整 score 缓存 C

- 实现：`AETHERMIND_EXPERIMENTAL_CACHED_PREFILL=ON` 为 FP32、head_dim 64、至少 32 行的 Prefill 选择 C。每个相邻两行组合在第一遍保存完整可见 score 与全局最大值，第二遍按原 token 顺序从缓存计算 `expf`、denominator 与 weighted-V；不改变 QK 维度累加、V 累加或最终除法顺序。固定容量为 2048 keys，两行 score 共 16 KiB；超出容量或出现非有限 score 时回退既有两遍实现，奇数末行与 Decode 也保持原路径。
- 构建与正确性：源码为 `109f7105` 加当前工作树补丁，Release / GCC 14.2 / AVX2/FMA。A（两个实验开关均 OFF）与 C（仅 cached ON）各运行 `CPUAttentionOnline*.*:CPUKernelAttention*.*:KVCacheUpdateKernel.*:KVCacheUpdateKV16Transaction.*`，均 **73/73** 通过。新增用例覆盖跨块最大值增长、63/64/65 边界、2047/2048/2049 capacity、NaN/Inf 分类、odd tail、padded GQA 和零堆分配；有限路径与两遍 AVX2 逐分量相等。
- 资源：GCC `-fstack-usage` 给出 C 两行函数自身栈帧 **17192 B**，paired driver 另 **160 B**，均 `dynamic,bounded`；无 heap/workspace 分配。score 数组为 `2 × 2048 × 4 = 16384 B`。
- 真实模型：512 和 2048-token 各生成 9 token，C 的 18 份 logits 与 A 逐位一致，公开与内部 token 轨迹一致，最终水位为 `prompt+8`，8 次 Decode 提交每次递增 1。Prefill 与 Decode Execute 的 allocator requests 均为 0。插桩确认 31 行走 A、32/33 行走 C；512/2048 的 Prefill 均为 30 次 C 命中、0 次回退，Decode 均为 30 次原两遍调用。
- 直接算子对照：同一 descriptor 准备后直接调用计算入口，A/A 一对、A→B/B→A 两对，每进程每形状 3 次 repetition，固定 guest CPU 2。表中为各进程中位数再取中位数。

| 行数 | A（ms） | C（ms） | 两组配对降幅 |
|---:|---:|---:|---:|
| 16 | 0.0492 | 0.0261 | 47.6% / 46.6% |
| 512 | 41.04 | 25.40 | 34.5% / 40.9% |
| 2048 | 661.51 | 378.99 | 44.8% / 41.6% |

- raw：`benchmark-results/operators/attention/20261201T072900Z_109f7105_desktop-54h5mmi_cached-e2e/`。`operator-results.json`、`boundary-results.json`、profile/logits/allocations 与构建测试日志均保留；端到端计时见下节。

### C 端到端 A/B 验收

- 身份：A 动态库 SHA-256 为 `a579c3676db2a32aaf8a2202b4a4d9c843a12612f2c0b60641e0cb93d2b0bcef`，C 为 `24f3b55639657fd7d5561f58e30592fac2e5461cee74bb3f318b34247999a949`；A 的两个实验开关均 OFF，C 仅 `AETHERMIND_EXPERIMENTAL_CACHED_PREFILL=ON`。源码、checkpoint、token 序列、Release 构建与 CPU 2 affinity 均一致。
- 方法：每个长度按 `aa1, aa2, a1, b1, b2, a2` 运行 6 个独立进程，1 次预热、1 次记录，形成一组 A/A 和两组顺序相反的 A/B。12 个进程均通过 runner 身份校验，Generate(1) token 与基线一致。A、C 各取 4 个进程中位数；配对降幅为 `(A-C)/A`。

| Prompt | 指标 | A 中位数 | C 中位数 | C 相对 A | 两组配对降幅 | A/A 差值 |
|---:|---|---:|---:|---:|---:|---:|
| 512 | Generate(1) | 3.165 s | 2.554 s | -19.3% | 18.3% / 20.3% | 19.3% |
| 512 | 内部 Prefill | 3.146 s | 2.550 s | -19.0% | 18.2% / 13.5% | 8.0% |
| 2048 | Generate(1) | 29.418 s | 17.677 s | **-39.9%** | **41.0% / 37.4%** | 4.3% |
| 2048 | 内部 Prefill | 28.756 s | 17.370 s | -39.6% | 39.1% / 39.5% | 17.2% |

- 2048-token 的 C 范围为 Generate 17.472–17.883 s、Prefill 17.285–17.456 s，均低于全部 A 样本；主指标两组配对收益 37.4%–41.0%，明显超过公开 Generate 的 4.3% A/A 差值。内部 Prefill 的 A/A 为 17.2%（一个 A 进程为 33.56 s），但两组 A/B 仍一致显示约 39% 收益。512-token 的公开 Generate A/A 噪声为 19.3%，配对方向一致且 C 低于全部 A 样本；内部 Prefill 的 A/A 为 8.0%。
- Generate(9) 已完成轨迹、logits、KV 与分配验证，未单独计时；Decode 延迟不在本次 C 的优化声明内。
- **Accepted（候选 C，本机 FP32 / head_dim 64 / 32–2048 行 Prefill）。** 结果满足端到端收益、数值、KV 与资源门禁。源码默认仍为 OFF，需显式设置 `AETHERMIND_EXPERIMENTAL_CACHED_PREFILL=ON` 启用；head_dim 128、KV16、超过 2048 keys 的缓存路径与 Decode 不在本次启用范围。

## FlashAttention Prefill 的 V 累加使用 FMA

- A 为 `1fac5b99` 加工作树补丁，B 在 A 的基础上将全可见块、逐条路径和标量尾部的 weighted-V 更新改为融合乘加。两侧均使用本机 Release、GCC 14.2 和 AVX2/FMA，`metadata.json` 记录动态库哈希与源码差异的对应关系。
- `taskset -c 2` 固定 guest CPU。基准经 `BenchmarkAttention/F32` 的已注册入口执行完整 causal Prefill，使用同一二进制分别加载 A 和 B。每进程每形状 3 次 repetition，`--benchmark_min_time=0.15s`，512 行追加复测为 `0.18s`。表中耗时为各 A/B 进程 CPU 时间中位数再取中位数。降幅为 `(A-B)/A`，单位为百分比。

| 行数 | head_dim | Q/KV heads | A（ms） | B（ms） | A/A 差值 | 各 A/B 配对降幅 |
|---:|---:|---:|---:|---:|---:|---:|
| 32 | 128 | 32/8 | 0.799 | 0.718 | 2.5% | 19.3%、−1.4% |
| 129 | 65 | 8/8 | 1.266 | 1.031 | 3.3% | 31.7%、−2.0% |
| 512 | 64 | 9/3 | 10.319 | 10.366 | 1.9%、31.9% | −1.3%、−5.0%、4.9%、3.0%、−32.4%、0.4% |
| 2048 | 64 | 9/3 | 147.427 | 138.284 | 0.6% | 0.3%、11.2% |

- 相关测试 103 项通过，包含 Attention、KV 提交和 HF 数值用例。新增的 9 维回归用例在 A 上能检出两次舍入，在 B 上通过。反汇编确认 B 的 V 循环生成向量 `vfmadd*ps` 和标量 `vfmadd*ss`。
- **Needs More Data（延迟收益）。** 32、129 和 512 行配对方向不一致，2048 行的一组配对落在 A/A 噪声范围内。原始计时、命令、结果汇总和补丁见 `benchmark-results/operators/attention/20261207T073642Z_1fac5b99_desktop-54h5mmi_prefill-value-fma/`。

## softmax 权重向量 exp（全范围尝试，已收窄）

- 决策与范围：把 AVX2 attention 的每 token softmax 权重从标量 `expf` 换成 8 宽向量近似 `ExpNonPositive`，覆盖 `AccumulateHead`、`AccumulateHeadPair` 与 `UpdateOnlineSoftmaxState`。两遍路径改为按 8 个 token 分块暂存 logits，先统一求权重再按原 token 升序累加 denominator 与 weighted-V。接受条件：配对降幅需超过同组 A/A 噪声。
- 身份：基线为 `0a90b81e` 干净工作树；候选为同一 commit 加工作树补丁（保存在 raw 目录的 `candidate.patch`）。两侧均为本机 Release / GCC 14.2 / AVX2+FMA，动态库经 `LD_LIBRARY_PATH` 隔离，基准二进制与库一并分目录存放。
- 命令与边界：`--benchmark_min_time=1.0s --benchmark_repetitions=5`，4 对交错独立进程（pair1/3 为 A→B，pair2/4 为 B→A）。先取每进程中位数，再按配对计算差值；A/A 由同一形状的 4 个基线进程极差估计。
- 结果（配对中位降幅，负值为候选更快；括号内为 4 对范围与 A/A）：

| 形状 | A ms | B ms | 配对中位 | 范围 | A/A |
|---|---:|---:|---:|---|---:|
| F32/1/1024/1/4/128/8 | 2.0217 | 1.9627 | -1.61% | -5.47 ~ +8.76 | 4.63% |
| F32/1/4096/1/2/128/8 | 6.2173 | 6.3127 | -0.45% | -5.73 ~ +10.37 | 11.33% |
| F32/1/4096/1/4/128/8 | 10.5704 | 10.6594 | +5.33% | -4.29 ~ +6.20 | 9.24% |
| KVBF16/1/4096/1/4/128/8 | 9.8008 | 9.9781 | +0.30% | -1.73 ~ +6.12 | 8.55% |
| BF16A16/1/4096/1/4/128/8 | 9.7759 | 9.5029 | -1.03% | -12.67 ~ +8.75 | 13.76% |
| KVBF16/4096/4096/1/2/128/2 | 2417.33 | 2328.05 | -3.69% | -6.79 ~ -0.15 | 13.06% |
| BF16A16/4096/4096/1/2/128/2 | 2319.74 | 2266.00 | -2.23% | -9.99 ~ +10.13 | 9.91% |
| F32/2048/2048/1/3/64/3 | 125.66 | 94.23 | -24.25% | -33.92 ~ -16.30 | 13.42% |
| F32/4096/4096/1/2/128/2 | 328.66 | 269.46 | -15.69% | -26.57 ~ -6.36 | 12.77% |
| F32/64/4096/1/4/128/8 | 90.03 | 75.66 | -12.79% | -28.26 ~ -8.43 | 11.19% |
| FlashPrefillCompute/2048/2048/1/3/64/3 | 127.03 | 99.90 | -21.74% | -25.28 ~ -18.31 | 11.87% |
| FlashPrefillCompute/512/512/1/3/64/3 | 9.2243 | 7.5990 | -19.78% | -20.62 ~ -15.47 | 10.02% |

- raw：`benchmark-results/operators/attention/20261208T025431Z_0a90b81e_desktop-54h5mmi_vec-exp-ab/`（首次全形状 3 对，A/A 达 1%–63%，仅作量级参考）与 `benchmark-results/operators/attention/20261208T030718Z_0a90b81e_desktop-54h5mmi_vec-exp-ab-focused/`（本表数据）。
- **Rejected（两遍路径部分）。** 两遍路径（Decode、短 Prefill、KV16/A16 selector）的配对差值全部落在同组 A/A 噪声内，无可测收益；向量化它们需要把 `test_cpu_attention_simd.cpp` 的逐字节门禁放宽为容差。沿用上一条「softmax 更新向量化尝试」的结论，收益为零时不保留这一合同代价。FlashAttention Prefill 部分保留，见下条。

## softmax 权重向量 exp（FlashAttention Prefill）

- 决策与范围：只保留 `UpdateOnlineSoftmaxState` 的块内权重向量化（`ComputeSoftmaxWeights` + `ExpNonPositive`），两遍路径恢复标量 `expf` 与逐字节门禁。范围为本机 FP32、FlashAttention Prefill（`seq_len >= 32`、`head_dim >= 8`、Q/output 列连续）。
- 身份：基线 `0a90b81e` 干净工作树，动态库 SHA-256 `02b21bd8f14dc6b455cff7eac108958939e9d028985d0fc3fd6b29349dbf8429`；候选为同一 commit 加工作树补丁，动态库 SHA-256 `0792b37051173dc07127c62b2fe20affacead2c10b23390e786ac069bf7a29c3`。均为 Release / GCC 14.2 / AVX2+FMA。
- 命令与边界：`--benchmark_min_time=1.0s --benchmark_repetitions=5`，4 对交错独立进程（pair1/3 为 A→B，pair2/4 为 B→A）。正确性用 `./build/tests/unit/aethermind_unit_tests --gtest_filter='*Attention*:*FlashDecoding*:*FlashPrefill*'`（135/135）与全量套件（5393/5393）。AVX2 用例未跳过。
- 结果（配对中位降幅，负值为候选更快）：

| 形状 | A ms | B ms | 配对中位 | 范围 | A/A |
|---|---:|---:|---:|---|---:|
| F32/2048/2048/1/3/64/3 | 132.01 | 102.52 | -22.34% | -25.34 ~ -18.48 | 4.26% |
| F32/4096/4096/1/2/128/2 | 325.29 | 276.05 | -15.23% | -16.76 ~ -12.25 | 5.19% |
| F32/64/4096/1/4/128/8 | 86.29 | 76.36 | -12.72% | -19.78 ~ -8.95 | 14.19% |
| FlashPrefillCompute/2048/2048/1/3/64/3 | 131.63 | 101.58 | -21.81% | -29.27 ~ -18.43 | 11.33% |
| FlashPrefillCompute/512/512/1/3/64/3 | 9.8060 | 7.9681 | -18.21% | -20.49 ~ -16.42 | 3.81% |

- raw：`benchmark-results/operators/attention/20261208T033215Z_0a90b81e_desktop-54h5mmi_vec-exp-flash-final/`（含 `candidate.patch` 与 `sha256.txt`）。
- **Accepted（本机 FP32 FlashAttention Prefill）。** 四个配对方向一致且降幅超过同组 A/A。验收变更仅一处：`test_cpu_attention_flash_prefill.cpp` 的 `DispatchRescalesWhenLaterBlockRaisesMaximum` 由 `EXPECT_EQ` 改为 `1e-5 + 1e-4 * abs(ref)` 容差；`test_cpu_attention_simd.cpp` 的逐字节门禁未动。结论限于本机、本精度与已测形状，未做模型级 logits 轨迹对照。

## 共享指数近似与 FlashAttention 权重下溢修复

- 基线和候选都基于 `0a90b81e` 加工作树补丁。基线是上节 FlashAttention 专用候选，库 SHA-256 为 `0792b37051173dc07127c62b2fe20affacead2c10b23390e786ac069bf7a29c3`。候选将 ln2 范围缩减和多项式移到 CPU 内核私有头，FlashAttention 将快域外的 lane 交给标量 `expf`。候选库 SHA-256 为 `bd8c4e1743a828713757c3aeb7955d9ee596c97f2c8f45ecb8bdd3bf3a3d9bff`。
- 独立 FP64 `exp` 对照覆盖端点、归约边界及固定种子采样，共 1,001,016 个 lane。最大相对误差为 `7.61e-8`，低于 `2 × epsilon(float)`。大 V 与 subnormal 权重相乘的新增回归在基线失败，在修复后通过。Release 跑了 222 项 Attention、FlashDecoding、FlashPrefill 与 SiluMul 测试。AVX2-off 专项通过 31 项，ASan/UBSan 专项通过 41 项。沙箱的 ptrace 限制使 LSan 无法完成，ASan/UBSan 的通过结果来自关闭 leak detection 的复跑。
- 使用同一个 benchmark 可执行文件与两份库，固定到 guest CPU 2，`--benchmark_min_time=0.25s --benchmark_repetitions=5`。三组 A/A 和四组 A/B 独立进程，A/B 按 AB/BA 交错。计时包含已绑定 Attention 的执行。构建验证与计时期间有重叠的 WSL2 进程，A/A 波动较高。表中负值表示候选延迟下降。

| Prepared FP32 形状 | 基线与候选墙钟中位数（ms） | 配对变化中位数 | 配对变化范围 | 最大 A/A 差值 |
|---|---:|---:|---:|---:|
| 512 行，512 keys，dim 64 | 15.27 → 15.08 | -0.41% | -11.15% 至 +4.54% | 28.69% |
| 2048 行，2048 keys，dim 64 | 215.44 → 202.22 | -6.03% | -9.29% 至 -3.36% | 13.17% |
| 4096 行，4096 keys，dim 128 | 571.48 → 558.06 | -0.18% | -5.46% 至 +6.27% | 18.16% |
| 64 行，4096 keys，dim 128 | 130.53 → 133.37 | +4.92% | -6.97% 至 +11.20% | 10.16% |

- 对 2048 行与 64 行的 prepared 形状复测两组 A/A 和三组 A/B，每进程 3 次 repetition，`--benchmark_min_time=0.15s`。墙钟延迟配对中位数分别变化 +1.81% 和 +3.92%，最大 A/A 差值为 18.81% 和 15.20%。两轮结果均未把延迟变化与同组波动区分开。
- 原始记录为 `benchmark-results/operators/attention/20261208T034523Z_0a90b81e_desktop-54h5mmi_shared-exp-domain/`，含补丁、两份库的校验和、测量脚本、全部 repetitions 和数值日志。
- **Accepted（数值修复） / Needs More Data（性能差异）。** 保留当前 FlashAttention 分派和 SiluMul 快域。此次复测范围为本机 prepared Attention，模型级 logits 和延迟仍待验证。

## FlashAttention Prefill 合并权重计算和分母累加

- A 为 `c9dd260c` 加工作树补丁，B 在 A 的基础上将向量权重的写回与 lane 累加合并。两侧均为本机 Release、GCC 14.2、AVX2/FMA，动态库与补丁由原始记录标识。
- 同一 benchmark 程序通过 `LD_LIBRARY_PATH` 加载 A 或 B。`taskset -c 2` 固定 guest CPU，计时走注册入口 `BenchmarkAttention/F32`。每进程每形状运行 3 次 repetition，`--benchmark_min_time=0.15s`。两组独立进程测 A/A，四组独立进程按 AB/BA 交错测 A/B。表中耗时为各进程 CPU 时间中位数再取中位数，配对降幅为 `(A-B)/A`。

| Query 行数 | 可见 keys | head_dim | Q/KV heads | A（ms） | B（ms） | A/A 最大差值 | A/B 配对降幅范围 |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 129 | 129 | 65 | 8/8 | 0.932 | 0.921 | 31.16% | −7.68% 至 +9.06% |
| 512 | 512 | 64 | 9/3 | 7.917 | 7.808 | 71.69% | −2.52% 至 +11.10% |
| 2048 | 2048 | 64 | 9/3 | 94.667 | 97.837 | 11.30% | −23.30% 至 +11.00% |
| 64 | 4096 | 128 | 32/8 | 71.494 | 72.557 | 36.65% | −5.56% 至 +11.60% |

- 100 项相关测试通过。A/B 对照覆盖 198 组查询，包含三种舍入模式、FTZ/DAZ 开与关，以及不同的向量尾部、因果边界和 KV 长度。有限输出逐位一致，NaN 分类一致。
- **Needs More Data（性能差异）。** 同一形状的配对方向有分歧，部分对照的 A/A 波动较大。原始计时、命令、补丁与数值对照程序见 `benchmark-results/operators/attention/20261208T065620Z_c9dd260c_desktop-54h5mmi_weight-sum-fusion/`。

## FlashAttention Prefill 按 8 个条目融合 QK、softmax 和输出更新

- A 为 `beff610e`，B 让每组 8 个条目依次完成 QK、softmax 和 weighted-V 后复用 score 缓冲。64-key 块内的 score 暂存从 8 KiB 降到 2 KiB，逐条目采用相同的 QK、分母和 V 累加顺序。两侧均为本机 Release、GCC 14.2、AVX2/FMA。
- 同一 benchmark 程序使用 `LD_LIBRARY_PATH` 加载 A 或 B，并固定到 guest CPU 2，通过注册入口 `BenchmarkAttention/F32` 计时。首轮两组 A/A、四组 AB/BA，每进程 3 次 repetition，`--benchmark_min_time=0.15s`。2048 行与 64 行形状追加一组 A/A 和四组 AB/BA，每进程 3 次 repetition，`--benchmark_min_time=0.18s`。表中 A/B 为进程 CPU 时间中位数再取中位数，配对降幅为 `(A-B)/A`。

| Query 行数 | 可见 keys | head_dim | Q/KV heads | A（ms） | B（ms） | A/A 最大差值 | A/B 配对降幅范围 |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 129 | 129 | 65 | 8/8 | 0.941 | 0.892 | 8.14% | −4.51% 至 +14.92% |
| 512 | 512 | 64 | 9/3 | 7.466 | 7.376 | 19.68% | −2.17% 至 +18.22% |
| 2048 | 2048 | 64 | 9/3 | 94.722 | 92.795 | 3.09% | −18.12% 至 +54.29% |
| 64 | 4096 | 128 | 32/8 | 74.270 | 77.928 | 22.41% | −11.15% 至 +7.06% |

- 100 项相关测试通过。594 组对照覆盖三种舍入模式、FTZ/DAZ 开与关、MHA、GQA、不同向量尾部和因果边界。有限输出逐位一致，NaN 分类一致。
- 2048 行的多数配对差值接近 A/A 波动，首轮有一个约 199 ms 的基线样本，复测有一个约 112 ms 的候选样本。64 行、4096 keys 在复测的四个配对中耗时均增加 5.79%–7.16%，同轮 A/A 差值为 1.74%。
- **Needs More Data（整体延迟收益）。** score 暂存减少 6 KiB，短查询配长 KV 的 128 维形状出现可复现的局部延迟回退。原始计时、补丁与数值对照程序见 `benchmark-results/operators/attention/20261208T081138Z_beff610e_desktop-54h5mmi_score-group-fusion/`。

## FlashAttention Prefill 按 KV 块工作集选择 score 缓冲

- A 为 `beff610e`，B 为第一轮 8 条目融合，C 按 `2 × 64 × token_stride_bytes` 估计 K/V 块工作集。估计值超过 32 KiB 且 tile 超过 8 条目时，C 先为整个 tile 计算 QK，再更新 softmax 和输出。对应的 score 栈缓冲为 8 KiB，其余 tile 使用 2 KiB。三个版本均走本机 Release、GCC 14.2、AVX2/FMA 的 FP32 注册入口。
- 在相同输入下用临时插桩累加全可见块的 TSC ticks，按调用次数归一化。主形状为 64 行、4096 keys、head_dim 128、32 Q / 8 KV heads。三组诊断对照中，A 到 B 的 QK 阶段中位数从 143.24 M ticks 增为 166.12 M ticks，softmax 从 18.14 M 增为 19.88 M，V 累加从 137.17 M 增为 142.43 M。QK 是最大的计时差异。正式延迟使用独立的无插桩构建。
- 单变量候选保留每 8 条目的 QK 微内核，比较每 8、16 或 32 个条目暂存一次 score。探索的主形状注册入口中位数为 A 75.00 ms、8 条目 81.94 ms、16 条目 82.30 ms、32 条目 76.40 ms。另将 head_dim 改为 64、将可见长度改为 512，各自单独对照。
- 正式配对使用同一基准程序和三份库，在 guest CPU 2 上验证。先测六个形状，再对表中的四个形状分别复测两组 A/A 和四组交错 A/B/C，每进程 3 次 repetition，`--benchmark_min_time=0.22s`。表中为各进程 CPU 时间中位数再取中位数。负的配对差值表示 C 更快。

| Query 行数 | 可见 keys | head_dim | Q/KV heads | A（ms） | B（ms） | C（ms） | A/A 最大差值 | C 相对 A 的配对差值 | C 相对 B 的配对差值 |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 64 | 4096 | 128 | 32/8 | 78.221 | 81.838 | 76.648 | 5.14% | −5.07% 至 −0.24% | −10.15% 至 −4.60% |
| 64 | 512 | 128 | 32/8 | 9.985 | 10.176 | 9.911 | 22.87% | −4.19% 至 +1.40% | −7.48% 至 −1.79% |
| 512 | 512 | 64 | 9/3 | 8.655 | 8.443 | 8.522 | 7.60% | −27.70% 至 +9.95% | −11.05% 至 +11.09% |
| 2048 | 2048 | 64 | 9/3 | 105.934 | 103.670 | 102.515 | 2.32% | −8.45% 至 +3.88% | −12.00% 至 +2.34% |

- 100 项相关测试通过。C 与 B 的 1260 组数值对照覆盖三种舍入模式、FTZ/DAZ 开与关、MHA/GQA、因果边界、向量尾部以及阈值两侧的 KV stride。有限输出逐位一致，NaN 分类一致。
- **Accepted（本机主形状的延迟回退修复）。** C 在主形状的四组复测中均低于 B，并回到 A 的波动范围。其他形状以配对分布和 A/A 噪声判读，512 与 2048 行复测均有快慢两种方向。原始计时、构建哈希、补丁、插桩和数值对照程序见 `benchmark-results/operators/attention/20261208T082303Z_beff610e_desktop-54h5mmi_score-group-tuning/`。

## FlashAttention Prefill 统一全可见块的 QK 调度

- A 为上节按 KV 块工作集选择 8 或 32 条目的实现。B 为每个全可见块先完成整个 tile 的 QK，再更新 softmax 和输出，使用固定 8 KiB score 缓冲。两侧基于 `beff610e` 加原始记录中的工作树补丁，采用本机 Release、GCC 14.2、AVX2/FMA。
- 两侧使用同一 benchmark 程序和注册入口 `BenchmarkAttention/F32`，固定 guest CPU 2。首轮两组 A/A、四组交错 AB/BA、每进程 3 次 repetition，`--benchmark_min_time=0.15s`。表中为每进程 CPU 时间中位数再取中位数，正值表示 B 耗时增加。

| Query 行数 | 可见 keys | head_dim | Q/KV heads | A（ms） | B（ms） | A/A 最大差值 | B 相对 A 的配对差值 |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 64 | 4096 | 128 | 32/8 | 77.813 | 80.633 | 1.54% | −2.00% 至 +10.42% |
| 129 | 129 | 65 | 8/8 | 0.888 | 0.952 | 8.01% | −5.52% 至 +32.24% |
| 512 | 512 | 64 | 9/3 | 7.736 | 7.859 | 14.25% | −0.78% 至 +107.72% |
| 2048 | 2048 | 64 | 9/3 | 98.675 | 100.875 | 2.88% | +1.18% 至 +50.38% |

- 对 64 行、4096 keys 和 2048 行完整 Prefill 分别复测一组 A/A 和四组 AB/BA，`--benchmark_min_time=0.20s`。两组形状的 A/B CPU 中位数分别为 72.696/74.033 ms、98.885/99.083 ms，配对差值分别为 −2.40% 至 +3.56%、−1.46% 至 +4.35%。对应的 A/A 差值为 17.49% 和 1.24%。
- 100 项相关测试通过。1260 组数值对照的有限输出逐位一致，NaN 分类一致。保留统一调度以简化内核。首轮部分配对波动较大，复测的延迟变化有快有慢。原始计时和补丁见 `benchmark-results/operators/attention/20261208T084453Z_beff610e_desktop-54h5mmi_whole-tile-qk/`。

## FlashAttention Prefill 的 key 轴 QK GEMM 微内核

- 决策与范围：把全可见块的 QK score 阶段从逐 (entry, key) 调用 `DotProductF32Avx2` 改为 key 轴 GEMM 微内核：每个 8-key tile 的 K 行在寄存器内做 8×8 转置，lane 对应 key，8 个条目的累加器按 d 升序做 FMA，写出时乘 `scale`。entry 不足 8、key 尾部、`head_dim % 8 != 0` 与对角块继续走逐对路径。范围为本机 FP32 FlashAttention Prefill（`seq_len >= 32`、`head_dim >= 8`、Q/output 列连续）。
- 身份：基线库 SHA-256 `01048fc2e930bb66dc189117070bb3adbceb8152248c25acd5c6c603e43678d6`（`4ee55db0` 当前 HEAD 构建），候选库 SHA-256 `658603818c5c028499f717a8f260c575db64507a2a96882ed7305ffec4ebae37`。均为 Release / GCC 14.2 / AVX2+FMA；同一 benchmark 可执行文件经 `LD_LIBRARY_PATH` 隔离两库，计时进程固定 guest CPU 2（`taskset -c 2`）。
- 命令与边界：`--benchmark_filter='.*/FlashPrefillCompute/.*' --benchmark_min_time=1.0s --benchmark_repetitions=5`，5 对交错独立进程（A→B、B→A、A→B、B→A、A→B）。
- 结果（配对降幅，负值为候选更快）：
  - 16 行：0.026–0.029 ms，两侧分布重叠，无变化。
  - 512 行：A 中位 9.09 ms（8.39–9.94），B 中位 6.43 ms（6.20–6.61）；5 对配对降幅 −29.0%、−34.2%、−25.5%、−26.1%、−33.5%，中位 −29.0%。
  - 2048 行：A 中位 114 ms（109–116），B 中位 80.0 ms（72.2–85.1）；5 对配对降幅 −21.9%、−29.8%、−36.2%、−34.9%、−29.8%，中位 −29.8%。
- 正确性：`*Attention*` **127/127** 通过，测试零改动。每个 key 的 d 升序累加与逐对 `Dot` 的 8 链 + 树形归约结合序不同，有限输出按冻结预算验收；`head_dim % 8 != 0` 的溢出/非有限分类用例仍走逐对路径。
- 与打包 GEMM 实验的关系：`desktop-qhihogq` 文档记录了生产 packed GEMM（`RunGemmA32W32Avx2Fma`，含 Q 打包与内部 K 打包）的独立块与完整路径实验；本原型是不做打包的专用微内核，在注册入口上测得同量级的降幅。那份记录中 2048-token 模型 logits 有 2 个分量超出预算（最大占用 122.5%），本原型同样需要模型级 logits 轨迹验证，本轮未覆盖。
- **Accepted（本机算子级延迟与冻结预算） / Needs More Data（模型级 logits）。** 结论限于本机、本精度与已测形状；未作为模型级生产默认。

## FlashAttention Prefill 复用 FP32 AVX2 GEMM

- 范围。将全可见 64-key 块的专用 `8×8` QK 微内核换成 `RunGemmA32W32Avx2Fma`。至少 8 个条目、`head_dim % 8 == 0` 且 Q tile 可放入 32 KiB 栈缓冲时，每个 Q tile 打包一次。K 通过存储 stride 提供转置视图，GEMM 直接写入连续的 8 KiB score 缓冲。Attention 在 GEMM 后缩放 score，其余块使用点积。
- 构建。A 为替换前的 `8×8` 工作树，B 为最终共享 GEMM 工作树，两者基于 `4ee55db0`，使用本机 WSL2、GCC 14.2、Release、AVX2/FMA。用同一可执行文件和 `LD_LIBRARY_PATH` 切换库，固定 guest CPU 2。基线和最终库 SHA-256 分别为 `77f3b9176e9bc57b5fbb8ca15a82b166629fdf5c80f99bcc09930ae695652857` 与 `001d346bc2e680f6d9290b74493ecbd86655d68e9a97c76cf27d5a25d24af138`。
- 算子对照。注册入口 `BenchmarkAttention/F32`，四组交错 A/B、两组 A/A，每次进程三次 repetition，`--benchmark_min_time=0.35s`。先取进程 CPU 时间中位数，再汇总。负百分比表示延迟下降。

| Query 行数 / 可见 keys / head_dim / Q:KV heads | A（ms） | B（ms） | 四组配对变化 | 两组 A/A |
|---|---:|---:|---:|---:|
| 64 / 4096 / 128 / 32:8 | 73.00 | 70.27 | −16.35% 至 −0.77% | +0.52% / +4.05% |
| 512 / 512 / 64 / 9:3 | 6.57 | 6.88 | −5.38% 至 +22.08% | +0.89% / +7.65% |
| 2048 / 2048 / 64 / 9:3 | 79.35 | 79.72 | −10.15% 至 +70.58% | −0.30% / +5.83% |

- 数值。128 项 Attention/KV 聚焦测试通过。80 个带 padding 的形状对独立 reference 的最大容差占用为 0.86%，覆盖 GQA、块边界、维度尾部和 Q 缓冲容量边界。24 条目、64 维的有限输入相消与中间溢出用例在两版复现同样结果。
- 模型。SmolLM2-135M revision `93efa2f097d58c2a74874c7e644dbc9b0cee75a2`，FP32/O2 packed，使用 `2 + i % 997` 生成 prompt，运行 prepared Prefill 和公开 `Generate(1)`。最终版与 A 的 512 和 2048 token 完整 Prefill logits 分别逐字节一致。首 token 分别为 89 和 56，KV 水位等于 prompt 长度。插桩确认每次 Prefill 分别调用共享 QK GEMM 20,160 和 357,120 次。
- 结论。采用共享 GEMM 以合并 QK 实现。64 行长历史形状四组测量均缩短时延，512/2048 行的稳定时延变化仍待确认。可恢复补丁、完整命令、计时与数值数据见 `benchmark-results/operators/attention/20261209T021303Z_4ee55db0_desktop-54h5mmi_shared-prefill-gemm/`。

## FlashAttention Prefill 全可见块统一调用 GEMM

- 范围。A 为上节带打包与满块门槛的共享 GEMM，B 在所有全可见块传入实际 `kv_num`。Q tile 能直接作为连续矩阵时借用原存储，具备栈容量时每个跨步 tile 打包一次，更大的跨步 tile 按 token 分批调用 GEMM。
- 构建。两侧基于 `4ee55db0` 的工作树补丁，使用本机 WSL2、GCC 14.2、Release、AVX2/FMA，固定 guest CPU 2。A/B 的库分别为 `001d346bc2e680f6d9290b74493ecbd86655d68e9a97c76cf27d5a25d24af138` 与 `57b877962ac0a88c8974428894ef7cb6bb99346b465d2d407bcd2bbb980b9619`。注册入口 `BenchmarkAttention/F32` 使用一组 A/A、四组交错 A/B，每进程三次 repetition，`--benchmark_min_time=0.18s`。取进程 CPU 时间中位数，再汇总。

| Query 行数 / 可见 keys / head_dim / Q:KV heads | A（ms） | B（ms） | 四组配对变化 | A/A |
|---|---:|---:|---:|---:|
| 64 / 4096 / 128 / 32:8 | 70.18 | 70.00 | −2.33% 至 +6.60% | +7.14% |
| 129 / 129 / 65 / 8:8 | 0.981 | 0.832 | −23.51% 至 +2.77% | +8.41% |
| 512 / 512 / 64 / 9:3 | 6.57 | 6.49 | −4.32% 至 +93.49% | −2.03% |

- 数值。128 项 Attention/KV 测试通过，80 组带 padding 的形状与独立 reference 对拍最大占用 0.82% 容差。使用同一 SmolLM2-135M 配置执行 513-token Prefill 与公开 `Generate(1)`，首 token 均为 216，KV 水位均为 513。完整 logits 的最大绝对差为 `1.24e-5`，最大容差占用 8.90%。每次 Prefill 的 QK GEMM 调用数由 20,160 增至 20,970，覆盖最后一个 token 的所有全可见块。
- 结论。采用统一 GEMM。65 维的测试形状在四组中有三组更快，64 行长历史差异在 A/A 波动内，512 行样本波动较大。原始数据、构建补丁和命令见 `benchmark-results/operators/attention/20261209T022416Z_4ee55db0_desktop-54h5mmi_visible-blocks-gemm/`。

## FlashAttention Prefill 的 weighted-V 输出块级联

- 决策与范围：全可见块的 weighted-V 阶段从「4 条目 × 1 个 8 宽输出块」改为「4 条目 × 3 个输出块」的寄存器分块，并按 3、2、1 级联覆盖 `head_dim`（`head_dim=64` 拆为 3+3+2）。一次 key 迭代的 V 加载与权重广播在组内多个输出块间摊销。每个输出元素仍是 `factor` 预乘后按 key 升序 FMA，chunk 数只改变调度，不改变算术。对角块、余数条目与标量尾部不变。范围为本机 FP32 FlashAttention Prefill。
- 身份：基线库 SHA-256 `922be3c8e843bffa1f2d508070546a77f14e62d0d6134873aca67521df5e1a01`（复用 FP32 AVX2 GEMM 的当前实现），候选库 SHA-256 `43061b7848980db2c4e17777a7c66254335ddfb386a1fa0bfb4c80e11dd6f6a6`。均为 Release / GCC 14.2 / AVX2+FMA；同一 benchmark 可执行文件经 `LD_LIBRARY_PATH` 隔离两库，计时进程固定 guest CPU 2（`taskset -c 2`）。
- 命令与边界：`--benchmark_filter='.*/FlashPrefillCompute/.*' --benchmark_min_time=1.0s --benchmark_repetitions=5`，5 对交错独立进程（A→B、B→A、A→B、B→A、A→B）。
- 结果（配对降幅，负值为候选更快）：
  - 16 行：0.024–0.029 ms 两侧重叠；该形状没有全可见块，全部走对角逐条路径，不经过本改动。
  - 512 行：A 中位 6.71 ms（6.05–6.92），B 中位 6.21 ms（5.96–6.46）；5 对配对降幅 −2.0%、−1.5%、−6.7%、−10.9%、−10.3%，中位 −6.7%。
  - 2048 行：A 中位 79.0 ms（74.3–80.1），B 中位 68.8 ms（66.6–70.1）；5 对配对降幅 −11.2%、−10.4%、−12.5%、−12.9%、−12.5%，中位 −12.5%。
- 正确性：`*Attention*` **127/127** 通过，测试零改动。按构造每个输出元素的运算序列不变（预乘 `factor` 后按 key 升序 FMA），因此无需模型级 logits 复验。
- **Accepted（本机算子级延迟）。** 2048 行的 5 对降幅一致且超过同组波动；512 行方向一致但幅度较小（该形状每 tile 的全可见块更少，对角块占比更高）。结论限于本机、本精度与已测形状。

## FlashAttention Prefill 对角块复用 FP32 AVX2 点积

- 范围。仅将对角块中每对可见 Q/K 的 `Dot<kF32>` 换成 `DotProductF32Avx2`。A 和 B 均为 `41d285ba` 加各自的工作树补丁，使用本机 GCC 14.2、Release、AVX2/FMA。库 SHA-256 为 A `609ac54c3daf62745aa6cf9ef401208c4066ae78881764ed9213f0d7f91d1703` 和 B `f5d6f75fa9fc689b2ea2f6db29f74529da8b495cae1a6e1221a2bc15292d0818`。
- 测量。用 `LD_LIBRARY_PATH` 加载 A 或 B 并固定到 guest CPU 2。`BenchmarkAttention/F32` 计时已完成准备与绑定的注册算子，`FlashPrefillCompute` 的 16 行形状直接测对角路径。31 行的注册路径走两遍 Attention，作为对照。初测一组 A/A、四组交错 A/B，每进程三次 repetition，`--benchmark_min_time=0.16s`。表中先取进程 CPU 时间中位数，再汇总。负值表示候选耗时下降。

| Query 行数 / 可见 keys / head_dim / Q:KV heads | A（ms） | B（ms） | 四组配对变化 | A/A |
|---|---:|---:|---:|---:|
| 16 / 16 / 64 / 9:3（直接入口） | 0.0287 | 0.0140 | −59.30% 至 −34.68% | −10.35% |
| 31 / 31 / 128 / 32:8 | 1.333 | 1.255 | −12.18% 至 +5.75% | +9.85% |
| 32 / 32 / 128 / 32:8 | 0.728 | 0.234 | −73.00% 至 −64.33% | +2.61% |
| 129 / 129 / 65 / 8:8 | 0.810 | 0.473 | −47.02% 至 −26.88% | −14.02% |
| 512 / 512 / 64 / 9:3 | 6.330 | 4.514 | −35.14% 至 −21.43% | +8.49% |
| 2048 / 2048 / 64 / 9:3 | 65.438 | 60.400 | −8.36% 至 +63.31% | +3.07% |
| 64 / 4096 / 128 / 32:8 | 60.316 | 64.203 | −5.86% 至 +14.18% | +28.97% |

- 长历史复测。两组 A/A、四组交错 A/B，每进程三次 repetition，`--benchmark_min_time=0.25s`。2048/2048 的 A/B 中位数为 71.006/66.178 ms，A/A 为 −1.26% 和 +2.52%，配对变化覆盖 −16.49% 至 +23.51%。64/4096 的 A/B 中位数为 62.862/63.165 ms，A/A 为 −2.73% 和 +0.23%，配对变化覆盖 −2.76% 至 +0.76%。
- 算子数值。128 项 Attention/KV 测试通过。80 组含 padding 的布局覆盖 `head_dim` 8–520、GQA、非零 query 起点和 64-key 边界，最大误差占独立 FP32 reference 容差的 0.83%。极端有限值相消用例中，原点积的中间和溢出，256 个输出均为 NaN。共享点积的树形归约在该输入上得到有限输出。
- 模型数值。SmolLM2-135M revision `93efa2f097d58c2a74874c7e644dbc9b0cee75a2`，FP32/O2 packed，使用 `2 + i % 997` 生成 prompt。513 和 2048 token 的公开及 prepared `Generate(1)` 首 token 分别为 216 和 56，A/B 的 KV 水位和所有 Prefill 行的 argmax 一致。以 A 为参照按 `2e-5 + 2e-4 * abs(A)` 比较完整 logits，分别有 6,385 和 41,308 个分量超限，末行分别有 0 和 17 项超限。两种长度的最大绝对差均为 `3.95e-4`。
- 结论。32、129 和 512 行的注册算子延迟下降，64/4096 变化与复测噪声相当，2048 行的收益尚不稳定。保留本次共享点积替换，完整模型 logits 未通过逐分量对照。原始计时、模型 logits、命令与补丁见 `benchmark-results/operators/attention/20261210T024206Z_41d285ba_desktop-54h5mmi_diagonal-shared-dot/`。

## FlashDecode 移除逐 head 回放

- 范围。比较带回放的 `ONLINE` 与 `SPLIT` 基线和移除回放、峰值跟踪及 V 幅值检查后的候选。两个构建均基于 `9b7fe653` 加各自的工作树补丁，使用本机 GCC 14.2、Release、AVX2/FMA。库 SHA-256 为 A `f5d6f75fa9fc689b2ea2f6db29f74529da8b495cae1a6e1221a2bc15292d0818` 和 B `339d744b646418eb3463fe2c0ede59d41cd02795364335e38d41f7f90d006fbf`。
- 测量。同一 benchmark 程序先准备和校验实际 FP32 Attention 绑定，再分别计时 `DecodeOnlineCompute` 与 `DecodeSplitCompute`。形状为单 query、64 维、9 Q / 3 KV heads。经 `LD_LIBRARY_PATH` 切换库，固定 guest CPU 2，一组 A/A、四组交错 A/B，每进程三次 repetition，`--benchmark_min_time=0.12s`。表中先取进程 CPU 时间中位数，再汇总，负值表示候选耗时下降。

| 可见 keys | ONLINE A / B（µs） | ONLINE A/B 范围 | ONLINE A/A | SPLIT A / B（µs） | SPLIT A/B 范围 | SPLIT A/A |
|---:|---:|---:|---:|---:|---:|---:|
| 16 | 3.70 / 3.38 | −12.13% 至 −6.63% | +5.33% | 4.12 / 3.26 | −29.32% 至 +2.07% | −0.07% |
| 513 | 119.13 / 96.85 | −21.19% 至 −13.14% | +2.35% | 120.73 / 106.98 | −16.02% 至 −2.18% | +4.49% |
| 2049 | 448.85 / 402.35 | −16.57% 至 −9.35% | +4.56% | 481.31 / 408.98 | −26.59% 至 −4.43% | +3.12% |
| 4096 | 970.44 / 812.83 | −47.66% 至 −6.76% | +6.09% | 939.80 / 804.52 | −25.18% 至 −6.66% | +15.67% |
| 4096，轮转 4 组 KV | 1527.57 / 1316.95 | −22.68% 至 −3.52% | −10.37% | 1396.67 / 1261.01 | −13.53% 至 −2.90% | +3.98% |

- 注册路径对照。2049-key `BenchmarkAttention/F32` 走两遍 Decode，A/B 中位数为 701.29/692.76 µs，配对变化覆盖 −11.59% 至 +11.05%，A/A 为 +4.75%。
- 正确性。148 项 FlashDecode、Attention 和 KV 更新单测通过。单片与多片覆盖 `head_dim` 8–512、分片边界、分配计数和非有限值在受影响 head 内的传播。移除回放后，原有三个极端相消用例与两遍 reference 的差分别可达 `1.99e-5`、`5.04e-4` 和 `2.63e-5`。第二个用例的解析解为 `5e-4`，分片结果保留了接近解析解的残差，两遍结果为零。新用例对该分片结果使用解析解校验，常规有限输出继续沿用既有容差。
- 模型。SmolLM2-135M revision `93efa2f097d58c2a74874c7e644dbc9b0cee75a2`，FP32/O2 packed，prompt 为 `2 + i % 997`。通过诊断 hook 在真实计划及公开 `Generate(9)` 中选择 Decode 候选，每步验证命中 30 层和实际 KV 长度。512 与 2048-token prompt 的逐步输入、argmax、生成 token 和提交水位均一致。以 `2e-5 + 2e-4 * abs(ref)` 对拍每组 393,216 个 Decode logits，两种候选与各自带回放的基线相比均无超限。对默认两遍路径，512-token 两候选和 2048-token `ONLINE` 均通过。2048-token `SPLIT` 第三步有 1 项超限，最大容差占用 104.98%。
- 结论。两种 FlashDecode 候选采用无回放数值策略。2049-key 的配对耗时均下降，2048-token 多片模型对照仍有一项超出两遍路径的容差。默认注册 Decode 走两遍路径。原始源码补丁、命令、计时 JSON、模型 logits 和校验和见 `benchmark-results/operators/attention/20261210T050156Z_9b7fe653_desktop-54h5mmi_flash-decode-no-replay/`。

## Flash-Decoding `ONLINE` 接入生产 Decode 分派

- 决策与范围：注册入口 `RunAttentionF32Avx2` 在 `UseFlashDecode` 成立时分派到 `RunFlashDecode<1>`（单线程下只归约一个分片），其余 Decode 形状继续走 `RunAttentionTwoPassF32Avx2`。分片合并变体 `RunFlashDecode<>` 未接入：单线程没有并行收益，只增加合并开销。范围为本机 FP32、GQA/MQA、可见 key ≥ 16、Q/output 列连续、`head_dim <= 512`。
- 身份：基线库 SHA-256 `b9d1454126240048c3ab63d34b6adbcd744f99a7499867ac139676d69a1cd1a2`（两遍 Grouped Decode），候选库 SHA-256 `e1b07324838c7fddd7a78c37dbec4e5f2c633a5759cdba66f40ab54f7070d381`。均为 Release / GCC 14.2 / AVX2+FMA；同一 benchmark 可执行文件经 `LD_LIBRARY_PATH` 隔离两库，计时进程固定 guest CPU 2（`taskset -c 2`）。
- 命令与边界：`--benchmark_filter='BenchmarkAttention/F32/1/.*' --benchmark_min_time=0.25s --benchmark_repetitions=5`，5 对交错独立进程（A→B、B→A、A→B、B→A、A→B），取注册入口 `BenchmarkAttention/F32` 的 decode 形状。
- 结果（各侧进程中位数，负值为候选更快；括号内为 5 对配对范围）：

| 形状（rows/context/KV 组数/group/head_dim/kv heads） | A ms | B ms | 中位变化 | 5 对范围 |
|---|---:|---:|---:|---|
| 1/16/1/3/64/3 | 0.005 | 0.003 | −40.0% | −50.0% ~ −20.0% |
| 1/128/1/3/64/3 | 0.039 | 0.024 | −38.5% | −44.2% ~ −30.8% |
| 1/513/1/3/64/3 | 0.160 | 0.095 | −40.6% | −45.5% ~ −32.9% |
| 1/2049/1/3/64/3 | 0.685 | 0.386 | −43.6% | −54.2% ~ −39.6% |
| 1/4096/1/3/64/3 | 1.250 | 0.770 | −38.4% | −43.4% ~ −33.5% |
| 1/1024/1/4/128/8 | 2.350 | 1.250 | −46.8% | −51.2% ~ −37.9% |
| 1/4096/1/4/128/8 | 11.600 | 9.350 | −19.4% | −20.1% ~ −16.3% |
| 1/4096/4/3/64/3 | 1.600 | 1.240 | −22.5% | −29.4% ~ −19.9% |
| 1/1024/1/3/65/8 | 0.898 | 0.522 | −41.9% | −44.5% ~ −31.1% |
| 1/1024/1/2/256/8 | 2.660 | 1.660 | −37.6% | −44.4% ~ −17.9% |
| 1/1/1/4/128/8（对照，不满足 `query_end>=16`） | 0.003 | 0.003 | 0.0% | 量化噪声 |
| 1/4096/1/1/128/8（对照，`num_q_heads==num_kv_heads`） | 4.260 | 4.340 | +1.9% | −0.7% ~ +7.5% |

- 正确性：`*Attention*` **127/127** 通过，测试零改动。现有 `CPUKernelAttentionSimd` 的 decode 对拍用例**不能区分两条路径**：合成 K 以 19 为周期，全局最大 score 在首块内即可达到，后续块不再抬高最大值，因此不触发重缩放；点积在二进分数输入下精确；两条路径使用同一 `expf`、同一升序累加与独立乘加。临时插桩确认该套件中 Flash Decode 命中 9 次仍逐字节一致，因此本轮的正确性依据是上一节的解析解用例与模型级对拍，而不是这套逐字节门禁。
- **Accepted（本机算子级延迟）。** 符合资格的形状降幅一致且远超同组波动，两个对照组无变化。模型级 Decode logits 已由上一节「FlashDecode 移除逐 head 回放」覆盖：`ONLINE` 在 512 与 2048-token 上对默认两遍路径均满足 `2e-5 + 2e-4 * abs(ref)`，而 `SPLIT` 在 2048-token 第三步有 1 项超限（最大容差占用 104.98%）。本轮只接入 `RunFlashDecode<1>`，`RunFlashDecode<>` 保持单测与 benchmark 直接调用。

## Prefill 与 Flash-Decoding 共享 QK 和在线 softmax 状态更新

- `ComputeBlockScores` 共用 64-key 块的 QK GEMM 和 score 缩放。`UpdateOnlineSoftmaxState` 共用块内最大值和在线重缩放。Prefill 使用原有的块内向量 exp，Decode 将标量 `expf`、按 key 升序累加指数和及双 head 的 V 累加留在同一个循环。两轮尝试将 Decode 的标量 exp 提前写回 score 缓冲，第二轮中 513、2049-key 注册 Decode 的配对中位耗时均增加约 8.3%，因此恢复了原循环。
- A 为 `73045fbb`，B 为同一提交加 `candidate.patch`。两侧均为本机 WSL2、GCC 14.2、Release、FP32 AVX2/FMA。同一 benchmark 可执行文件通过 `LD_LIBRARY_PATH` 加载两版共享库，固定 guest CPU 2。以下数据为已准备、已绑定 Attention 的 CPU 时间。每进程三次 repetition，`--benchmark_min_time=0.12s`，一组 A/A、四组交错 A/B。表中为各侧进程中位数，所有形状均为 64 维、9 Q heads、3 KV heads。

| 入口 / Query 行数 / 可见 keys | A / B（µs） | 四组 A/B 范围 | A/A |
|---|---:|---:|---:|
| 注册 Decode / 1 / 16 | 1.48 / 1.65 | +6.36% 至 +61.73% | −7.71% |
| 注册 Decode / 1 / 513 | 42.50 / 38.23 | −23.61% 至 −1.04% | −0.26% |
| 注册 Decode / 1 / 2049 | 170.12 / 163.04 | −8.70% 至 +7.68% | −2.75% |
| 注册 Decode / 1 / 4096 | 355.76 / 329.66 | −27.03% 至 −2.44% | +8.54% |
| SPLIT 直接入口 / 1 / 513 | 39.68 / 38.12 | −10.72% 至 −0.92% | +0.86% |
| SPLIT 直接入口 / 1 / 2049 | 173.85 / 158.30 | −13.90% 至 −5.08% | +10.33% |
| 注册 Prefill / 512 / 512 | 4622.55 / 4556.57 | −6.21% 至 +7.38% | +6.61% |
| 注册 Prefill / 2048 / 2048 | 61671.71 / 61850.49 | −4.82% 至 +5.64% | −9.08% |

- 16、513-key 注册 Decode 以 `--benchmark_min_time=0.30s` 复测同样的 A/A 和四组 A/B。16 keys 为 1.49 / 1.71 µs，四组均变慢，A/A 为 +1.67%。513 keys 为 40.04 / 41.98 µs，四组配对有快有慢，A/A 为 −0.71%。
- FlashDecode、Attention 和 KV 更新相关单测 148 项通过。SmolLM2-135M revision `93efa2f097d58c2a74874c7e644dbc9b0cee75a2`，FP32/O2 packed，使用 `2 + i % 997` 构造 512、2048-token prompt。按各自的基线对照注册 Decode 和通过诊断 hook 运行的 SPLIT。四组各 393,216 项 Decode logits 逐位一致，生成 token 和提交水位一致。
- 采用共享实现。16-key 注册 Decode 有约 0.22 µs 的短上下文开销。Prefill 的配对差值有快有慢，长上下文 Decode 的耗时变化仍受同机波动影响。
- 原始计时、各轮补丁、二进制校验和、模型轨迹和复现命令见 `benchmark-results/operators/attention/20261211T032206Z_73045fbb_desktop-54h5mmi_shared-flash-block/`。

## Flash-Decoding 分片内的加权 V 使用 FMA

- A 与 B 均基于 `73045fbb` 加共享 QK/softmax 的工作树补丁。B 将分片内的加权 V 改为向量 `_mm256_fmadd_ps` 和标量 `std::fma`。反汇编确认单 head 和双 head 的向量主循环和标量尾部均使用 FMA。
- 本机 WSL2、GCC 14.2、Release、FP32 AVX2/FMA。用 `LD_LIBRARY_PATH` 切换库，固定 guest CPU 2。`BenchmarkAttention/F32` 测已准备和绑定的注册 Decode，`DecodeSplitCompute` 直接运行多分片入口。单 query，9 Q heads、3 KV heads，每进程三次 repetition，`--benchmark_min_time=0.12s`，一组 A/A、四组交错 A/B。负百分比表示候选耗时下降。

| 入口 / 可见 keys / head_dim | A / B（µs） | 四组 A/B 范围 | A/A |
|---|---:|---:|---:|
| 注册 / 16 / 64 | 1.54 / 1.53 | −4.68% 至 +5.10% | +4.19% |
| 注册 / 513 / 64 | 37.24 / 37.40 | −3.16% 至 +3.70% | +5.69% |
| 注册 / 2049 / 64 | 150.04 / 152.68 | −1.53% 至 +23.61% | −4.74% |
| 注册 / 4096 / 64 | 319.79 / 326.12 | −2.28% 至 +7.84% | −6.43% |
| 注册 / 513 / 65 | 41.87 / 41.93 | −1.20% 至 +28.86% | −11.87% |
| 注册 / 513 / 128 | 64.37 / 62.22 | −6.35% 至 +10.39% | −2.91% |
| SPLIT / 513 / 64 | 35.83 / 35.43 | −10.92% 至 +8.19% | +62.63% |
| SPLIT / 2049 / 64 | 161.71 / 162.13 | −3.13% 至 +2.90% | +38.82% |

- 初次运行有 5 个注册路径单测在逐字节比较处失败。按已绑定参数调用 `UseFlashDecode` 判断实际路径，将对应有限输出改为已有的 `1e-5 + 1e-4 * abs(ref)` 容差。padding 和回退路径继续逐字节检查。调整后 FlashDecode、Attention 和 KV 更新相关单测 148 项通过，相消、分片边界和非有限值用例通过。
- SmolLM2-135M revision `93efa2f097d58c2a74874c7e644dbc9b0cee75a2` 使用 FP32/O2 packed，prompt 长度为 512、2048，内容为 `2 + i % 997`。注册 Decode 和 SPLIT 各自对照改动前的路径，每组 393,216 项 Decode logits 均满足 `2e-5 + 2e-4 * abs(ref)`。注册路径最大绝对差为 `1.81e-5`，最大容差占用 57.41%。SPLIT 最大绝对差为 `2.77e-5`，最大容差占用 78.28%。四组 argmax、生成 token 和 KV 水位一致。
- 采用 FMA 统一 Flash-Decoding 向量和标量尾部的乘加语义。配对耗时有快有慢，尚未测得稳定的延迟收益。完整补丁、构建校验和、计时和模型对照见 `benchmark-results/operators/attention/20261211T043638Z_73045fbb_desktop-54h5mmi_flash-decode-value-fma/`。

### 删除向量权重副本

以上节 FMA 候选为基线，复测注册 Decode 的 16、2049 keys 及 SPLIT 的 2049 keys。沿用同一构建配置、CPU 绑定和四组 A/B。三种形状的配对中位变化分别为 +0.33%、−5.09%、−1.50%，均低于对应 A/A 的绝对差值。反汇编确认单、双 head 的权重广播都在维度循环外，20 项 FlashDecode 和 SIMD Attention 单测通过。补丁、计时和反汇编见 `benchmark-results/operators/attention/20261211T045009Z_73045fbb_desktop-54h5mmi_flash-decode-scalar-weights/`。

### 跨分片输出归约使用 FMA

以删除向量权重副本后的实现为基线，将跨分片输出向量的累加改为 `_mm256_fmadd_ps`，标量尾部使用 `std::fma`。反汇编确认单、双 head 及 `ONLINE`、`SPLIT` 都生成向量和标量 FMA。148 项相关单测通过，包含多分片相消和维度尾部。

沿用单 query、64 维、9 Q heads、3 KV heads 的基准形状和四组 A/B。注册 Decode 的 16、2049 keys 和 SPLIT 的 2049 keys 的配对中位变化分别为 +2.47%、−0.38%、−4.68%，均处于相应的 A/A 波动范围内。

SmolLM2-135M 使用 2048-token prompt，沿用上节模型配置与验证过程。注册 Decode 的 393,216 项 logits 与基线逐位一致。SPLIT 的同等数量 logits 均在模型容差内，最大绝对差 `2.29e-5`，最大容差占用 60.48%。两条路径的生成 token 和 KV 水位均一致。补丁、校验和、计时、反汇编和模型对照见 `benchmark-results/operators/attention/20261211T062442Z_73045fbb_desktop-54h5mmi_flash-decode-merge-fma/`。
