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
