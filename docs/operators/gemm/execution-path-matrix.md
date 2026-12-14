# GEMM 消费者与执行路径台账（基线 f27c4819）

本页冻结当前 FP32 GEMM 的共享合同、消费者布局与 driver 归属，作为 QKV/GateUp 迁移、MatMul 决策与兼容入口收口的对照基线。所有配对 A/B 以 `f27c4819`（2026-12-14）为参考；基线之后的行为变化必须在本页或单机证据中另记。

## 合同快照

- `GemmArgs` 采用 BLAS 形合同：`layout`、`trans_a`/`trans_b`、`lda`/`ldb`/`ldc`，执行 stride 由访问器派生。调用方通过 `MakeGemmArgsFromStrides` / `MakePackedGemmArgsFromStrides` 从已校验视图构造。
- `IsLeadingDimensionExpressible` 是转换的前置条件：MatMul 在绑定期拒绝不可表达组合（[matmul_entry.cpp](../../../src/backend/cpu/kernels/matmul/matmul_entry.cpp)），Linear 在三处参数构建处检查（[linear_entry.cpp](../../../src/backend/cpu/kernels/linear/linear_entry.cpp)）；逐 batch / 逐调用的转换只有 `AM_DCHECK`。
- `alpha`/`beta` 字段保留，但仅实现 `(1, 0)`；driver 从不读取这两个字段，且 `ValidateGemmArgs` 删除后没有运行时校验。**待清偿债务**：后续要么删除字段，要么在所有路径实现并恢复校验，不能停留在"字段存在但被忽略"的状态。
- 布局选择是纯函数：`SelectF32Avx2RhsContiguity`（K 连续优先；N 连续需 `m>=4 && k>=128 && n>=64`；空尺寸或非单位 A-K / C-N 步长返回 unsupported）。K 连续内部策略由 `PlanF32KContiguousAvx2` 决定，N 连续对齐范围由 `AlignedF32NContiguousColumnsAvx2` 给出，packed-B 由 `PlanPackedB` 决定（均见 [gemm_a32_b32_policy.h](../../../src/backend/cpu/kernels/gemm/gemm_a32_b32_policy.h)）。

## 消费者矩阵

| 消费者 | 布局与步长 | 空维度行为 | 精度路径 | driver 选择时机与入口 |
|---|---|---|---|---|
| prepared Linear（plain） | 权重按 `[N,K]` 视图；A 的 K 与 C 的 N 非单位步长时不可走 AVX2 | `row_count==0` / `out_features==0` / `in_features==0`、短 K（`k<8` 且 `m<=8` 或 `n<16`）落到 reference | FP32 | 绑定期选（[linear_entry.cpp](../../../src/backend/cpu/kernels/linear/linear_entry.cpp)）：reference 条件优先，其次 selector → K/N 专用入口，AVX2 不可用时 scalar；driver 存入 prepared 参数 |
| prepared Linear（packed identity） | identity 布局 `weight_col_stride == 1`，按 K 连续处理 | 同 plain | FP32 | 同 plain；B-panel candidate 走 `BuildLinearF32BpanelArgs` → `RunGemmA32B32PackedB` |
| QKV identity AVX2 | 三个投影各自输出指针与行列 stride；权重 `[N,K]` K 连续 | `row_count==0` 为 no-op；其余维度由参数构建校验 | FP32 | 绑定期按投影选择 `LinearA32W32Driver`（K/N 专用入口或 scalar/reference），执行期直调（[qkv_linear_a32_optimized.cpp](../../../src/backend/cpu/kernels/qkv_linear/qkv_linear_a32_optimized.cpp)） |
| GateUp identity AVX2 | 同上（gate/up 两个投影） | 同上 | FP32 | 同 QKV，绑定期按投影选 driver（[gate_up_linear_a32_optimized.cpp](../../../src/backend/cpu/kernels/gate_up_linear/gate_up_linear_a32_optimized.cpp)） |
| QKV / GateUp packed | 独立 `PackedGemmF32Args`，不参与 plain 布局选择 | 遵循 packed-B 合同 | FP32 | 绑定期选 scan/blocked/reference（`PlanPackedB`）→ `RunGemmA32B32PackedB` |
| QKV / GateUp reference | 逐投影 `[N,K]` 视图 | 空输出为 no-op | FP32 双累加 | 注册的 reference 入口 |
| Attention flash（Prefill/Decode） | Q 每条目 K 连续；K cache 为 token-major 的 K 连续视图 | M/N/K 恒为正，由构造保证 | FP32 | 直接绑定 `RunGemmA32B32RhsKContiguousAvx2`（[attention_a32_kv32_flash_avx2.cpp](../../../src/backend/cpu/kernels/attention/attention_a32_kv32_flash_avx2.cpp)） |
| MatMul | 生产注册 scalar（priority 10，无 ISA 要求）与 AVX2/FMA（priority 20）；F32 reference 函数保留为 oracle，不再注册 | `batch_count/m/n==0` 提前返回；`k==0` 写 `+0.0f` 且不读输入 | FP32 | AVX2：batch 循环前用 selector 选一次 K/N/scalar（[matmul_a32_b32_avx2.cpp](../../../src/backend/cpu/kernels/matmul/matmul_a32_b32_avx2.cpp)）；无 AVX2/FMA 的 host 落 scalar；`IsGemmContractExpressible` 在绑定期守卫（[matmul_entry.cpp](../../../src/backend/cpu/kernels/matmul/matmul_entry.cpp)） |
| A16/B16 | 独立 `GemmA16B16Args` 合同 | 遵循各自合同 | FP16/BF16 reference、AVX2、AVX512 | 与 F32 布局选择解耦 |
| packed-B（Linear/QKV/GateUp） | exact recipe artifact，KC=512 / NR=16 | 遵循 packed-B 合同 | FP32（reference 为双累加） | `PlanPackedB` 在参数构建期选择 scan/blocked/reference |

## 空维度与数值行为

- 空输出（`m == 0` 或 `n == 0`）：no-op，不访问任何指针。
- zero-K（`k == 0`）：写出 `+0.0f`，不读取 A/B；packed-B 与 A16 按各自合同处理。
- Linear 的空维度与短 K 由绑定期 reference 条件兜底；QKV/GateUp 的 packed 路径由 `PackedGemmF32Args` 校验。

## 验证约定

- 配对 A/B 以 `f27c4819` 为基线，独立进程 AB/BA，先采 A/A 量化噪声；性能结论以已注册、已绑定的消费者为准，微基准只用于解释 tile 行为。
- 构建门禁：`AETHERMIND_ENABLE_AVX2=OFF` 配置与 `fixture.cpu_isa_build` 必须通过；ISA 关闭时纯策略单测保持可编译可测。
- 模型级 attention logits 门禁依赖 HF fixture；当前 `tests/fixtures/inference_admission/` 只有 recipe 与 checksums，该门禁视为未执行。

## MatMul 接入决策（Step 3）

- 注册 `cpu::matmul_f32_scalar`（priority 10，无 ISA 要求）与 `cpu::matmul_f32_avx2_fma`（priority 20，AVX2+FMA）；F32 reference 函数保留为数值 oracle，不再注册（A16 reference 注册不变）。
- 选路由注册优先级完成：AVX2+FMA host 走 AVX2（batch 循环前选一次布局），其余 host 走 scalar；`IsGemmContractExpressible` 继续在绑定期拒绝不可表达的 stride 组合。
- 本机微基准（`BM_MatMulA32B32Prepared`，CPU 时间）：`Reference → AVX2` 在 8/1/129/129 K 连续为 55.9 µs → 6.4 µs，4/16/129/65 K 连续为 221.7 µs → 11.8 µs，1/64/256/128 K 连续为 930.5 µs → 42.1 µs；N 连续 4/16/129/65 为 224.9 µs → 13.6 µs。极小的 1/1/3/2 上 AVX2 慢于 reference（17.6 ns vs 12.8 ns），记录为可接受代价。微基准只用于解释 tile 行为，生产路径由解析到的 `Production*` 基准与单测覆盖。

## 后续步骤占位

1. 抽出共享的 Linear 驱动选择 helper，Linear 行为不变。（已完成）
2. QKV/GateUp identity 路径绑定期按投影选 runner，并使专用入口名称显式标出 RHS 连续轴。（已完成）
3. 明确 MatMul 候选的接入或删除决策。（已完成：注册 scalar/AVX2，删除 F32 reference 注册）
4. 按调用关系收敛统一 wrapper。（已完成：生产调用方直接绑定 K/N 专用入口或 scalar/reference；移除 `RunGemmA32B32Avx2` 与无调用方的 `RunLinearF32Avx2Fma`）
5. 清偿 `alpha`/`beta` 合同债务。
