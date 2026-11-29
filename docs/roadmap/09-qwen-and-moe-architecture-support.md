# Qwen 与 MoE 模型架构支持方案

- **状态**: Draft
- **版本**: 1.4
- **日期**: 2026-10-19
- **最近更新**: 2026-11-28
- **产品边界**: [当前产品 PRD](../product.md)；本提案规划扩展模型支持范围，保留 CPU-only、单进程、单请求、同步、Token IDs I/O、静态连续 KV
- **架构边界**: [AGENTS.md](../../AGENTS.md) §2.1
- **关联计划**: [06 系统能力路线图](06-system-capability-evolution-roadmap.md)、[07 ExecutableModel 准备入口](07-executable-model-preparation.md)、[08 KV/Attention 演进](08-kv-cache-and-attention-capability-evolution.md)
- **算子工作流**: [算子开发与优化工作流](../guides/operator-development-workflow.md)
- **关联模块**: model / operators / graph / compiler / execution / backend / runtime / inference

本提案是待实施方案，不代表 Qwen、后续模型家族、MoE 或官方 BF16 checkpoint 已可执行。下文类型、算子与接口名称标为“拟新增”的均为设计名称；实施时须检查当前代码和测试，不能将本文当作已实现 API。

## 1. 现状分析

### 1.1 结论与实施主线

Qwen 是模型家族，MoE 是 FFN 结构；支持 MoE 不以先支持多个 Dense 家族为条件。推荐以 Qwen3 为首个纵向目标：

```text
公共配置、逻辑权重与绑定合同
        ├── Qwen3 Dense：Attention / 独立 head_dim / QK norm ──┐
        ├── MoE 语义与 reference kernel ──────────────────────┤
        └── 专家 bank / 多 packed bindings / workspace ──────┤
                                                           ↓
                                            Qwen3 MoE 端到端集成
                                                           ↓
                                            部署 dtype 与生产性能

其他 Dense 家族与第二个 MoE 家族：按需求并行或后续适配，不是上述主线的前置。
```

先验证 Qwen3 Dense 是建立数值基线、隔离 Attention 与 MoE 错误的交付选择；MoE 算子和准备链可以并行开发。部署不要求依次完成全部家族，也不要求先完成 INT8/INT4 才能证明 F32 架构正确性。

按当前源码，通用加载、编译、模型准备、同步 Session、资源预算和 HF 数值对照设施已具备，建议启动 M0。M1 以 `F32 + O1/plain` 交付 Qwen3 Dense 的首个纵向基线，M4 以 `F32 + O2/packed` 验收 tiny Qwen3 MoE。M2/M3 在 M0 冻结 MoE selector、packing 和 workspace 合同后推进，M4 汇合 M1/M2/M3 的退出证据。实现开始时先验证当前构建与回归基线。所有新增家族工作包均待实施。

### 1.2 源码基线与证据边界

下表以 2026-11-17 的静态源码核对为基线，2026-11-28 补核 selector 与 packing。源码、现有测试和历史记录分别说明当前实现与验证范围。Qwen/MoE 的实施状态见 §4.1。

| 当前事实 | 源码依据 | 必须补齐的能力 |
|---|---|---|
| `ParseModelArchitecture` 只接受 `llama`；Qwen/MoE 枚举预留，构图只分派 Llama | [识别](../../src/model/model_architecture.cpp)、[枚举](../../include/aethermind/model/model_architecture.h)、[dispatch](../../src/model/build_model_graph.cpp) | 明确家族识别、兼容性校验与 per-family builder |
| HF config 已解析 `sliding_window`，缺失/null 表示 full attention，显式窗口仍拒绝；尚无逐层 attention/FFN、专家及家族窗口开关规范化 | [配置](../../include/aethermind/model/formats/hf/hf_model_config.h)、[parser](../../src/model/formats/hf/hf_directory_reader.cpp)、[validator](../../src/model/formats/hf/hf_model_validator.cpp) | 补齐行为字段、缺失/非法值表示与家族规范化，保留未支持窗口的拒绝行为 |
| validator 强制 `head_dim=hidden/heads`，Q/O 方阵，无条件拒绝 MoE 权重 | [validator](../../src/model/formats/hf/hf_model_validator.cpp) | 正确的投影 shape 与家族权重 schema |
| `ResolvedModelWeights` 只有 Dense FFN，无 bias、QK norm、专家集合 | [结构](../../include/aethermind/model/resolved_model_weights.h)、[resolver](../../src/model/formats/hf/hf_tensor_resolver.cpp) | typed 权重结构和完整角色解析 |
| validator 已将 activation 限定为 `silu`，与 Llama 的 `SiluMul` 构图一致 | [validator](../../src/model/formats/hf/hf_model_validator.cpp)、[builder](../../src/model/llama_dense_graph_builder.cpp)、[拒绝测试](../../tests/unit/model/test_hf_model_validator.cpp) | 保持该准入边界；其他激活按家族单独贯通与验收 |
| `QkvLinear` 仍拒绝 bias；现有 C++ Llama 路径已有 FP32、显式 F16/BF16→FP32 转换与 W16/A32，retained-W16 可选择 F16/BF16 KV；CLI/C ABI 继续 strict FP32 | [QkvLinear](../../src/operators/ops/qkv_linear_op.cpp)、[权重策略](../../src/inference/model_execution_policy.cpp)、[Load/Prepare](../../src/inference/executable_model.cpp)、[PRD 能力边界](../product.md#14-当前能力与验证状态) | 新增 bias 合同；现有精度设施逐家族复用和验收，不能自动扩展到 Qwen/MoE |
| 权重准入、FP32 转换和 raw storage 统计仍逐项遍历 Dense 权重；Norm 分类不含 Q/K norm | [准入](../../src/inference/model_execution_policy.cpp)、[转换](../../src/model/weight/raw_weight_fp32_conversion.cpp)、[统计](../../src/model/weight/raw_weight_storage_usage.cpp) | 扩展逻辑权重时同步覆盖新角色、Dense/MoE variant、转换 scope 与 owner 去重 |
| RMSNorm 已支持沿最后一维归一化；Reshape 已有语义推导，尚无 CPU registered/prepared 执行路径 | [RMSNorm inference](../../src/operators/ops/rmsnorm_op.cpp)、[CPU RMSNorm](../../src/backend/cpu/kernels/rmsnorm/rmsnorm_entry.cpp)、[Reshape inference](../../src/operators/ops/reshape_op.cpp) | 复用 RMSNorm，补齐 contiguous Reshape reference 与真实执行证据 |
| `DeriveSelectorDTypes` 要求参与推导的 activation 输入同 dtype，activation 输出也同 dtype | [推导](../../src/operators/operator_inference.cpp)、[lowering](../../src/compiler/graph_lowering.cpp)、[plan 校验](../../src/execution/execution_plan_builder.cpp) | 明确 F32 计算端口和 Int64 路由索引各自的 selector 与语义校验职责 |
| packed lowered step 必须恰好一个 weight；请求构建在首个 weight 后停止 | [lowered validator](../../src/compiler/lowered_graph.cpp)、[request builder](../../src/compiler/weight_packing_request_builder.cpp) | 按语义端口关联多 packed artifacts |
| `O1/plain` 禁用 packing，`O2/packed` 将每个带 weight 端口的节点标记为 packed，CPU backend 按 op 与 selector 查询单个 recipe | [preset](../../src/inference/inference_options.cpp)、[lowering](../../src/compiler/graph_lowering.cpp)、[CPU backend](../../src/backend/cpu/cpu_backend.cpp) | 明确 MoE 首版 preset，贯通逐端口 recipe 查询、尺寸规划、打包与执行绑定 |
| `ExecutionStep` 持单个 packed artifact；workspace planner 对各 step 求和 | [plan](../../include/aethermind/execution/execution_plan.h)、[planner](../../src/runtime/workspace_planner.cpp) | 多权重 ownership 与有界 scratch 复用 |
| `Backend::PrepareKernel` 不接收 concrete shape，CPU prepare 返回默认空 workspace；plan 构建时已计算并冻结 workspace layout | [Backend 接口](../../include/aethermind/backend/backend.h)、[CPU prepare](../../src/backend/cpu/cpu_backend.cpp)、[plan builder](../../src/execution/execution_plan_builder.cpp) | 在现有 binding specialization 中补齐 shape-dependent scratch，而非在 kernel 内分配 |
| 已有 `PlanExecutionBindings` / `ExecutionBindingPlan` / `MaterializeExecutionBindings`：先只读规划 concrete metadata 与 activation bytes，再分配 activation 和构建 params；尚未规划 shape-dependent workspace | [接口](../../include/aethermind/execution/execution_bindings.h)、[实现](../../src/execution/execution_bindings.cpp) | 在只读规划阶段加入 scratch query/layout，将同一结果移交 prepared bindings |
| 已有模型/packed/KV/workspace/request payload 限额和 `InferenceSession::PlanResources`；Session 的 workspace 查询、限额检查与分配仍读取 plan 总量 | [模型预算](../../src/inference/executable_model.cpp)、[Session](../../src/inference/inference_session.cpp)、[预算口径](../guides/resource-budgeting.md) | 同步迁移资源查询、预算检查和实际分配；继续在 tensor payload 分配前拒绝超限 |
| Session 按 Llama builder 的输入顺序绑定 token/position；Prefill/Decode 当前共用一个 immutable plan | [I/O 合同](../../src/inference/inference_internal.h)、[Session](../../src/inference/inference_session.cpp)、[ExecutableModel](../../include/aethermind/inference/executable_model.h) | 统一 decoder 输入输出 ABI，并保持模型准备与请求 specialization 的区别 |
| 已有固定版本 HF Llama 的 teacher-forcing logits/KV 与独立 greedy 生成对照，尚无 Qwen3 Dense/MoE oracle | [fixture 合同](../../tests/fixtures/inference_numerical/README.md)、[生成器](../../tools/generate_llama_numerical_reference.py)、[生产路径测试](../../tests/unit/inference/test_hf_fixed_trajectory.cpp) | 复用资产与数值校验机制，新增 Qwen fixture、逐层/router 对照和独立验收 |

### 1.3 与产品及其他计划的关系

PRD 当前仍限定 Llama Dense，并排除 MoE。本提案记录用户要求的范围扩展；进入实现时同步修订 PRD 的模型矩阵和验收范围，交付时只把已通过相应证据门禁的组合标记为支持。本次文档化不把 PRD 的现状改写为已经交付。

06 保留通用 correctness、physical planning、量化和发布路线，本提案负责多架构/MoE 的具体依赖与集成；07 的 `ExecutableModel::Prepare` 仍是唯一生产准备入口；08 继续负责 KV 物理状态、提交权威、Attention 优化及资源预算。MoE 不要求 Paged KV、服务化、GPU 或专家并行。

[10 上层 Runtime 组装提案](10-upper-level-runtime-assembly.md) 对应的当前 Llama 产品入口、CLI/C ABI 和对象生命周期已有实现，本提案复用现有入口。模型只 Load/Compile/Prepare 一次，请求在冷路径 plan/materialize；workspace Buffer 继续归请求，不移入 RuntimeBuilder 或工具层。

[11 FP16/BF16 执行提案](11-fp16-bf16-execution-support.md) 的已有转换、W16/A32 与 KV16 设施可按合同复用。它们的 Llama 实现或验证不等于 Qwen/MoE 支持；本提案首版仍冻结 FP32 架构基线，后续精度扩展逐组合验收。

## 2. 目标架构

### 2.1 模块职责

| 模块 | 本次扩展职责 | 保持的边界 |
|---|---|---|
| model | HF 配置规范化、家族识别、权重 schema/resolver、per-family 构图 | Loader 不构图、resolve kernel 或 prepack |
| operators | BiasAdd、RouterTopK、RoutedSwiGLU 的端口、typed params、dtype/shape/数值合同与 serde | 不表达 CPU 分桶、tile、workspace 或 packed layout |
| graph | semantic builder、binding 与合法 rewrite | 不依赖 backend，不把 grouped GEMM 当作前端模型语义 |
| compiler | 组合 semantic pipeline，lowering 和多 weight requests | 不查询 registry 或选择实际 kernel |
| execution | 按端口绑定 artifacts；在 PlanExecutionBindings 中规划 concrete tensor 与每步 workspace，再 materialize 和校验执行资源 | 同一 layout 从 ExecutionBindingPlan 移交 PreparedExecutionBindings；public header 不 include compiler；不接管专家 packing 算法 |
| backend | reference/optimized kernels、bank layout、`Backend::PackWeights`、shape-to-scratch query | 不读取 HF 配置或 Graph IR；query 不读取运行时路由数据 |
| runtime | 通用 scratch 规划、资源聚合 | 不解析 MoE，也不依赖 graph/compiler/execution |
| inference | 编排 recipe、packing、plan、统一 decoder I/O、请求 specialization 与 workspace Buffer 所有权 | 不另设第二套模型准备/执行入口；不承担 scratch 大小算法 |
| kv_cache | 保持现有静态物理存储与 session view | 不承担路由或 MoE 状态；提交仍由完整 plan transaction 控制 |

### 2.2 核心不变量

1. `ParseModelArchitecture` 是家族判定唯一权威；`BuildModelGraph` 是 HF 到 semantic graph 的唯一 dispatch 入口。
2. `LoadedModel` 仍只拥有 config、resolved raw weights/backing storage；加载成功不等于可构图或可执行。
3. Qwen2 与 Qwen3 的规范化规则明确区分；不使用一个含大量隐式默认值的通用 Qwen 模板。
4. 每层 FFN 使用 Dense/MoE typed variant；每个专家与投影都有确定的逻辑身份。
5. Graph 权重 shape 表达真实数学维度；bank binding 不携带物理 packing 信息。
6. 路由是运行时数据，plan 拓扑保持固定；每个 token 的 K 个选中专家均参与计算。
7. Decode 稳态不做堆分配、registry lookup、shape inference、repack 或按路由重新编译。
8. MoE kernel 不自行提交 KV；完整 plan 成功后才发布 watermark，失败不发布。
9. 架构、checkpoint 表示、activation/weight/KV dtype、packing 与执行证据分别记录。
10. immutable plan 冻结已 resolve 的 kernel 和准备回调；每次 specialization 只规划一次最终 workspace layout，由 ExecutionBindingPlan 持有并移交 PreparedExecutionBindings，Buffer 归 Session 请求。
11. family builder 遵守统一 decoder I/O ABI；相同 dtype/rank 不能证明 token 与 position 的角色未互换，须由构图合同和集成证据保证。
12. 权重准入、角色解析、转换与存储统计覆盖同一组实际逻辑权重；新增 Q/K norm、bias、router 或专家时，不能遗漏任何消费者，也不能重复计入共享 backing。
13. 资源查询、有限预算检查和实际 materialization 消费同一规划结果；shape/scratch 规划只读元数据，不读取 tensor payload、不创建 tensor Buffer、不构建 prepared kernel params。

### 2.3 支持矩阵与范围

| 目标 | HF model_type | 主要差异 | 推荐位置 |
|---|---|---|---|
| Qwen3 Dense | `qwen3` | 独立 head_dim、head-wise Q/K RMSNorm、GQA、RoPE | 主线首个 Dense 基线 |
| Qwen3 MoE | `qwen3_moe` | Router/TopK、专家 bank、归一化开关、逐层 Dense/MoE | 主线首个 MoE 集成 |
| Qwen2/2.5 Dense | `qwen2` | Q/K/V bias、家族默认值、tied embeddings、可选滑窗 | 可并行适配 |
| Mixtral | `mixtral` | 权重命名、其路由及 attention 合同 | 通用 MoE 闭环后适配 |
| Qwen2 MoE | `qwen2_moe` | routed experts 外的 sigmoid-gated shared expert | shared expert 支路补齐后适配 |

主线 M0–M4 首版仅接受规范化后全层 full causal attention、SwiGLU FFN、已验证 RoPE 算法。启用滑窗的 checkpoint 明确拒绝；滑窗语义由后续独立工作包设计，不将 full attention 当作替代。后续家族需要的 activation、normalization 或 mask 扩展按 §3.8、§4.3 单独验收，不自动扩大主线支持合同。

Qwen3-Next 的 hybrid attention、其他 recurrent state、multimodal、encoder-decoder、LoRA 和分布式专家并行不纳入本提案。MoE routing 的 TopK 与生成阶段的 top-k sampling 是不同语义，本提案保持原有 greedy 生成边界。

### 2.4 Qwen 之外的家族优先级

选择依据是目标 CPU 部署、现有能力复用、可验证的架构增量和真实用户需求。以下是工程规划判断，不是模型能力排名、适配工时估算或性能结论；支持身份始终落实到具体 checkpoint 和部署 dtype。

| 家族/目标版本 | 建议优先级 | 支持价值 | 主要新增能力与准入条件 |
|---|---|---|---|
| Mistral，先选 Mistral-7B-v0.3 | 优先兼容扩展 | 验证 Llama 类 decoder 的跨家族复用 | 官方配置为 `model_type=mistral`、`sliding_window=null`；核对 resolver、RoPE、GQA 与输出；其他版本逐一判断有效窗口 |
| SmolLM3，先选官方 3B 文本模型 | 优先兼容扩展 | 检验逐层 position-encoding policy，并提供较小真实模型目标 | `model_type=smollm3`，full attention 中混合 RoPE/NoPE 层；增加 typed per-layer policy，保持 causal 与 KV 合同 |
| Phi，先选 Phi-3/Phi-4-mini 的明确版本 | 优先 CPU 产品候选 | 覆盖不同 checkpoint 表示与小模型部署 | Phi-4-mini 配置使用 `model_type=phi3`；适配 fused QKV/gate-up、partial RoPE、LongRoPE，按版本检查 attention 与缩放语义 |
| Gemma，先锁定一个文本变体 | 应规划，依赖单独语义工作包 | 扩大 Dense Transformer 的结构覆盖 | normalization 参数化、activation、attention scaling、local/global attention；选定版本逐项冻结，不承诺整个 Gemma 品牌或视觉路径 |
| Mixtral | 通用 MoE 闭环后候选 | 验证专家计算、packing 和绑定能否跨家族复用 | 命名、路由归一化与目标 attention 合同；完整专家权重和内存预算单独验收 |
| OLMoE，先选 OLMoE-1B-7B-0924-SFT | 第二个 MoE 验证候选 | 验证与 Qwen3 不同的路由及 norm 合同 | E=64、K=8、`norm_topk_prob=false`；Q/K RMSNorm 沿投影宽度，而非逐 head；检查目标配置的 QKV clipping 等字段 |

上述版本及语义的一手依据见 §7。Mistral 的其他版本、Ministral 文本骨干按实际 `model_type` 和结构另行核对，不能从一个 Mistral checkpoint 推导整个品牌已兼容。

实施上保留三条可独立推进的分支：低增量兼容线（Llama 验收、Mistral、SmolLM3）、CPU 产品扩展线（Phi、语义门禁具备后的 Gemma）、MoE 通用性线（Qwen3 MoE 后从 Mixtral/OLMoE 中先选一个）。分支之间只按实际能力依赖排序，不要求全部 Dense 家族完成后才实现 MoE。

### 2.5 品牌名称与实际架构的区别

| 兼容性验收目标 | 官方配置中的实际底座 | 接入方式 |
|---|---|---|
| SmolLM2-1.7B-Instruct | `model_type=llama`、`LlamaForCausalLM` | 纳入 Llama checkpoint/形状/dtype 验收矩阵；不新建 SmolLM2 架构枚举 |
| DeepSeek-R1-Distill-Llama-8B | `model_type=llama`、`LlamaForCausalLM` | 验证其配置、RoPE、权重与生成合同，复用 Llama adapter |
| DeepSeek-R1-Distill-Qwen-7B | `model_type=qwen2`、`Qwen2ForCausalLM` | 纳入 Qwen2 适配与验收；不新建 DeepSeek 蒸馏 builder |

这些目标扩大 checkpoint 兼容性，并不证明新的底座架构已经实现。原生 DeepSeek-V3 的 MLA、DeepSeekMoE 和缓存表示需要独立设计，不能由蒸馏 checkpoint 的通过结果推导；GLM 等其他家族也应由具体模型和部署机器需求驱动立项，本次仅记录候选，不冻结其架构方案。

### 2.6 八项工程改造总览

本次演进保留现有顶层职责与生产入口，按以下八项移除 Llama Dense 的固定假设。总览是实施追踪入口，细节以对应章节为准，避免另建一份重复方案。

| 编号 | 改造 | 主要落点与交付物 | 详细方案 | 工作包 |
|---|---|---|---|---|
| R1 | 统一配置规范化 | model 的 raw HF config→typed decoder/layer 描述；validator/resolver/builder 共用维度、默认值与行为规则 | §3.1 | M0 |
| R2 | 扩展逻辑权重 | bias、Q/K norm、Dense/MoE variant、专家/shared expert；有 owner 的逻辑 slices；准入/转换/存储统计完整遍历 | §3.2 | M0、M3、相应家族适配 |
| R3 | per-family 构图与安全 rewrite | 复用通用 Graph IR，显式表达各家族的 norm、位置编码、attention、FFN；保留 consumer/residual/binding | §3.3、§3.8、§3.9 | M1、D2–D6、M4 |
| R4 | 算子语义与 CPU 执行 | BiasAdd、Reshape、norm/activation/scaling、local attention、RouterTopK/RoutedSwiGLU 的 schema→Infer→kernel 链，含路由索引的混合 dtype selector 规则 | §3.3–3.4、§3.8 | M0、M1、M2、A1、家族工作包 |
| R5 | 多 packed weight 合同 | compiler requests、recipe、ExecutionStep、kernel context 按语义 weight port 关联真实 artifacts | §3.5 | M3 |
| R6 | shape-dependent workspace 冷准备 | descriptor query→ExecutionBindingPlan requirements/layout→资源查询/预算→分配/materialize→PreparedExecutionBindings→context/runner | §3.6 | M3 |
| R7 | 统一 decoder Session 协议 | token/position 的顺序、类型和输出 Argmax 合同；所有 family builder 遵守，Session 不做品牌分支 | §3.10 | M0、M1、M4 |
| R8 | 支持矩阵与生产验收 | checkpoint/dtype/plain-packed/phase/资源/evidence 逐组合登记；完整生产入口 Prefill→多步 Decode 对照 | §3.7、§3.11、§6 | 全部工作包，部署增量归 M5 |

M1 在 R1/R2/R7 的 Dense 合同就绪后推进。M0 同期冻结 R4 的混合 dtype selector 与 R5/R6 的接口边界，供 M2/M3 使用。三条工作线共用现有 Graph IR、模型准备和执行体系。

## 3. 方案与备选

### 3.1 配置规范化与家族 dispatch

在 `model` 内拟新增纯配置规范化 helper，返回 typed decoder/layer 描述，供 validator、resolver 和 family builder 复用；HF 原始字段仍留在 `HfModelConfig`。保持现有 `BuildModelGraph(config, weights, options)` 及默认 options 重载，不把新描述泄漏到 backend。

规范化描述确定 `hidden_size`、Q/KV heads、有效 `head_dim`、各投影 bias、Q/K norm、逐层 attention/FFN、RoPE 及专家参数。validator、resolver、builder 和 inference 的 KV 配置映射使用 model 提供的同一套有效值。`HfModelConfig` 保留字段是否出现的信息，供规范化和字段级诊断使用。

下表固定首版需实现并验收的 Qwen3 规则，依据 Transformers v4.57.1 的配置和模型代码。Qwen2/2.5 在 D2 增加自己的规则与用例。[Qwen3 Dense 配置](https://github.com/huggingface/transformers/blob/v4.57.1/src/transformers/models/qwen3/configuration_qwen3.py#L147-L207) · [Qwen3 MoE 配置](https://github.com/huggingface/transformers/blob/v4.57.1/src/transformers/models/qwen3_moe/configuration_qwen3_moe.py#L161-L225) · [Qwen3 MoE 模型实现](https://github.com/huggingface/transformers/blob/v4.57.1/src/transformers/models/qwen3_moe/modeling_qwen3_moe.py#L113-L137)

| 字段或行为 | Qwen3 Dense | Qwen3 MoE | 首版准入与验证 |
|---|---|---|---|
| `head_dim` | 缺省取 `128` | 缺省按 `H / Nq` 推导，要求整除 | 显式正整数优先。显式 `null`、`0`、负数及错误类型均拒绝。用 `H=1024, Nq=16` 验证缺省时分别得到 `128` 和 `64`，并对照投影、RoPE 与 KV geometry |
| `attention_bias` | 缺省为 `false` | 缺省为 `false` | M1/M4 接受缺省或显式 `false`。显式 `true` 要求 Q/K/V/O bias 的完整执行合同，首版在配置阶段拒绝 |
| attention 窗口 | `use_sliding_window` 缺省为 `false`。若 `layer_types` 缺省或为 `null`，有效窗口存在时仅从零基 `max_window_layers` 起生成滑窗层，`max_window_layers` 缺省为 `28` | `use_sliding_window` 缺省为 `false`。v4.57.1 的该家族按全局窗口选择 mask | 关闭开关时原始正窗口值可以保留。校验显式 `layer_types`。任一规范化层需要滑窗、字段冲突或值非法时给出字段级拒绝诊断 |
| `decoder_sparse_step` / `mlp_only_layers` | 全层 Dense | `decoder_sparse_step` 缺省取 `1`，须为正整数。`mlp_only_layers` 缺省或为 `null` 时取空列表，索引从零开始 | 仅当 `E > 0`、`(layer_idx + 1) % decoder_sparse_step == 0` 且该层未在 `mlp_only_layers` 中时选 MoE。用 4 层、`step=2`、`mlp_only_layers=[1]` 验证仅 `layer_idx=3` 为 MoE |
| `norm_topk_prob` | 不适用 | 缺省为 `false`，30B-A3B 显式为 `true` | 以布尔值解析，两条分支各自对拍 |

- 扩展 `ModelArchitecture`，明确区分 Qwen2/Qwen3 Dense 和目标 MoE 家族；已有枚举值不随意重排。
- `model_type` 识别家族；`architectures` 存在时校验其与受支持任务/家族相容，冲突给出字段级错误。复用同一识别结果，尽早在读取大权重前拒绝不支持家族。
- 对可选数值区分缺失、null 和显式非法值；不把显式 0 当成默认值。
- 解析 `use_sliding_window`、`sliding_window`、`max_window_layers`、`layer_types` 等相关字段，按具体家族规则规范化；Qwen2.5 中非空窗口字段与关闭开关可以同时存在，不能只检查原始窗口值。
- Qwen2 的 Q/K/V bias 按其架构规定，不能因 config 未提供 `attention_bias` 就推断为无 bias。
- MoE 解析 `num_experts`、`num_experts_per_tok`、`moe_intermediate_size`、`norm_topk_prob`、`decoder_sparse_step`、`mlp_only_layers`；dense 与 expert intermediate size 独立校验，专家宽度允许小于 hidden。
- 已知未支持的行为或量化格式明确拒绝；无关 metadata 继续跳过。eval 下禁用 dropout，训练 aux loss/jitter 元数据不直接等同于推理能力缺口。
- 维持已实现的 `silu` 准入与固定 SwiGLU 构图的一致性；其他激活只有在完成对应图与执行实现后再开放。

当前家族数量使用显式 switch 和 per-family adapter 足够，不引入插件注册系统。共享 block helpers 只复用已相同的计算结构，不通过猜测 tensor 名称判定架构。

### 3.2 逻辑权重、binding 与 ownership

拟将 `DecoderLayerRawWeights` 的单个 Dense MLP 扩展为下列结构，具体命名在实施时确定：

```text
DecoderLayerRawWeights
  norm
  attention
    q/k/v/o weights
    optional q/k/v/o biases
    optional q_norm/k_norm weights
  ffn: variant<DenseFFNWeights, MoEFFNWeights>

MoEFFNWeights
  router weight
  experts[expert_id]: gate/up/down
  optional shared_expert
  optional shared_expert_gate
```

validator/resolver 按实际层类型检查所需 tensor，不能继续要求 MoE 层具备 Dense gate/up/down。检查 expert ID 连续性、缺失/重复/多余权重、投影方向、dtype 和字节数；bias/norm 等角色同步贯通 `ParameterSlot` 映射、诊断、绑定校验与 resolver。

现有 `model_execution_policy.cpp` 的 required-role 列表、`raw_weight_fp32_conversion.cpp` 的 `CollectViews` 和 `raw_weight_storage_usage.cpp` 的遍历均绑定旧 Dense 结构。R2 的迁移范围必须包含这些消费者：

- 在 model 内提供覆盖实际层 variant 的逻辑权重遍历 helper，携带角色、layer/expert 身份及 Norm 分类；const/mutable 访问保持同一规则，优先作为私有共享 helper，不建立通用 capability registry。
- inference 的 source/prepared dtype 准入按实际层角色检查，MoE FFN 要求其 router/experts 而非 Dense gate/up/down，Q/K norm 与 bias 不得漏验；保持策略判断归 inference、逻辑权重枚举归 model 的边界。
- 显式 FP32 conversion 覆盖全部待转换 slices；retained-W16 的 Norm-only scope 包含 Q/K norm，bias/router/expert 的 dtype 规则在对应精度工作包中冻结，未验收组合明确拒绝。
- storage usage 继续按 RawStorage owner 去重，处理 tied weights、专家 slices 与重叠来源；保留已知 owned/mapped/external footprint 和未知 footprint 的原有语义，新增权重不能被当作零字节。

上述完整性属于 M0/R2 与 M3 的基础合同；Q/K norm 的 FP32 准入和统计随 M1 交付，专家部分随 M3/M4 交付。M5 负责新增精度组合，不能承担补救 FP32 路径漏检或漏计的职责。

专家 bank 的拟新增 binding 表达“当前 decoder layer 的某个专家投影集合”，expert 按 ID 排序。整个 bank 的 E 和维度以 `TensorSpec` 为权威；如需单专家绑定，在 typed binding 中显式记录 expert index，不通过 debug name 解析身份。

对独立二维专家 tensor 直接保留 `RawWeightView`；对连续三维来源按 expert 切成二维 slices。每个 slice 保留原 `RawStorage` 的 shared ownership，并严格验证 offset/bytes 溢出与范围。

M4 冻结官方 30B-A3B 索引使用的逐专家二维命名和切片合同，并用同表示的 tiny checkpoint 验收。fused 三维表示按固定来源和 revision 单独登记，在启用前用独立 fixture 证明与二维表示的逻辑权重及输出等价。[官方权重索引](https://huggingface.co/Qwen/Qwen3-30B-A3B/blob/main/model.safetensors.index.json)

对 `[E, 2I, H]` fused gate/up 来源，逐 expert 切出 `[I,H]` gate 和 up。跨 expert 的 gate 区域不是一个连续 `[E,I,H]` raw tensor；当前 `RawWeightView` 没有 stride，禁止伪造连续视图。规范化结果以 slices 集合表示，backend 可直接从这些 components 打包，无需先 stack 一份完整权重。

### 3.3 Dense 路径：独立 head_dim、QK norm 与 bias

有效 `head_dim` 按 §3.1 取值。令 H 为 hidden、Nq/Nkv 为 heads、D 为有效 `head_dim`，权重形状如下。

```text
Q:   [Nq * D, H]       K/V: [Nkv * D, H]
O:   [H, Nq * D]       Qwen3 Q/K norm scales: [D]
```

当 D 显式提供时，不再以 `H % Nq == 0` 或 `Nq*D == H` 作为通用条件；仍验证 heads、D 为正、GQA 可整除及乘积无溢出。官方 Qwen3-0.6B 的 H=1024、Nq=16、D=128，是必须覆盖的非方阵案例。

现有 `MakeKVCacheOptions` 在 `head_dim == 0` 时回退到整除推导。M0 让该入口消费 §3.1 的有效值，并以同一 D 校验 Q/O 投影、K/V 投影、RoPE 与 KV geometry。对 Llama 的已有配置映射跑回归。

Qwen3 的 Q/K norm 使用现有 RMSNorm 语义，图中明确表示：

```text
Q/K Linear → Reshape [T, N, D] → RMSNorm(last dim D) → Reshape [T, N*D] → RoPE
```

Q、K 分别使用自己的 scale，norm 在 RoPE 前计算。首版补齐 contiguous F32 Reshape copy reference 执行路径，验证 numel、dtype、bytes、连续性及独立输出，使用已规划 activation buffer。此方案有额外读写成本，但不引入尚未定义的 activation alias 生命周期。

Qwen2/2.5 的 baseline 拟新增 `BiasAdd(x[...,D], bias[D])`，端口为 activation + weight，输出与 x 同 shape；图先用 `Linear → BiasAdd`。现有 Add 虽有广播推导，其 rhs 角色是 activation，不能直接塞入 bias WeightValue，也不应把 checkpoint 权重伪装成 inline constant。

备选为带 optional bias 的 Linear/QkvLinear schema，或 HeadRmsNorm 复合算子。首版选独立 BiasAdd 与已有 RMSNorm/Reshape，减少对现有语义 ABI 的改写。后续依据 production-path 数据决定 bias epilogue、QK norm fusion 或 view alias；任何 rewrite 必须保留 bias、norm 顺序、consumer 和 residual 语义。

### 3.4 MoE 语义与算子合同

拟新增 `RouterTopK` 与 `RoutedSwiGLU`，router 投影复用普通 Linear。T 表示单请求当前调用的 token 数，E 为专家数，K 为每 token 专家数，I 为 expert intermediate size。

| 算子 | 输入端口顺序 | 输出端口顺序 | 关键 params |
|---|---|---|---|
| RouterTopK | logits `[T,E]` | expert_ids `[T,K]`；routing_weights `[T,K]` | K、norm_topk_prob |
| RoutedSwiGLU | x `[T,H]`；expert_ids；routing_weights；gate `[E,I,H]`；up `[E,I,H]`；down `[E,H,I]` | y `[T,H]` | SwiGLU 语义；维度从 TensorSpec 校验 |

首版 logits、routing_weights、activation 和权重为 F32，expert_ids 为 Int64。RouterTopK 在全部 E 个 logits 上进行数值稳定的 F32 softmax，选取 K 个不同专家；若 `norm_topk_prob=true`，再将选中概率除以其和。若为 false，禁止仅对选中的 logits 做 softmax，否则改变分母。

M0 冻结独立于 shape inference 的 selector dtype 参与规则，由 `OperatorSchema` 声明端口是否参与推导。`expert_ids` 在两个算子中都是图内 activation，保留 `TensorSpec`、Int64 dtype 和 `[T,K]` 约束，也参加 lowering、绑定和运行时值校验。该端口跳过 selector dtype 推导。`RouterTopK` 由 logits 和 routing_weights 分别确定 F32 `act_dtype` 和 F32 `output_dtype`。`RoutedSwiGLU` 由 x 与 routing_weights 确定 F32 `act_dtype`，由 y 确定 F32 `output_dtype`，三个专家 bank 确定 F32 `weight_dtype`。lowering 和 plan 校验共用 `DeriveSelectorDTypes`，现有算子继续使用其既有参与规则。[当前 selector 推导](../../src/operators/operator_inference.cpp) · [plan 校验](../../src/execution/execution_plan_builder.cpp)

```text
Expert_e(x) = Wdown_e * (SiLU(Wgate_e * x) ⊙ (Wup_e * x))
y[t] = sum_j routing_weights[t,j] * Expert_e(x[t]),  e = expert_ids[t,j]
```

冻结 `1 <= K <= E`。RouterTopK 按概率降序输出，平分时按 expert ID 升序，非有限 logits 报错。RoutedSwiGLU 对越界或重复 expert IDs、非有限 routing weights 报错。错误不得导致越界写入或 KV watermark 发布。各算子在 `T=0` 时返回空输出。Session 接受非空 prompt。首版输出与输入独立存储，输出累加使用 F32。

正常路由满足每 token K 次执行、无 token drop。HF 对拍使用无平分 case；平分及非有限值另测本地合同。`norm_topk_prob=false` 的概率和不要求为 1；true 时要求误差范围内为 1。

Qwen3-30B-A3B 的官方配置为 `E=128`、`K=8`、`I=768`、`norm_topk_prob=true`。M4 至少保留一组 `K=8` 且 `E>8` 的 tiny fixture，覆盖存在未选专家时的真实 TopK 行为。

`decoder_sparse_step` 与 `mlp_only_layers` 在前端规范化为逐层 Dense/MoE variant。Qwen2 MoE 的 shared expert 后续表示为普通 FFN 与 `Sigmoid(shared_gate(x))` 的乘法/加法支路，补齐 Sigmoid 执行证据；不把该支路默认加到 Qwen3 MoE。

RoutedSwiGLU 是上述加权和的复合数学语义，分桶、分块、grouped GEMM 属 backend 实现。相比首版就增加动态 Gather/Scatter、变长张量和控制流，这保留了静态输出 shape 与固定 plan。整体 MoEBlock 也是可行备选，但会耦合 router 与专家执行；首版拆为两个算子，便于独立数值对照和复用。

### 3.5 专家 bank packing 与多 packed bindings

保留 gate/up/down 三个真实 WeightValue，logical shape 分别为 `[E,I,H]`、`[E,I,H]`、`[E,H,I]`。新增专家 bank request 语义，由 `Backend::PackWeights` 从顺序明确的 raw components 直接构造 bank；参考布局先使用明确的 F32 expert-major 行主序格式，优化布局再由 backend 定义 tile/panel/padding。

M4 通过现有 `CompilePreset::kO2Packed` 验收 F32 MoE，权重、activation 和 KV 均为 FP32。该 preset 将所有有权重的节点标为 packed，因此首版实际 plan 中的 Embedding、LM head、router Linear、Q/K Norm、混合层 Dense FFN 及融合后的有权重节点都须有可解析的 descriptor 和 recipe。`RouterTopK` 保持无权重，`RoutedSwiGLU` 消费三个 packed bank。`O2/packed` 在这里是编译 preset，reference bank 的交付证据按算子工作流的 O0/O1 和生产接入检查记录。[preset 映射](../../src/inference/inference_options.cpp) · [lowering 规则](../../src/compiler/graph_lowering.cpp)

每个非空 `PackingLayout` 必须对应确定、不可变的字节格式；维度、expert offset、alignment 与大小公式写入 CPU 布局合同。不能复用旧二维 layout ID 表示新 bank，也不能把三维 bank 放宽为普通 Linear 的权重。

当前单 packed weight 限制需作为一个完整工作包解除：

```text
LoweredGraph 结构验证
  → BuildWeightPackingRequests 记录语义 weight 端口及其 source/value/binding
  → inference 按 op、selector、端口查询 backend descriptor 声明的 recipe
  → GetWeightPackingRequirements 按同一端口、components 和 exact recipe 查询尺寸
  → 模型与 packed 字节限额检查 → PackWeights 按同一请求生成 artifact
  → ExecutionPlanBuilder 按 ResolvedKernel 的端口 recipe 合同查找并校验 artifact
  → ExecutionStep 保存端口到 artifact 的映射
  → KernelParamsBuildContext / KernelContext / prepared params
```

使用 schema 的语义 input-port index 关联请求、recipe 和每步绑定。当前 backend 先按 `op_type + selector` 选 descriptor，R5 将该 descriptor 的 recipe 合同扩展为按 weight 端口查询。尺寸查询、打包和 plan 构建分别核对该端口的 exact recipe。artifact identity 保留 source/value/binding/selector/exact recipe，端口到产物的映射归消费 step。每个 bank 独立验证 dtype、shape 和 recipe。plan 保持 artifacts 的稳定只读所有权，prepared metadata 与 kernel 借用产物视图和有稳定 owner 的元数据。[当前 backend 接口](../../include/aethermind/backend/backend.h) · [CPU recipe 查询与校验](../../src/backend/cpu/cpu_backend.cpp)

首版多个 bank 使用同一受支持 dtype，并验证该限制，避免单个 KernelSelector 的 weight_dtype 与实际端口冲突。逐端口不同 dtype/recipe eligibility 只有在显式合同具备后再开放。既有单权重算子作为单元素 binding 集合继续覆盖，不另设平行模型准备入口。

不采用把所有专家、全部投影拼成伪二维 weight 的规避方案；不以 runtime 逐专家调用 `PrepareKernel`/PackWeights 代替模型准备。后续 gate/up 物理组合仍须有明确复合语义与对应布局，不得绕过 logical shape 校验。

### 3.6 静态执行、workspace 与资源预算

#### 3.6.1 静态 plan 与数据路由

plan 步骤固定，expert_ids/counts/offsets 是执行数据。在 binding specialization 获得实际 T 后，计算对该 shape 所有合法路由分布均足够的 scratch 上界，检查 E、K 及全部字节乘积。运行时不因路由分布重新 specialize 图；T 改变时只在请求/阶段冷路径重新准备 bindings。

- **单 token** 使用同一个 `T=1` 路径覆盖 Prefill 与 Decode，直接访问 K 个选中专家并按 RouterTopK 输出顺序累加。scratch query 和执行共用该路径的尺寸规则，从 concrete T 选择，适用于同一个 `kBoth` plan。
- **多 token Prefill** 在 `T>1` 时构建总长 T*K 的索引桶与 E 组 counts/offsets，按 expert ID 升序逐专家分块 gather、FFN、scatter-add，跳过空专家。所有 token 路由到同一组 K 个专家时仍按块执行。
- **scratch**：包括 `O(E+T*K)` 索引、router softmax 临时空间及 `O(C*(H+I))` 分块 activation；不隐式生成 `[E,T,H]` padding 或 `[T,K,H]` 全量专家输出。Router logits `[T,E]` 与其图内 activation 另计，不能从总内存中遗漏。
- **执行数据与参数分离**：prepared params 只缓存 geometry、有稳定 owner 的 tensor/packed 指针与 scratch 内部相对偏移，不能缓存 workspace 基址。counts/路由内容在调用时读取，不能在 cold path 对尚未计算的 logits 预先路由。
- **容量与失败**：以所有 T*K 路由为精确容量，无 capacity-factor/first-K 丢弃策略；内存不足在准备阶段可恢复失败，运行时非法输入报告错误，不截断结果。

逐专家 scatter-add 与单 token 的 TopK 顺序累加都使用 F32。以相同的输入、专家 ID 和路由权重比较多 token 分桶结果与逐 token 结果，按 O0 冻结的 `atol/rtol` 验收累加顺序引起的舍入差异。用同一 `kBoth` plan 分别验证 `T=1` Prefill 和 Decode 选中同一 MoE 路径并得到相同的该算子 scratch requirement。

#### 3.6.2 shape-to-scratch query 与单一 layout 权威

当前 `PrepareKernel(op, selector, params)` 无 concrete shape；CPU prepare 初始化空 workspace，`ExecutionPlanBuilder` 却已经汇总 requirements 并把 offsets/layout 冻结到 plan。仅在 MoE params builder 中计算 T*K 并不能改变已分配的 workspace，必须贯通准备合同。

当前 binding specialization 已拆为 `PlanExecutionBindings` / `ExecutionBindingPlan` / `MaterializeExecutionBindings`；`PrepareExecutionBindings` 是规划后直接物化的便捷入口。推荐将 workspace query 加入已有只读规划阶段，使预算检查发生在 activation/workspace Buffer 分配之前：

```text
ExecutableModel::Prepare / ExecutionPlanBuilder
  → 按 descriptor resolve kernel，冻结 attrs、params builder、workspace query
  → 一个 immutable plan，不提前假设当前请求的 T

PlanExecutionBindings(plan, actual external tensor metadata)
  → 推导并验证 concrete shapes / strides / constraints
  → 以 concrete 元数据、attrs、packed descriptor 元数据查询每步 scratch requirement
  → runtime 的通用 planner 计算 offsets/layout
  → ExecutionBindingPlan 持有 activation 规划及 workspace requirements/layout
  → 不分配 tensor Buffer、不构建 kernel params、不读取 tensor payload

Session 请求
  → 规划 Prefill 及需要时的 T=1 Decode，查询资源并检查限额
  → 按同一规划结果分配/复用请求 workspace Buffer
  → MaterializeExecutionBindings 消费 binding plan，分配 activation、构建 params
  → 同一 requirements/layout 随 metadata 移交 PreparedExecutionBindings
  → 将 prepared bindings 移入 ExecutionContext；context 借用请求 arena 与 KV view
  → LayerRunner 从 prepared bindings 取每步 requirement 后执行
```

拟新增 query 由 backend descriptor 提供，随已 resolve 的 kernel 一次性冻结；只依赖 shape/dtype/stride、冻结的参数和 packed descriptor 元数据，不要求 activation 已分配，不读取权重/activation/路由内容，不访问 registry。没有 shape-dependent scratch 的既有 kernel，以其明确的固定 requirement（包括零字节）参与同一规划路径；缺失接口不能被解释成 MoE 无 scratch 需求。

职责和迁移范围如下：

| 对象/模块 | 拟承担的职责 | 约束 |
|---|---|---|
| KernelDef / ResolvedKernel | 冻结 sizing callback、固定元数据和静态 requirement 合同 | query 对同一元数据结果确定；部署容量不混入 semantic OpParams |
| ExecutionBindingPlan | 只读规划 concrete metadata、activation 与 workspace requirements/layout，暴露资源大小供查询和预算检查 | 不创建 tensor Buffer 或 kernel params；拒绝错误 plan identity、空/已移走对象 |
| PreparedExecutionBindings | materialize 时接收同一 requirements/layout，保持 metadata 堆稳定 | 不重算尺寸或偏移；与 plan identity、step 和 concrete shapes 相容，move 后借用仍有效 |
| runtime workspace planner | 通用 checked bytes/alignment/offset 与窄 lifetime 复用 | 不依赖 execution 或理解 MoE |
| Session / RequestResources | 通过 binding plan 查询/检查资源，拥有实际 workspace Buffer，按同一 layout 分配/复用并处理 OOM | 不自行实现 scratch 尺寸公式；无活动借用时才替换存储 |
| ExecutionContext | 按现有合同拥有移入的 PreparedExecutionBindings，借用请求 arena 与 KV view，校验 arena 能满足 prepared layout | context 清理时释放其 bindings/activation，不释放请求拥有的 workspace 或 KV reservation |
| LayerRunner | 从 context 拥有的 prepared bindings 读取每步 requirement 并绑定对应切片 | 不从旧 plan offset 推导实际分配，也不延长 scratch 的合法访问期 |

相应迁移 `ExecutionPlan::total_workspace_bytes`/step offsets 的实际执行用途、`InferenceSession::PlanResources`、Generate 的 workspace/request cap 检查与分配，以及 `ExecutionContext::Create` 和 `LayerRunner::RunStep` 的 workspace 来源。layout 只有一次计算和连续的所有权移交，不能留下 immutable plan、binding plan 与 prepared bindings 三套相互竞争的最终尺寸或偏移。

untrusted plan 调用方提供的 resource assertions 仍须按 backend 的固定/shape-query 合同校验，不能覆盖真实需求；按 shape 可判定的容量不足或算术溢出在规划阶段报错。实际路由中的非法 ID 等执行数据错误由 kernel 校验并报告，不要求冷路径读取尚未计算的路由内容。

备选是在模型准备时传入独立的 execution capacity bound，例如最大 prompt tokens，按上界冻结 plan scratch；它需要新增部署配置和超限拒绝路径，且不等同于 KV context limit。首版选择上述 binding specialization，避免无实际请求形状时预留模型全部 context 的 MoE scratch，不同时引入两套准备模式。

#### 3.6.3 Session 的阶段准备顺序

当前有限 request cap 路径已在 materialize 前规划 Prefill/Decode activation，但 workspace 大小仍从 immutable plan 读取。迁移后统一为 `plan required phases → check budgets → allocate workspace → materialize phase → Create context`。Prefill 使用实际 prompt 长度；`max_new_tokens > 1` 时另规划 T=1 Decode；保留零生成请求的现有短路合同。

令 Wp/Wd 为各阶段规划的 workspace bytes，Ap/Ad 为 activation bytes。沿用当前请求 Buffer 所有权，一次按 `max(Wp, Wd)` 和两阶段最大 alignment 分配 workspace，并按 `max(Wp, Wd) + max(Ap, Ad)` checked 计算 request payload；无需 Decode 的请求不计其资源。`PlanResources` 与 Generate 使用同一公式和 execution 规划入口，有限 workspace/request cap 在对应 tensor payload 分配及 KV reservation 前检查。metadata 分配仍允许发生。

Prefill 结束并读取输出后先清理 context/activation，再物化已规划的 Decode；两阶段复用同一 workspace Buffer，进入 Decode loop 前完成 params 构建。已有 `PrepareExecutionBindings` 便捷入口也须委托同一 plan/materialize 实现。任何替换 workspace 存储的低层调用都必须先释放其活动借用。

每步 Decode 继续使用同一 prepared bindings、kernel params 和 workspace，只更新合法输入数据与 KV view；循环内不分配、不 query、不重新 resolve 或 packing。kernel 从当次 `KernelContext` 获得 workspace，不能在 prepared params 中固化该基址。

该设计适用于当前 Prefill/Decode 共用一个 immutable `kBoth` plan，不要求拆两份模型。[10](10-upper-level-runtime-assembly.md) 的“一次准备”指一次 Load/Compile/ExecutableModel::Prepare，并不禁止每请求的两阶段 binding specialization。失败时通过现有请求 RAII 清理 activation、context、workspace 与 reservation，完整 plan 的 KV 发布规则不变。

#### 3.6.4 scratch 复用与总预算

当前 planner 对所有 step scratch 求和。推荐最小扩展为：仅 `lifetime=kPerOperator && reusable=true` 的同步串行 step 共用一块按最大 bytes/最大 alignment 规划的区域；其余 scope 独立。此规划在 ExecutionBindingPlan 阶段应用于该次 requirements，结果随 materialize 移交。合同要求 kernel 返回前完成全部访问，禁止保留 scratch 指针。没有该改动前必须按逐 step 求和计预算，不能宣称已跨层复用；通用 activation liveness 仍属 06 的独立工作。

已有 `ModelLimits`、KV `max_bytes`、Runtime workspace limit、Session request payload limit 与资源查询继续有效，精确口径复用[资源预算指南](../guides/resource-budgeting.md)。M3 必须让 shape-dependent scratch 进入同一查询、限额检查和分配路径，并补溢出、超限与 OOM 证据。`workspace.enable_workspace_manager` 仍未实现，workspace limit 也不等于进程总内存上限。

payload 账本按现有口径统计 owned/mapped/external backing。部署报告另测 raw mmap 驻留、raw/packed 重叠、全部 activation、scratch、静态 KV、元数据和准备峰值 RSS。官方 30B-A3B 权重索引记录 `61,064,245,248` 字节。按 BF16 权重全部拓宽估算，FP32 raw 权重约 `113.74 GiB`。若按 §3.5 为 48 层各保留三组行主序 FP32 专家 bank，额外逻辑 payload 为 `48 × 128 × 3 × 768 × 2048 × 4` 字节，即 `108 GiB`。两项估算用于选择部署目标，实际 RSS 取决于 backing 驻留和准备阶段的重叠。完整模型按 §6.4 的独立门禁验收。[官方配置](https://huggingface.co/Qwen/Qwen3-30B-A3B/blob/main/config.json) · [官方权重索引](https://huggingface.co/Qwen/Qwen3-30B-A3B/blob/main/model.safetensors.index.json)

### 3.7 dtype 与量化的独立纵向闭环

M1 和 M4 使用已经存为 F32 的 checkpoint，activation、weights 和 KV 均为 F32，并用固定版本 HF F32 oracle 验收。真实 Qwen 的 F32 导出记录来源 revision、实际 tensor 转换与产物校验值。运行时 `kConvertToFp32` 当前要求 `O1/plain`，`O2/packed` 上的精度扩展与官方 BF16 checkpoint 直读归 M5 验收。[当前权重策略](../../include/aethermind/inference/executable_model.h)

已有 `WeightPolicy::kConvertToFp32` 与 retained-F16/BF16 W16/A32 policy，后者在 Llama 路径只转换 Norm，KV 默认 F32、可显式选 F16/BF16。新家族复用时必须先贯通 §3.2 的完整权重遍历；现有转换、Linear 或 KV16 kernel 不证明 Q/K norm、Reshape、router 和专家链已支持相同精度。CLI/C ABI 继续 strict FP32，其他 policy 的产品开放另行验收。

BF16/FP16 权重、activation、KV 分别列入 capability matrix。复用转换时继续明确其时机、所有权、计算精度与峰值内存；retained-W16、KV16 与 A16 各有独立的数值及执行门禁。INT8/INT4 选择具体 scheme 后完整贯通 metadata、scale/zero-point/group size、bank slices、binding、packing、kernel 与数值验收；不把 `allow_quantized_tensors` 当作执行支持。

### 3.8 后续家族的具体适配边界

#### 3.8.1 Mistral 与 SmolLM3：复用通用 decoder

Mistral-7B-v0.3 作为首个无滑窗目标，仍需完成家族识别、配置默认值、tensor schema 与完整推理对照。结构接近 Llama 仅说明可以复用 block helpers，不构成直接把 `mistral` 字符串映射为 Llama 且跳过家族校验的理由。

SmolLM3 在前端将 `no_rope_layers`/interval 等字段规范化为逐层 RoPE/NoPE policy，依照所固定官方实现解释数组值，避免根据字段名称猜测布尔方向。NoPE 层跳过 Q/K 旋转，仍执行 causal attention 和 KV append，缓存该层未旋转的 K；绝对位置、layer 顺序和完整 plan 提交规则保持一致。图中明确保留这种层差异，不让 kernel 读取品牌名称决定是否旋转。

#### 3.8.2 Phi：checkpoint 融合表示与 RoPE

按明确 Phi 版本适配 fused QKV 和 gate-up：model resolver 将来源 tensor 解析成具有正确 Q/K/V、Gate/Up 边界和顺序的逻辑 slices，保留 backing owner；这些来源布局不等于 backend packed layout。后续优化图仍可按现有语义复合 binding 重新组合，由 backend 完成物理打包，不为 HF 融合文件建立第二套 Linear 执行体系。

partial RoPE 验证 rotary dimension 与 head_dim 的关系、配对方式和未旋转维度；LongRoPE 复用已存在的算法基础，但单独对照目标版本的 short/long factors、原始上下文长度、位置与长度选择规则。不能只因解析了 LongRoPE 枚举就开放长上下文支持；通过配置、位置边界、Prefill/Decode 数值和 KV 对照后再标记对应组合。

Phi-4-mini-instruct 配置显式给出 `sliding_window=262144` 和 `max_position_embeddings=131072`。Transformers v4.57.1 的 Phi3 路径据此选择滑窗 mask。令 W 为窗口长度，p 为从零开始的绝对 query 位置。当 `p < context_limit <= 131072` 时，滑窗可见 key 下界 `max(0, p - W + 1)` 始终为零。D5 在固定 revision 上验证这一等价区间，以及 Prefill、多步 Decode 和上下文上限的结果，再在该区间使用 full causal。窗口会在声明区间内截断历史的目标依赖 A1。[官方配置](https://huggingface.co/microsoft/Phi-4-mini-instruct/blob/main/config.json) · [HF Phi3 mask 选择](https://github.com/huggingface/transformers/blob/v4.57.1/src/transformers/models/phi3/modeling_phi3.py#L348-L359) · [HF 滑窗边界](https://github.com/huggingface/transformers/blob/v4.57.1/src/transformers/masking_utils.py#L66-L81)
#### 3.8.3 Gemma：文本路径与局部注意力

先锁定一个文本变体及 revision，逐项确定 norm 公式及 scale 表示、activation/GELU 变体、embedding/logit 缩放、attention scaling、QK norm 与逐层 local/global mask。只有目标版本实际启用的语义进入其图；不把 Gemma 各代差异折叠成一个品牌开关，也不以 Qwen SwiGLU 模板替代不同激活。

滑窗正确性首版可保留完整静态连续 KV，在 operators 中定义 typed local causal attention 合同，由 kernel 按每个 query 的绝对位置应用读取范围/mask。若规范化窗口长度 W 包含当前 token，则 query 位置 p 的可见 key 范围为 `[max(0,p-W+1), p]`；从原始模型字段到 W 的转换必须按固定 oracle 确认。Prefill 的每个 query 分别限窗，Decode 依据当前绝对位置限窗，global 层继续使用全部已提交历史及当前合法 append。

该方案不要求 ring cache、Paged KV 或淘汰历史 token，也不减少静态 KV 预留字节；窗口语义与物理存储优化分别验收。position 不能按窗口取模后传给 RoPE。相关 KV owner、水位发布与资源合同继续由 08 负责，本工作包只扩展算子及读取语义。启用这些能力前，主线的 unsupported-window 拒绝行为保持有效。

#### 3.8.4 Mixtral/OLMoE：第二个 MoE 家族

Qwen3 MoE 闭环后先从 Mixtral、OLMoE 中选一个，检验 RouterTopK、RoutedSwiGLU、bank packing、多 packed bindings 和静态 workspace 的跨家族复用，避免同时新增多个未经验证的 adapter。Mixtral 优先验证其命名、选中概率归一化与 attention 合同；OLMoE 优先验证 `norm_topk_prob=false` 和完整投影宽度的 Q/K norm。

OLMoE 的 Q scale 对应 Q 投影宽度，K scale 对应 KV 投影宽度；前端应在 reshape 拆 head 前沿投影最后一维做 RMSNorm，不能复用 Qwen3 的逐 head `[D]` scale 路径。归一化轴与 scale shape 由 typed 家族合同确定，底层可复用 RMSNorm。目标配置中非空 `clip_qkv` 等额外行为必须实现并验证或明确拒绝。

第二个 MoE 家族的通过证据应同时包含至少一个真实 checkpoint 与可再生成 tiny fixture；激活参数少不代表完整专家权重少，不能以“1B activated”替代 OLMoE 全部专家的内存预算。

### 3.9 per-family builder 与 semantic rewrite 的改造范围

保留 `BuildModelGraph` dispatch，新增家族 builder，并将真实相同的 projection/residual/FFN 基础构图抽为 model 私有 helpers。每个 builder 根据规范化描述显式安排 norm、RoPE/NoPE、attention、activation、Dense/MoE FFN 与额外缩放，不在通用 Attention kernel 内解释品牌或 checkpoint 名称。

Graph 的 node/value/edge、layer-scoped weight/state、GraphRewriteSession/PassManager 可继续使用；不同层节点数量或顺序不要求重写通用 IR。现有 Llama builder 内固定 block node count 的检查只适用于自身实现，不得升级成跨家族图不变量。新角色和参数需扩展 semantic payload/validator，但不把 backend/workspace/ISA 内容放入 Graph IR。

rewrite 按实际算子语义匹配。QKV 投影融合可以保留后续 BiasAdd consumer；Q/K norm 的位置和归一化范围必须保持；GELU 等激活不能被改写为 SiLU；Gate/Up binding、residual flow 和层边界均须在图优化前后对照。首版允许未融合的正确路径，性能融合在数值和生产路径基线之后开展。

### 3.10 统一 decoder Session I/O 合同

当前 `ValidatePlanContract` 与私有注释将输入协议归于 Llama：两个 rank-1 Int64 输入按位置解释为 token_ids/position_ids，唯一模型输出为 Argmax token。新增家族仍属于同一 decoder-only Token IDs 产品边界，优先将其明确为所有 family builder 到 Session 的共同语义 ABI：

| 位置/角色 | 首版合同 |
|---|---|
| `model_inputs[0]` | token_ids，Int64 `[T]` |
| `model_inputs[1]` | 绝对 position_ids，Int64 `[T]`，与 token 数量一致 |
| 唯一 model output | greedy Argmax 后的 Int64 token IDs `[T]`；Session 沿用当前 Prefill 末 token 与 Decode 输出处理 |

model 私有 input/output 构图 helper 固定顺序，各 family builder 使用同一 helper；更新 Session 合同命名与测试，不在 Generate 中加入品牌分支。该协议保持当前唯一输出 Argmax 的拓扑要求；MoE 的 RouterTopK 不通过另一个对外 Argmax 输出改变协议。

两个输入的 dtype/rank 相同，当前 runtime 校验不能识别语义互换；不得声称形状检查已证明角色正确。通过 builder 合同检查、token/position 数据显著不同及非零绝对位置的集成用例验证绑定正确。将来只有在具体目标要求可变输入顺序或其他任务输出时，再考虑 typed role metadata 并贯通 lowering，而非现在引入任意 I/O 系统。

`InferenceSession` 继续只编排同步生成、请求资源与失败清理；MoE、norm、RoPE 和 mask 由图/算子执行，KV 仅由完整 plan transaction 发布。模型准备仍经 `ExecutableModel::Prepare`，不存在每家族独立 Session 或第二生产入口。

### 3.11 支持矩阵与可执行能力真值

在既有文档/测试能力矩阵中至少登记：家族与具体 variant、checkpoint revision/表示、activation/weight/KV dtype、plain/packed 路径及 recipe、支持 phase/shape/context 范围、实际资源限制和证据位置。状态区分待验证、明确拒绝与已验收；枚举存在、Loader 接受或 Infer 成功均不自动更新为可执行。

| 拟验收组合 | 编译 preset 与精度 | 验收范围 | 状态 |
|---|---|---|---|
| M1 Qwen3 Dense | `O1/plain`，F32 weights/activation/KV | tiny HF 架构基线，具体真实 checkpoint 独立登记 | 待验证 |
| M4 Qwen3 MoE | `O2/packed`，F32 weights/activation/KV | 逐专家二维来源，纯 MoE 与混合层 tiny fixtures，三个 packed bank | 待验证 |
| M5 完整 Qwen3-30B-A3B | 按具体 checkpoint、preset 与 dtype 冻结 | 固定目标机器和上下文上限，逐组合通过 §6.4 的部署门禁 | 待选型、待验证 |

“已验收”须关联可复现的 Load→Compile→Prepare→Prefill→多步 Decode 命令、commit/build、golden/fixture manifest 与误差结果。单 kernel、单层 tiny graph、完整 tiny 模型和真实 checkpoint 的证据分层记录，不互相替代；所有新增路径均检查现有 Llama 支持组合的回归。

部署 dtype 依 §3.7 逐组合贯通；矩阵用于报告真值与测试缺口，不另造一个与 operator schema/kernel descriptor 相互漂移的通用 capability 注册系统。失败应在 load/compile/prepare 的相应边界给出明确诊断，不在首次 token 执行时才发现已知缺少 kernel 或 binding。

## 4. 实施步骤

### 4.1 工作包与依赖

| 工作包 | 范围与主要落点 | 前置 | 退出证据 | 状态 |
|---|---|---|---|---|
| M0 公共前端合同 | 配置规范化、typed layer/FFN、逻辑权重遍历及消费者、统一 decoder I/O，冻结 MoE 混合 dtype selector、多端口 recipe 与 plan/query/materialize 接口 | 实现前记录当前 Llama 回归基线 | 家族配置默认值及拒绝用例、权重角色及统计完整性、Llama 回归，明确 R1/R2/R4/R5/R6/R7 合同及拟支持矩阵 | 可启动，待实施 |
| M1 Qwen3 Dense 基线 | `F32 + O1/plain`，per-family builder、独立 head_dim、Q/K norm、Reshape reference 与统一 I/O | M0 的 Dense 前端、权重和 I/O 合同落地 | 真实 CpuBackend 经生产入口完成 tiny Qwen3 Prefill→多步 Decode 的逐层/logits/KV 对照，包含 `Nq*D != H`，统一 I/O 通过 | 待实施 |
| M2 MoE semantic/reference | RouterTopK、RoutedSwiGLU 的 schema/params/Infer/serde、混合 dtype selector 与独立 F32 reference | M0 相关合同冻结，prepared 路径与 M3 汇合 | O0/O1、K=1/2/8 与不均匀路由。M3 就绪后经最小图真实 lowering、plan 校验、绑定和执行，核对 descriptor、输出与错误传播 | 待实施，可与 M1/M3 并行 |
| M3 专家准备与资源 | 逐专家二维 slices/packing、逐端口 recipe/size/pack/bind、专家权重遍历，贯通 workspace 的规划、预算与物化 | M0 接口边界冻结 | 多端口/ownership/布局/统计/溢出/OOM 用例，阶段 specialization、PlanResources 与实际分配一致。迁移数值观测 helper，验证单权重及固定 scratch 回归 | 待实施，可与 M1/M2 并行 |
| M4 Qwen3 MoE 集成 | `F32 + O2/packed`，纯 MoE 与 Dense/MoE 混合层 tiny fixtures，生产准备与 Session 集成 | M1/M2/M3 | §3.5 全部含权重步骤的 descriptor/recipe 校验，§6.3 的 teacher-forcing 与闭环 Generate 对照，单 token 两阶段 scratch 与 Decode 零分配证据 | 待实施 |
| M5 部署与性能 | 按组合复用或扩展转换、W16、KV16，按需引入 A16/量化，验证专家路径和内存优化 | 对应 F32 集成基线，锁定目标 checkpoint、精度和机器预算 | 逐组合通过真实 checkpoint 部署门禁。完整 30B-A3B 按 §6.4 独立验收，性能优化按 O2–O4 记录生产路径与端到端证据 | 待实施 |
| D2 Qwen2/2.5 Dense | QKV bias、BiasAdd、家族默认值、builder 与 fixtures | M0；不依赖 MoE | 自身生产链端到端对照；带 bias 的优化图不丢语义 | 可并行选做 |
| X 后续家族 | §4.3 的其他 Dense 家族、第二个 MoE 家族及 shared expert 分支 | 仅依赖所复用的具体能力 | 每个家族独立 fixture、实际支持矩阵和端到端对照 | 按需求进入 |

M1 是推荐集成顺序，不阻塞 M2/M3 的独立实现；M2 的真实 prepared operator 门禁依赖 M3 资源链，不得用独立算术测试替代。M4 汇合全部生产准备与执行证据。M0–M4 不以完成 D2、Mixtral、滑窗、通用动态 shape 或量化为门禁。M5 不是先做性能再验证正确性；每项 dtype/优化都从已验证基线开始。

启动时先验证最窄相关的 Llama loader/compiler/Prepare/Session、单权重 packing、资源预算与数值对照基线，并记录实际执行范围。Qwen3 Dense 的 `O2/packed` 作为后续独立组合验收。M4 使用 `O2/packed` 的真实 artifacts/bindings 执行 F32 行主序专家 bank。

### 4.2 改动落点与审查单元

1. `model/inference`：修改 HF config/parser/validator、architecture 与现有 weights/resolver；新增 model 内的完整权重遍历并迁移 source/prepared 准入、conversion 和 storage usage 消费者；拟新增 Qwen3 Dense/MoE builder 和必要的共享 normalization helper。
2. `operators/graph` 增加 RouterTopK/RoutedSwiGLU 的 schema、typed OpParams、Infer、serde、graph builder、binding 与 validator。`compiler/execution` 复用同一混合 dtype selector 推导并覆盖真实 lowering 和 plan 校验。BiasAdd 随对应家族工作包验收。
3. `compiler/execution/backend/inference`：将多 packed bindings 作为一条完整合同变更审查，覆盖所有 producer/consumer，保留单权重路径证据。
4. `backend/execution/runtime/inference`：将 sizing query、ExecutionBindingPlan 的只读规划、PlanResources/预算检查、MaterializeExecutionBindings 的所有权移交、通用 planner、Session Buffer 和 context/runner 作为完整合同迁移；不增加第二资源 owner，也不引入线程池或通用异步 allocator。
5. `tests/tools/docs`：复用现有 HF fixture、manifest/checksum、teacher-forcing 与独立 greedy 对照机制，扩展固定版本 Qwen oracle 生成及生产入口测试；算子设计、状态与机器级证据按 O0–O4 工作流归档，更新模型能力矩阵。

工作包可按合同、reference、integration 拆成可构建的小提交，不能在仍无法绑定/执行时先开放 loader 的支持开关。新增/扩展算子遵守 O0–O4；优化记录不堆积在本系统提案中。

### 4.3 后续家族工作包

以下分支不构成 M0–M4 前置，也不扩大其首版 activation/mask 合同。除 fixture 选型外，进入实现前冻结具体 checkpoint/revision、部署 dtype、目标机器预算及数值 oracle。

| 工作包 | 交付范围 | 实际依赖 | 家族退出证据 | 状态 |
|---|---|---|---|---|
| C1 底座兼容性 | Llama 实际 checkpoint、SmolLM2、R1-Distill-Llama；Qwen2 具备后加入 Distill-Qwen | 相应底座、RoPE 与 dtype 的生产链 | 不新增品牌枚举；实际权重、tied/untied head、logits/KV/生成验收 | 按需求进入 |
| D3 Mistral | v0.3 无滑窗目标的 adapter/validator/builder | M0 与通用 Dense 执行基线，不依赖 MoE | 规范化窗口确为关闭、真实配置与完整推理对照 | 可并行选做 |
| D4 SmolLM3 | 逐层 position-encoding policy 与 builder | 通用 Dense 基线、RoPE 与 KV 合同，不依赖 MoE | RoPE/NoPE 混合层、未旋转 K、Prefill/多步 Decode 对照 | 可并行选做 |
| D5 Phi | fused 来源解析、partial/LongRoPE、具体版本和有效窗口策略 | 通用 Dense 基线与目标 RoPE 能力。声明区间内窗口会截断历史时依赖 A1 | fused/分离来源等价，旋转维度、原始上下文边界与 §3.8.2 的窗口等价证据，完整推理 | 可并行选做 |
| A1 local causal attention | typed window/mask、静态完整 KV 上的读取语义 | Attention/KV reference 与 08 的状态合同；不依赖 ring cache | 每 query mask、窗口边界、global/local 混合、失败不发布 | 独立能力包 |
| D6 Gemma 文本 | 一个明确版本的 norm/activation/scaling 与构图 | 目标版本需要的 A1 及其他语义；不要求完成 D3–D5 | 逐层数值、local/global KV 及真实文本 checkpoint，视觉范围不扩展 | 条件式进入 |
| X1 第二 MoE 家族 | Mixtral 或 OLMoE 先选一个 | M4 通用 MoE 集成基线；目标独有 norm/attention 行为 | 不同命名和 router 合同；OLMoE 另验 flat Q/K norm 与不重归一化概率 | 后续优先候选 |
| X2 Qwen2 MoE | 对应 attention adapter、shared expert、Sigmoid 支路 | 通用 MoE 能力、该家族的 Dense/attention 能力与 Sigmoid | routed/shared 输出分别对照后合并，完整生成与资源证据 | 按需求进入 |

“优先”表示候选选择次序，不要求把表格变成串行大项目。D3/D4 可用于快速扩大兼容性，D5/D6 由 CPU 产品需求选择；X1 用来检验 MoE 通用性。Ministral、原生 DeepSeek、GLM 等只有在独立目标与额外架构合同明确后再增加对应工作包。

## 5. 风险与依赖

| 风险 | 影响与处理 |
|---|---|
| 只开放配置/枚举 | 可能加载成功但语义错误；支持声明绑定到 checkpoint/图/准备/执行证据 |
| 公共合同或 ABI 变化 | OpType、OpParams、WeightBinding、kernel context 与 plan 同步修改；已有值不任意重排，序列化/公开 ABI 按仓库版本规则处理 |
| 路由索引与 FP32 混合端口 | 用共享 selector 规则贯通 lowering 和 plan 校验，逐端口测试 Int64 IDs 的 shape、dtype 与值校验 |
| bank slice 或 span 悬空 | 保留 RawStorage 与 artifacts ownership；metadata 堆稳定；测试构建临时对象销毁后的执行与 move 后有效性 |
| 权重消费者仍假定 Dense | 统一遍历实际层 variant；新 norm/bias/router/expert 同步进入准入、转换、binding 和 owner 去重统计，防止错误拒绝、漏转换或漏预算 |
| 路由数值敏感 | 精度或 tie 改变 expert 集合；比较 logits/probabilities/IDs/专家输出，平分单独验合同 |
| 多层 scratch 与 activation 累积 | 窄 scratch 复用不等于 activation liveness；准备预算与实测峰值分别记录 |
| BF16/FP16/量化被过度承诺 | loader 接受 dtype 与 kernel 可执行分别登记；每种部署组合独立闭环 |
| 提前引入并发 | scatter-add、scratch 和 KV transaction 出现 race；首版串行，后续线程化单独设计并通过 TSAN |
| 拷贝与专家访存成本 | Reshape baseline、全专家 packing 可能增加流量/峰值；测 prepared path、端到端、RSS/page faults 后优化，不预设加速倍数 |
| checkpoint/库版本演进 | oracle 固定 Transformers 版本与 checkpoint revision；独立二维和 fused 三维专家表示分别记录与测试 |
| 品牌与底座混淆 | 基于实际 config、权重及语义识别；SmolLM2/蒸馏模型通过不等于新家族或原生 DeepSeek 已支持 |
| 将家族差异误作参数默认值 | RoPE/NoPE、norm axis、GELU 变体和 local mask 明确表达；新能力仅对已验收目标开放 |
| 将滑窗语义等同于存储压缩 | 完整静态 KV 可先保证正确读取，但仍按完整 context 分配；ring/eviction 另立资源方案 |
| 查询/预算/执行 layout 不一致 | ExecutionBindingPlan 只规划一次并向 prepared bindings 移交；PlanResources、Generate、context/runner 同步迁移，不能只新增 callback |
| 规划之前已分配 tensor payload | query 放在只读 PlanExecutionBindings 阶段；有限 workspace/request cap 先于 payload 分配和 KV reservation，metadata 分配另计 |
| workspace 借用失效 | 请求按所需阶段最大 bytes/alignment 分配同一 Buffer，context 清理后切换阶段；存储替换前释放全部借用，params 不缓存基址；覆盖 OOM/move 后执行 |
| 把 I/O 类型校验误作角色证明 | 统一 builder 顺序 ABI，测试 token/position 互换；runtime 的相同 rank/dtype 校验不能证明角色 |
| prepared 门禁与资源链脱节 | M2 reference 可并行，真实 prepared operator 与 M3 汇合后才验收，M4 不跳过该门禁 |

资源预算、workspace reuse 与 06/08 共享基础合同；其完整重构不是本提案的默认前置。若窄实现无法满足目标机器预算，应停止扩大模型支持声明，先完成有证据的资源工作包。

## 6. 验收标准

### 6.1 配置、权重与图

- [ ] model_type/architectures 相容性、缺失/null/显式非法值、未知家族和已知未支持行为有正反例；关闭滑窗与启用滑窗分别验证。
- [ ] Qwen3 Dense/MoE 分别覆盖 `head_dim` 缺省、显式合法值、`null`、`0`、非法值，投影、RoPE 与 KV geometry 使用同一有效 D。覆盖 `Nq*D != H`、`[D]` Q/K norm scale 和 norm 在 RoPE 前的顺序。Qwen2 覆盖 config 缺省时的 QKV bias。
- [ ] MoE 混合层 fixture 覆盖 `step > 1` 和 `mlp_only_layers` 覆盖命中层，逐层对照 Dense/MoE 选择与实际权重角色。
- [ ] expert 数量/ID、router、各投影 shape/方向/dtype/bytes、shared expert、tied embeddings 缺失和冲突可诊断。
- [ ] M4 用与官方索引一致的逐专家二维来源贯通 expert ID、gate/up/down 与 bank。启用 fused 表示前，单独固定来源 revision，对照逻辑权重、切片的 offset/bytes/owner、连续性和执行输出。
- [ ] 权重遍历覆盖 Q/K norm、bias、router、全部专家与已支持的 shared expert；MoE 层不要求 Dense FFN 权重，source/prepared 准入与实际执行角色一致。
- [ ] 对应 policy 的显式 FP32 转换覆盖全部角色/slices，Norm-only scope 包含 Q/K norm；tied/sliced/shared backing 的统计去重正确，未知 footprint 不默认为零，限额能发现新增 owned/packed payload。
- [ ] 图优化前后计算一致；consumer、residual、层边界、bias/norm 和权重 binding 不丢失。

### 6.2 算子、packing 与资源

- [ ] BiasAdd 与 contiguous Reshape 的合法/非法 shape、dtype、zero-size、overflow、连续性和 alias 合同覆盖。
- [ ] RouterTopK 覆盖 K=1/2/8/E、K 非法、平分、极端有限 logits、非有限值拒绝、两类 norm_topk_prob 及概率和。
- [ ] RouterTopK 的 Int64 输出直接连接 RoutedSwiGLU 的 Int64 输入。真实 lowering 和 plan 校验接受预期 F32 selector 与完整端口，拒绝非法的索引 dtype、shape 或 selector。prepared 生产接入验证实际 descriptor、结果和错误传播。
- [ ] RoutedSwiGLU 覆盖空专家、集中路由、全部合法 T*K 路由、非法/重复 IDs、权重校验、F32 reference 对照。
- [ ] 多 packed ports 的缺失/重复/错端口/错 source/错 shape/dtype/recipe 均被拒绝；已有单 packed weight 和 plain 路径回归。
- [ ] M4 的 `O2/packed` plan 中每个带 weight 的步骤都匹配有效 descriptor 与 recipe。各 bank 在 recipe 查询、尺寸查询、模型限额检查、实际 packing 与绑定中使用同一端口身份。
- [ ] bank 布局按精确公式检查 expert offset、padding、alignment、tail 与越界；packed/reference 输出一致。
- [ ] scratch planner 验证可复用区的最大尺寸/对齐、非复用区不重叠、失败不部分提交；kernel 不跨返回保留 scratch。
- [ ] 准备资源上界、OOM、乘积溢出与实际分配一致；Decode 测量边界内无 allocation/lookup/repack。
- [ ] shape-to-scratch query 在 PlanExecutionBindings 中只读元数据，无需 activation Buffer 或路由值，对所有合法路由分布给出足够上界；不同 T 与 T=1 Decode 产生相应 requirements/layout，immutable plan 和已 resolve kernel 不变。
- [ ] `T=1` Prefill 与 Decode 在同一 `kBoth` plan 上使用相同 MoE 路径和 scratch requirement。`T>1` 分桶结果与逐 token 执行按固定 `atol/rtol` 对照，覆盖均匀和集中路由。
- [ ] 固定/零 scratch 的既有 kernel 走同一 prepared layout 权威；untrusted resource assertions 不能覆盖 backend 的实际需求；无回调或接口缺失不默认为 MoE 零 scratch。
- [ ] ExecutionBindingPlan 不创建 tensor Buffer/params；materialize 消费同一 activation/workspace 规划，空/已移走/错误 plan identity 被拒绝，move 后 metadata 和 layout 借用有效。
- [ ] PlanResources、Generate 的 workspace/request cap 与实际分配使用同一规划入口及阶段最大值公式；超限先于对应 tensor payload 分配和 KV reservation，查询不预约 KV、不读取 payload。
- [ ] Session 顺序为 plan required phases→check budgets→allocate workspace→materialize→Create；Prefill context 清理后才物化 Decode，两阶段复用同一 workspace；kernel params 无 workspace 基址，跨阶段、move 和 OOM 清理无悬空或错误 KV 发布。
- [ ] max_new_tokens 为 0/1/多步及 EOS 提前结束保持既有合同；无需 Decode 时不规划其资源，多步请求按所需两阶段上界准入，即使最终提前 EOS 也不绕过预算。
- [ ] Context/LayerRunner 使用 prepared layout 校验和绑定，不再依靠旧 plan offsets/总量；参数与布局准备只在冷路径发生。

### 6.3 生产入口与数值 oracle

每个拟标记支持的组合使用 `ModelLoader → ModelCompiler → ExecutableModel::Prepare` 与真实 CpuBackend。沿用 Llama 数值测试的两个观测入口。[现有数值测试](../../tests/unit/inference/test_hf_fixed_trajectory.cpp)

1. **Teacher-forcing** 使用生产 `ExecutionPlan` 与真实 bindings，由测试侧 `ExecutionContext` 运行固定 token 轨迹，覆盖 Prefill 与至少两个 Decode step，在 context 清理前读取中间值和 KV。M3 将既有观测 helper 的 workspace 分配迁移到 `PlanExecutionBindings` 的阶段 layout，由 `MaterializeExecutionBindings` 消费同一规划。对照 embedding、Q/K norm、RoPE、router logits、softmax 概率、选中专家与权重、单专家结果、加权合并、逐层 hidden、最终 logits 和 KV。[现有观测 helper](../../tests/unit/inference/test_hf_fixed_trajectory_helpers.h)
2. **闭环 greedy** 通过 `InferenceSession::Generate` 读取公开 Token IDs，与独立参考生成轨迹比较，覆盖多个 prompt 长度、Prefill 和至少两个 Decode step、非零绝对位置、context 边界、新请求重复运行与失败恢复。KV watermark 的失败行为由执行路径的故障用例直接断言。

先生成可再生的 tiny HF fixtures，覆盖 Qwen3 Dense、纯 MoE 与混合 Dense/MoE。M4 至少有一组 `K=8`、`E>8` 且 TopK 边界可区分的路由。固定权重、token IDs、Transformers 版本与源码 hash、checkpoint revision/hash、eval/attention 实现、dtype 和全部产物身份。按 dtype、算子、模型规模冻结 `atol/rtol` 并记录 max abs/rel error。[既有数值 fixture 合同](../../tests/fixtures/inference_numerical/README.md)

对 `K<E` 的每个对拍路由行，记录重归一化前全 E softmax 的第 K 与第 K+1 名概率差 `margin = p_K - p_(K+1)`。用该行概率比较的 `atol/rtol` 计算 `delta = max_e(atol + rtol * abs(p_e))`。`margin > 2 * delta` 的行要求 expert ID 集合完全一致，并按 ID 对照选中权重。临近边界的行记录 logits、概率、差值与 ID，平分排序由单独的本地合同测试验证。`K=E` 验证全部 expert IDs 与按 ID 对齐的权重。

§3.11 的支持矩阵分别记录 tiny 架构、真实小模型和完整 30B 证据。真实小模型补充实际 checkpoint、词表及资源行为，完整模型执行 §6.4 的部署门禁。

### 6.4 验证与交付规则

按最窄相关 target/filter 开始，构建与测试命令遵循 [AGENTS.md](../../AGENTS.md) §3–4；受影响配置和 sanitizer 按变更风险运行。并发/同步变更至少验证 TSAN；性能结论必须具有 prepared operator 和生产端到端证据。

性能报告区分 Decode/Prefill、专家分布、T/E/K/H/I、hot/streaming、weight/activation/KV dtype，记录 CPU/ISA、build、commit/dirty、latency、tok/s、峰值内存与原始数据。microbenchmark 仅用于定位，不能代替模型生产路径。

每个里程碑交付时更新 capability matrix 与对应设计，标明未完成的家族/dtype/资源限制。只有已完成的工作包更新实施状态；本提案全部状态目前为待实施。

#### 完整 Qwen3-30B-A3B 部署门禁

- [ ] 选定具体 checkpoint revision、权重表示、入口、CPU preset、权重/activation/KV dtype、目标 CPU/ISA 和可用内存预算，冻结最大 prompt 长度、请求 context 与物理 KV capacity。
- [ ] 按 §3.6.4 和资源预算指南核对模型、packed、KV 和请求 payload 限额。记录转换或导出身份、raw/packed backing、Prepare 峰值及生成时的 RSS，验证目标机器预算内的实际加载、准备与执行。
- [ ] 在声明的区间内通过真实 checkpoint 的 Prefill、多步 Decode、闭环 Generate 与上下文边界对照，记录数值门禁、准备时间、Prefill/Decode 性能及可复现命令。随后在 §3.11 按该组合登记支持。

### 6.5 后续家族的附加门禁

- [ ] 兼容性目标按实际底座路由；SmolLM2/R1-Distill 通过不新增品牌枚举、不扩大原生架构声明。
- [ ] Mistral 无滑窗目标与启用窗口配置分别测试；未经 A1 验收不得将后者当作 full attention 执行。
- [ ] SmolLM3 逐层 RoPE/NoPE 解释与固定官方实现一致，绕过旋转后仍更新并正确读取 KV；混合层的 position/watermark 一致。
- [ ] Phi fused/分离权重得到同一逻辑 Q/K/V 和 Gate/Up，分别对照 slice 偏移、顺序、owner、partial rotary 尾部、LongRoPE factor/长度选择与位置边界。Phi-4-mini 在冻结的 context 上限证明有效窗口覆盖可见历史，并通过 Prefill 与多步 Decode 的 mask、logits 和 KV 对照。会截断历史的目标先通过 A1。
- [ ] Gemma norm 参数化、activation、embedding/logit/attention 缩放逐项与选定版本一致，不被已有 fusion 当作 Qwen/Llama 语义改写。
- [ ] local/global attention 在 Prefill 和多步 Decode 中覆盖窗口前/边界/边界后、非零绝对位置；不读取 causal/window 之外 token，不将 position 取模，完整静态 KV 预算不因 mask 自动缩小。
- [ ] OLMoE 的 Q/K norm 沿投影宽度，与逐 head 归一化的错误实现可被测试区分；`norm_topk_prob=false` 的权重对齐全 E softmax 的选中概率，不强制其和为 1。
- [ ] 新增家族均通过 §6.3 的生产入口与 tiny/真实 checkpoint 两层证据，继续分别记录 dtype、资源和性能；单个版本通过不自动覆盖全家族。

### 6.6 八项改造的追踪与共同门禁

- [ ] R1–R8 均有唯一 owner、对应工作包和证据位置，未实施部分保持 Draft/待验证，不把文档更新当作实现。
- [ ] validator、resolver、builder 对投影维度、缺失/非法值、逐层 norm/position/FFN 使用同一规范化规则，未新增平行默认值逻辑。
- [ ] M0 已冻结权重遍历与各消费者、混合 dtype 端口的 selector 规则、逐端口 recipe/size/pack/bind 和 plan/query/budget/materialize 的接口边界。已有 precision/预算设施按实际能力复用。
- [ ] 不同层节点数合法；优化前后 bias、Q/K norm、activation、consumer/residual 和 weight/state layer identity 保持。
- [ ] 所有 family builder 的输入为 token_ids/position_ids 顺序 ABI，输出遵守 greedy Argmax 合同；非零 position 和不同 token/position 数据可暴露误绑定，Session 不按品牌切换生成逻辑。
- [ ] kernel resolution、packing 与请求 specialization 分离；同一 kBoth 模型不因两阶段 bindings/layout 而重复加载/编译/模型准备。
- [ ] 能力矩阵覆盖具体 checkpoint、dtype、plain/packed、phase/context/shape、资源及 golden/命令/build 证据；加载、构图、kernel 单测、tiny 与真实模型状态分开报告。
- [ ] 本轮相关路径的 Llama 基线、单权重、固定 workspace、生命周期和多步 Decode 回归通过；M2 的真实 prepared 路径在 M3 接通后验收。

## 7. 一手资料与版本约束

以下资料用于核对模型语义与 checkpoint 表示；正式 oracle 必须在 fixture manifest 中固定版本/revision，而不是跟随 main。

- [Qwen3-0.6B 官方配置](https://huggingface.co/Qwen/Qwen3-0.6B/blob/main/config.json)：独立 head_dim、Q/KV heads、tied embeddings。
- [Qwen3-30B-A3B 官方配置](https://huggingface.co/Qwen/Qwen3-30B-A3B/blob/main/config.json)和[权重索引](https://huggingface.co/Qwen/Qwen3-30B-A3B/blob/main/model.safetensors.index.json)给出 E=128、K=8、I=768、路由配置、逐专家二维命名和 checkpoint payload。
- [Qwen2.5-0.5B-Instruct 官方配置](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct/blob/main/config.json)：非空 sliding_window 与关闭开关并存。
- [Transformers v4.57.1 Qwen3](https://github.com/huggingface/transformers/blob/v4.57.1/src/transformers/models/qwen3/modeling_qwen3.py)：Q/K norm 与 RoPE 顺序。
- [Transformers v4.57.1 Qwen2](https://github.com/huggingface/transformers/blob/v4.57.1/src/transformers/models/qwen2/modeling_qwen2.py)：Q/K/V bias 与 O projection。
- [Transformers v4.57.1 Qwen3 MoE](https://github.com/huggingface/transformers/blob/v4.57.1/src/transformers/models/qwen3_moe/modeling_qwen3_moe.py)：路由、归一化及 Dense/MoE 层选择。
- [Transformers main Qwen3 MoE](https://github.com/huggingface/transformers/blob/main/src/transformers/models/qwen3_moe/modeling_qwen3_moe.py)：fused 三维专家表示的适配参考；不作为浮动 oracle。
- [Transformers v4.57.1 Mixtral](https://github.com/huggingface/transformers/blob/v4.57.1/src/transformers/models/mixtral/modeling_mixtral.py)、[Qwen2 MoE](https://github.com/huggingface/transformers/blob/v4.57.1/src/transformers/models/qwen2_moe/modeling_qwen2_moe.py)：后续家族路由和 shared expert 差异。
- [Qwen3-Next 官方文档](https://huggingface.co/docs/transformers/main/en/model_doc/qwen3_next)：hybrid attention 需要单独评估，本提案不承诺覆盖。
- [Mistral-7B-v0.3 官方配置](https://huggingface.co/mistralai/Mistral-7B-v0.3/blob/main/config.json)：`model_type=mistral`、`sliding_window=null` 的首个兼容目标。
- [SmolLM3-3B 官方配置](https://huggingface.co/HuggingFaceTB/SmolLM3-3B/blob/main/config.json)、[官方实现](https://github.com/huggingface/transformers/blob/v4.57.1/src/transformers/models/smollm3/modeling_smollm3.py)：full attention 与逐层 RoPE/NoPE policy。
- [Phi-4-mini 官方配置](https://huggingface.co/microsoft/Phi-4-mini-instruct/blob/main/config.json)、[Transformers v4.57.1 Phi3](https://github.com/huggingface/transformers/blob/v4.57.1/src/transformers/models/phi3/modeling_phi3.py)：phi3 底座、fused 投影、partial RoPE 与 LongRoPE。
- [Gemma3 官方模型卡](https://ai.google.dev/gemma/docs/core/model_card_3)、[Transformers v4.57.1 Gemma3](https://github.com/huggingface/transformers/blob/v4.57.1/src/transformers/models/gemma3/modeling_gemma3.py)：文本/视觉范围及 norm、attention scaling、local/global 差异。
- [OLMoE-1B-7B-0924-SFT 官方配置](https://huggingface.co/allenai/OLMoE-1B-7B-0924-SFT/blob/main/config.json)、[Transformers v4.57.1 OLMoE](https://github.com/huggingface/transformers/blob/v4.57.1/src/transformers/models/olmoe/modeling_olmoe.py)：E/K、未重归一化路由及投影宽度 Q/K norm。
- [SmolLM2 官方配置](https://huggingface.co/HuggingFaceTB/SmolLM2-1.7B-Instruct/blob/main/config.json)、[Distill-Llama 官方配置](https://huggingface.co/deepseek-ai/DeepSeek-R1-Distill-Llama-8B/blob/main/config.json)、[Distill-Qwen 官方配置](https://huggingface.co/deepseek-ai/DeepSeek-R1-Distill-Qwen-7B/blob/main/config.json)：品牌不同但复用 Llama/Qwen 底座的兼容性目标。
- [DeepSeek-V3 官方架构说明](https://huggingface.co/docs/transformers/main/en/model_doc/deepseek_v3)：原生 MLA/DeepSeekMoE 另行设计，蒸馏模型不构成其支持证据。

## 8. 变更记录

| 日期 | 版本 | 变更 |
|---|---|---|
| 2026-10-19 | 1.0 | 建立 Qwen3 Dense→Qwen3 MoE 主线，明确并行工作、家族边界、多 packed bindings、资源预算和端到端门禁；未修改实现 |
| 2026-10-19 | 1.1 | 补充 Mistral/Phi/SmolLM3/Gemma 与 Mixtral/OLMoE 的优先级、底座兼容目标、分支工作包和验收；保留 Qwen3 主线与当前执行边界 |
| 2026-10-20 | 1.2 | 增加 R1–R8 工程改造追踪；明确 binding 冷路径 workspace specialization、统一 decoder I/O、per-family rewrite 与支持矩阵，调整 M2/M3 验收依赖；未修改实现 |
| 2026-11-17 | 1.3 | 按当前源码更新 SiLU/滑窗准入、precision/预算和 HF 对照基线；补齐完整权重遍历的迁移范围；workspace query 接入 PlanExecutionBindings，统一资源查询、预算、materialize 与执行 layout；明确 M0 可启动、FP32/O1 Dense 首交付及后续门禁；仅更新提案，未修改实现或重跑 C++ 验证 |
| 2026-11-28 | 1.4 | 冻结家族默认值、混合 dtype selector 与逐端口 packing 合同，明确 M4 F32/O2 tiny MoE 与 M5 真实 30B 证据。补齐数值观测入口、TopK 边界、单 token scratch 和 Phi 窗口验收。 |
