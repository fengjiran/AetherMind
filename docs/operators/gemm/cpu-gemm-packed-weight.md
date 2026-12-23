# CPU GEMM Packed Weight 提案

- **状态**: Proposed
- **版本**: 1.12
- **日期**: 2026-11-27
- **文档定位**: `exact recipe` 与 `packed-B` 阶段（[CPU GEMM 优化方案](cpu-gemm-optimization.md) §7）的具体化设计；只含方案内容，状态与机器级证据不在此维护。
- **产品边界**: [AetherMind 当前产品需求](../../product.md)
- **工作流规范**: [算子开发与优化工作流](../../guides/operator-development-workflow.md)
- **架构基线**: [架构总览](../../architecture.md)
- **关联代码**: `src/backend/cpu/cpu_backend.cpp`、`src/backend/cpu/cpu_packed_weight_layout.cpp`、`src/backend/cpu/kernels/gemm/`、`include/aethermind/backend/cpu/packed_weight_validation.h` / `src/backend/cpu/packed_weight_validation.cpp`（消费侧校验）、`src/compiler/weight_packing_request_builder.cpp`（请求生成）、`src/inference/executable_model.cpp`（recipe 注入与合并）、`include/aethermind/backend/{packing_recipe,packed_weight,resolved_kernel}.h`、`include/aethermind/model/weight/{weight_packing_request,packed_weight_collection}.h`
- **关联测试**: `tests/unit/backend/cpu/kernels/`、`tests/unit/model/weight/test_weight_packing.cpp`、`tests/benchmark/cpu_kernels/`
- **关联 ADR**: 无（exact recipe 合同落地时新建）
- **关联模块**: backend / execution / compiler / model / benchmark

## 1. 结论

把 GEMM 的 B 打包从**每次 Execute 前的运行时成本**迁移为 **model preparation 期一次性成本**（immutable packed weight）。落地后：

- 运行时 B 面板重复打包（每个 `mb` 块重打包一次 `(kb, nb)` 面板）消失，prefill 的 B 面板直接从 artifact 顺序流式消费；
- steady-state 热路径不再执行 B 侧转置打包；A 侧打包与 96KB 栈缓冲保留（packed-B 可省去 32KB `buf_b`）；
- 为后续量化 recipe（`量化与新 ISA` 阶段）铺好合同基座。

打包与消费两侧的合同骨架大多已存在（`PackingRecipe`、`PackedWeight`、`PackedWeightCollection`、`PackedWeightView`、`ResolvedKernel::expected_packing_recipe`）。本方案补四个缺口：① recipe 表达与校验闸口；② recipe 传递链（descriptor → request → artifact）；③ 按 recipe 打包的服务体；④ packed-B 消费 driver。**四个缺口已按 §3 落地**（现状见 §2）：recipe 传递链全通、打包服务体支持 identity 与 `cpu_bpanel_f32_kc512_nr16` 两种 layout、packed-B 消费 driver 与消费侧闸口均已就位；剩余决策项是 bpanel 是否升为默认选择（需 §6 的 benchmark 结论）。生产编排点（model preparation 调用 packing request 生成与执行）由 `PrepareExecutableModel` 承担（[improvement-plan 07](../../roadmap/07-executable-model-preparation.md) M2.4）。

## 2. 现状与缺口

| 环节 | 现状 | 位置 |
|---|---|---|
| recipe 合同 | `PackingRecipe{PackingLayout layout, alignment}`，无 tile 字段；recipe/view/key 共用枚举身份，字符串仅用于诊断 | `include/aethermind/backend/packing_recipe.h`、`include/aethermind/backend/packed_weight.h` |
| 打包服务 | `CpuBackend::PackWeights(op, components, selector, recipe)` 核对 descriptor recipe 后，调用内部 `cpu::internal::PackWeightsWithRecipe` 按显式 recipe 分派 identity/B-panel；identity/B-panel 常量、recipe 和尺寸声明统一在 `cpu_packed_weight_layout.h`，B-panel 尺寸公式在同名 `.cpp`；内部 primitive 不查询 registry，供 backend 与隔离测试/benchmark 复用；单权重使用单元素 components | `src/backend/cpu/cpu_backend_internal.h`、`include/aethermind/backend/cpu/cpu_packed_weight_layout.h`、`src/backend/cpu/cpu_packed_weight_layout.cpp`、`src/backend/cpu/cpu_backend.cpp` |
| 打包 request（生产） | `BuildWeightPackingRequests(lowered, resolved)` 生成请求并令 recipe.layout 为 PackingLayout::kNone；`ResolveWeightPackingRequests` 在准备期查询 descriptor recipe、合并兼容 consumer 并拒绝冲突 | `include/aethermind/model/weight/weight_packing_request.h`、`include/aethermind/compiler/weight_packing_request_builder.h`、`src/inference/executable_model.cpp` |
| 打包 request（legacy） | 已删除（2026-09-23）：`WeightPrepackPlanner::BuildRequests`；唯一生产请求生成入口是 compiler 的 `BuildWeightPackingRequests` | `include/aethermind/compiler/weight_packing_request_builder.h` |
| 打包执行 | `PrepackWeightRequests(backend, requests)` 返回绑定批内 source 的 `StatusOr<PackedWeightCollection>`（失败全有或全无；空批返回未绑定空 store）；要求每条 request 携带显式 recipe（缺失即 `InvalidArgument`），经 `Backend::PackWeights(op, components, selector, recipe)` 抽象执行（model 层不 include 具体 prepacker），并校验产物 `recipe()` 等于 request recipe；key 用 request recipe | `include/aethermind/backend/backend.h`、`src/model/weight/packed_weight_collection.cpp` |
| 存储/定位 | `PackedWeightCollection` + `WeightArtifactKey{source_id, value_index, binding, selector, recipe}`；`Insert` 校验 key↔artifact 的 selector/recipe/对齐/字节数；plan 组装用 `Find(exact_key)`，recipe 取 `ResolvedKernel::expected_packing_recipe`，缺失即 NotFound | `include/aethermind/model/weight/packed_weight_collection.h`、`src/model/weight/packed_weight_collection.cpp`、`src/execution/execution_plan_builder.cpp` |
| resolve 期 recipe | `PrepareKernel` 从 `descriptor->packing_recipe` 填 `ResolvedKernel::expected_packing_recipe`（`cpu_backend.cpp`）；`Backend::GetPackingRecipe(op_type, selector)` 供 prepare 期在无 shape/params 时查询同一 descriptor（复用 `ResolveEligibleDescriptor`）；resolve 期**没有 shape**（`LinearParams {}` 为空，`QkvLinearParams` 只有 q/k/v out_features） | `include/aethermind/backend/resolved_kernel.h`、`include/aethermind/backend/kernel_def.h`、`src/backend/cpu/cpu_backend.cpp` |
| binding 期消费 | `KernelParamsBuildContext::packed_weight`（opaque `PackedWeightView`：data/nbytes/logical dtype+shape/枚举 recipe_layout/alignment）；**无 tile 字段** | `include/aethermind/backend/kernel_types.h` |
| packed 校验闸口 | `ValidateIdentityPackedWeight` 与 `ValidateBPanelF32PackedWeight` 分别是 identity / bpanel 两个 layout 的消费侧闸口 | `include/aethermind/backend/cpu/packed_weight_validation.h`、`src/backend/cpu/packed_weight_validation.cpp` |
| execute 期消费 | `KernelContext::packed_weights` 指针 | `include/aethermind/backend/kernel_context.h` |
| packed 消费者样板 | Linear/QkvLinear/GateUpLinear 各有 identity 与 `cpu_bpanel_f32_kc512_nr16` 两个 packed 变体（bpanel 需 AVX2+FMA，priority 10 低于 identity optimized 的 20，当前选举落 identity）；Qkv/GateUp 的 identity 路径按 q/k/v out_features 行偏移切分 | `src/backend/cpu/kernels/{linear,qkv_linear,gate_up_linear}/*entry.cpp` |
| 打包循环原型 | `BuildGemmBKMajorAvx2`（plain blocked 路径以 `<F32GemmBOperandOps, false>` 实例在运行时执行，kc_len clamp 传入；packed-B driver 直接消费 artifact，不再运行时打包 B） | `src/backend/cpu/kernels/gemm/gemm_avx2_internal.h`、`src/backend/cpu/kernels/gemm/gemm_a32_b32_avx2.cpp` |

四个缺口（§3 设计已全部落地）：

1. **tile 化 recipe 表达与消费侧闸口** → `KernelDef::packing_recipe`（含注册期校验）+ `PackingRecipe` 保持 `{layout, alignment}` 不扩展；identity 与 bpanel 两个消费侧闸口各就位。
2. **recipe 传递链** → `GetPackingRecipe`（复用 `ResolveEligibleDescriptor`）→ 编排层注入 `WeightPackingRequest::recipe` → `PackWeights(..., recipe)` → artifact → key，五处一致（见 §3.5 落地版）。
3. **按 recipe 打包的服务体** → identity 与 `cpu_bpanel_f32_kc512_nr16` 两种 layout 的打包实现。
4. **packed-B 消费 driver** → `gemm_a32_b32_packed_b_reference.cpp` / `gemm_a32_b32_packed_b_avx2.cpp` 与 backend-private `PackedGemmF32Args`。

待决项：bpanel 是否升为默认选择（调整 priority/eligibility，需 §6 的 benchmark 结论）；packed 使能仍是图级全局开关（per-op 使能未做）。

## 3. 详细设计

### 3.1 recipe 表达（缺口 1 之一）

`PackingRecipe` **不扩展、不增加 shape 派生字段**。理由（硬约束）：resolve 期无 shape，kernel 侧永远算不出 `k_panels/k_pad` 之类字段；artifact 侧一旦携带这些字段，`WeightArtifactKey::operator==` 必然不等 → 所有 packed step 在 plan 组装期 `Find` 失败。而这类字段正是 logical N/K 与 tile 常量的纯函数，与"recipe 不重复携带 logical 尺寸、避免双源漂移"的原则也冲突。

立约：

- recipe 保持 `{layout, alignment}`；layout 为 `PackingLayout` 枚举。B-panel 使用 `kCpuBPanelF32Kc512Nr16`，名称明确 KC=512、NR=16，格式固定为 `[K panel][N block][K row][N lane]`，K/N 尾部补零。布局变化必须新增具有明确格式含义的 ID，不使用 V1/V2 等序号；诊断名由 `ToString` 映射为 `cpu_bpanel_f32_kc512_nr16`，不参与身份匹配。AVX2/FMA eligibility 仍由 descriptor 单独表达。
- `nr`/`kc` 是**layout 常量**，由不可变 layout 身份唯一确定，集中在共享契约头 `cpu_packed_weight_layout.h`；不进 recipe struct、不随 shape 自适应。
- panel 数与 pad 由 packer 与 consumer **各自**从 `PackedWeight::logical_shape()` + layout 常量派生；交叉校验用不变式：

```text
packed_nbytes == k_panels * n_blocks * kc * nr * 4
k_panels = ceil(K / kc), n_blocks = ceil(N / nr)   （K/N 取自 logical_shape）
```

即 nbytes 目标是**校验项而非 recipe 字段**，两侧独立推导、以等式互证，recipe 相等性合同不受 shape 影响。

### 3.2 物理布局（v1, AVX2）

与现有 `BuildGemmBKMajorAvx2` / `AccumulateF32TileNx16Avx2<6>` **块内字节布局**逐字节一致；块间遍历顺序不同——packed-B 的运行时消费路径是 `(kb, mb, nb)`（A 面板每 `(kb, mb)` 重打包，B 面板直接按 artifact 顺序读），F32 identity 的运行时 blocked 路径是 `(nb, kb, row)`（B 面板每 `(nb, kb)` 打包一次并覆盖整段 M），artifact 则是 `(k_panels, n_blocks)` 顺序流。仅把打包时机从运行时移到准备期：

```text
B 逻辑 [N, K]（权重 [out, in]）
  → 按 K 面板切 k_panels 段（每段 kc 行，尾段 pad 0）
     每个 K 面板内：n_blocks 个转置块依次排列
       块 (pk, nb) = buf[kk][col], kk∈[0,kc), col∈[0,nr)   // 即 buf_b[kk*nr+col]
```

- 每个面板块起始 64B 对齐，块大小 `kc*nr*4`。
- 放大率公式（pad 贷方）：`ceil(N/nr)*nr/N × ceil(K/kc)*kc/K`。逐项数值表见 §4 第 1 条；**K 侧对非整除 K 是固定成本**（kc 是 layout 常量）。
- 尾面板 pad 0 的作用只有两点：统一块 stride（消费侧 B 读永不越 artifact 边界）、消去消费端的 K 尾分支前提。它**不**消除输出侧 tail 处理（见 §3.3）。

### 3.3 tail 处理（修正稿）

pad-0 满 tile **不等于**"kernel 永不做 tail 分支"。三类 tail 分别立约：

- **K 尾（A 侧读）**：K 循环按 binding 期计算的 `kc_len = min(kc, K - pk*kc)` clamp——每面板一次常量、非 per-element 分支。不得读满 kc 而越过该面板的 K 边界（末面板满宽读取会越出该行 `lhs` 尾部，末行会越出 tensor）。
- **N 尾（输出列）**：`AccumulateF32TileNx16Avx2<6>` 无条件写 16 列，`output_m_stride == n` 时写满会污染下一行（末行越界写出）。处理三选一（driver 内部实现选择）：masked/partial column store 写末块；NR<16 列变体（窄块）；N 尾交由 compatible packed driver（见 §3.6）。
- **M 尾（输出行）**：`m % 2 != 0` 的底部行不能用满 6/4/2 行 microkernel，复用 §3.4 scan driver 的 MR∈{1..8} 广播变体（MR=余数行数）或交 compatible driver。

今天 blocked 路径的 M/N 尾复用不打包直连小 M 微核（3×4/2×4/1×4）消费 plain B（`args.rhs + n_full*rhs_n_stride`），packed-only artifact 下该回退路径不存在——**这是 packed-B 相对 plain 路径的合同收窄，必须在 §3.6 逐条列出**，不能依赖"顺手复用"。

### 3.4 打包与消费 primitive（缺口 3、4）

**打包侧（已落地）**：`cpu_backend.cpp` 内部 `cpu::internal::PackWeightsWithRecipe` 按**显式 recipe** 分派——identity 字节拷贝与 `cpu_bpanel_f32_kc512_nr16`（复用 `CpuBPanelF32Kc512Nr16ElementIndex` 布局契约 + pad 处理，常量与字节尺寸不变式在 `cpu_packed_weight_layout.h/.cpp`）；`CpuBackend::PackWeights(op, components, selector, recipe)` 校验 recipe 后调用该内部 primitive，生产布局选择以 `GetPackingRecipe` 为准；隔离测试/benchmark 可直接调用内部函数，不引入 registry 查询。单个 identity 组件支持任意合法 rank，但必须连续；多个组件仍要求 rank-2、相同 dtype 和 feature count。直接使用 identity 的测试通过 `CpuIdentityPackingRecipe()` 显式指定布局。

**消费侧（已落地）**：backend-private `PackedGemmF32Args`（POD：packed 指针 + 切片描述 + logical N/K + tile 常量与 k_panels/n_blocks，**不得整体嵌入 `PackingRecipe`**——params 受 arena 硬约束，见 §4 第 3 条）与三个 driver（`gemm_a32_b32_packed_b_reference.cpp` / `gemm_a32_b32_packed_b_avx2.cpp`，分发入口 `RunGemmA32B32PackedB`）：

| Driver | 形状 | 行为 |
|---|---|---|
| `RunGemmA32B32PackedBScan` | M 小（decode/skinny） | Nx16 tile 的 MR∈{1..8} 广播变体：每个 `kk` 取该行 A 标量广播、加载 16 宽连续 B 向量、FMA 进 16 个累加器（沿 N 向量化、**无水平归约**）；M=1 即 MR=1。不做"沿 K 向量化 + 归纳"形态——bpanel 下同列相邻 K 元素间隔 `nr*4=64B`，K 向量化会丢掉 B 读顺序化的全部收益 |
| `RunGemmA32B32PackedBBlocked` | M 大（prefill） | 现有 `RunKContigPackBMicroPanelDriverAvx2` 去掉 `BuildGemmBKMajorAvx2`，按 `(k_panels, n_blocks)` 直接消费；M 块内按 6/4/2 行分解 |
| `RunGemmA32B32PackedBReference` | 兼容 fallback / 测试对照 | 标量消费 packed 布局；与 double oracle 对比时按 layout 常量 unpad 视角求和 |

数值合同：packed 布局只是数据搬移 + 零填充，乘加次序与累加路数不变。验收容差沿用现有测试口径：绝对误差 `2.0e-4 + 2.0e-5*sqrt(k)` **或**相对误差 `2.0e-4`（见 `tests/unit/backend/cpu/kernels/test_cpu_gemm_avx2.cpp`）。pad 只在末面板尾部追加 `+0.0` 项，累加次序不变，结果与未 pad 逐 bit 相同——唯一例外是 `-0.0 + 0.0 → +0.0` 的符号位变化（写 bit-exact 断言时注意）。

### 3.5 recipe 传递链（缺口 2，已落地）

生产链路（`BuildWeightPackingRequests` 是唯一生产 request 来源）：

```text
KernelDef  ── 新增 .packing_recipe 字段（packed descriptor 声明其精确 recipe）
      │ backend 提供不依赖 OpParams 的 recipe 查询入口
      │   （不能复用 PrepareKernel：QkvLinear 的 metadata_builder 消费 params，
      │    packing request 不带 params；且 compiler 不得依赖 backend）
      │ 由持有 Backend 的编排层调用，注入
WeightPackingRequest  ── 新增 .recipe 字段
      │ PrepackWeightRequests(backend, requests) 返回 store，按 req.recipe 调用
Backend::PackWeights(op, components, selector, recipe)
      │ CPU backend 核对 descriptor recipe
      └─ cpu::internal::PackWeightsWithRecipe  ── 按显式 recipe 分派
      │ 三处联动（Request.recipe == artifact.recipe == key.recipe）
PackedWeightCollection.Insert(key{..., recipe})
      │ execution plan 组装：Find({binding, selector, expected_packing_recipe})
      │   （expected_packing_recipe 已存在于 ResolvedKernel，非本提案新增）
PrepareExecutionBindings ── params builder 固化 packed 指针 + POD 切片
      │
Execute ── packed driver，零分配
```

要点（均为当前实现）：

- **recipe 到达 request 的路径**：`KernelDef::packing_recipe` 字段 + `Backend::GetPackingRecipe(op_type, selector)`（纯数据、不需要 OpParams），由持有 Backend 的编排层（非 compiler、非 model loader）调用并注入 `Request::recipe`。
- **recipe 查询入口复用 resolve 逻辑（硬约束）**：查询入口为 `CpuBackend` 成员（使用 `capabilities_` 快照），内部即 `ResolveEligibleDescriptor(...)` → `descriptor->packing_recipe`；`PrepareKernel` 已改为从 `descriptor->packing_recipe` 取值（`cpu_backend.cpp`）。pack 侧与 resolve 侧共用同一条 eligibility 路径，否则"另写一套选择逻辑"会让 pack 期与 resolve 期选到不同 descriptor → recipe 不等 → `Find(exact_key)` 返回 nullptr（§6 第 1 行风险的来源之一）。兼容查询 `RecipeFor(selector)` 已移除，所有打包调用均显式传入 recipe。
- **三处联动已就位**：`WeightPackingRequest::recipe`（编排层注入）/ `PackWeights(..., recipe)` / key 使用 request recipe；`PrepackWeightRequests` 另校验产物 `recipe()` == request recipe，`Insert` 校验 key↔artifact，漂移无法静默通过。
- **共存期策略（显式立约）**：identity 与 bpanel 并存期间，二者**按 op_type/selector 不相交**——bpanel 以新增 descriptor 落在 Linear/QkvLinear/GateUpLinear（identity descriptor 保持不变）；任何时刻 `{binding, selector}` 只映射一种 recipe，同键多 recipe 不出现（`PackedWeightCollection::Insert` 已强制 key↔artifact 的 selector/recipe 一致，plan 侧按 exact key 匹配）。若未来需要同键多 recipe（如多 ISA 并存），须先放宽这两处一致性校验（原 `FindByBindingSelector` 查询面已随 store 收敛移除），不在本方案范围内。
- **packed 使能是图级全局开关**：`GraphLoweringConfig::enable_packed_weights` 是 `bool`，一旦开启，所有带 kWeight 端口的 step 全部翻成 `kPacked`（`graph_lowering.cpp:116`）。带 kWeight 端口的 6 个算子（Embedding/RmsNorm/Linear/QkvLinear/GateUpLinear/AddRmsNorm）**现均有 packed descriptor**（identity；Linear/Qkv/GateUp 另有 bpanel 变体），完整 Llama 的 packed 配置已可解析（`ExecutableModel.PackedLoweringPreparesAllWeightConsumers`）。per-op packed 使能仍未做（属 lowering 语义变更，按 AGENTS.md compiler 边界另立 workstream，不混入本方案）。
- **生产编排点与 recipe 注入（已落地）**：`PrepareExecutableModel`（`src/inference/executable_model.cpp`）串联 `BuildWeightPackingRequests` → 按 request device 取 backend → `ResolveWeightPackingRequests`（`src/inference/executable_model.cpp`）查询 recipe、校验冲突并合并兼容请求 → `PrepackWeightRequests(backend, requests)` 返回 store → `ExecutionPlanBuilder::Build`。

### 3.6 合同收窄清单（descriptor 声明范围）

按母提案 §3.3/§4.4：packed descriptor 必须覆盖其声明的完整合法 layout 合同，不适合 SIMD 的合法输入在 descriptor 内走 `RunGemmA32B32PackedBReference`。逐条列出：

1. `lhs_k_stride != 1`、`output_n_stride != 1` → packed reference；
2. `n % nr != 0` 的 N 尾（§3.3 未选 masked-store 实现时）→ packed reference 或 masked 路径；
3. `m % mr != 0` 的 M 尾（同上）；
4. `k == 0` → 直接写 `+0.0`（与 plain 一致），不读 artifact；
5. `m == 0 || n == 0` → no-op；
6. rhs 不再以裸指针出现：任何需要 plain B 的回退（如不打包直连尾路径）在 packed 路径下都必须以 packed reference 完成，**不得**把 packed 字节流当作 plain B 解释。

### 3.7 端到端时序

```text
[model preparation]                          [steady-state]
Load HF → BuildLlamaDense → Lower            Execute (zero alloc):
  → resolve（无 shape，填 expected_recipe）      M=1  : PackedBScan
  → BuildWeightPackingRequests（compiler）      M 中 : PackedBScan / Blocked
  → 编排层注入 Request.recipe（backend 查询）   无 registry、无 heap、无 B 转置打包
  → PrepackWeightRequests（经 Backend::PackWeights）→ Store（模型准备期一次）
```

上图即当前实现：图中"编排层注入 Request.recipe"一步由 `PrepareExecutableModel` 完成（`GetPackingRecipe` → `request.recipe`，见 §3.5）。

## 4. 关键决策与权衡

1. **pad 放大量化（修正）**：只论证 N 侧会低估成本。K 侧以 kc=512 计：

   | logical K | k_panels | K 侧放大 | 注释 |
   |---|---|---|---|
   | 4096 | 8 | 0% | 整除 |
   | 11008 | 22 | +2.3% | 11264/11008（down_proj） |
   | 14336 | 28 | 0% | 整除 |
   | 1280 | 3 | +20% | 3×512/1280（小模型宽） |
   | 768 | 2 | +33% | 2×512/768（GQA 的 k/v 常见量级） |

   备选：kc=256 使 4096/11008/14336 全整除（11008=43×256），K=768 放大降为 0，块降至 16KB、A 面板 buffer 降至 48KB。但 kc 减半 → k_panels 翻倍 → 输出 C 的 read-modify-write 趟数与 microkernel 调用次数翻倍（`AccumulateF32TileNx16Avx2<6>` 每面板都 load-add-store 输出，见 `gemm_avx2_internal.h`）；A 打包总量不变（恒 M×K×4）。大 M 下这是二阶成本，方向与 pad 收益相反——kc 定值归 M3 消费侧 benchmark。kc 是 layout 常量，无论取哪个值都编入 layout 名。

2. **独立 `PackedGemmF32Args` vs 扩展 `GemmArgs`** → 独立结构。plain 合同是 byte 指针 + 元素步长，具体 entry 确定精度；packed 需要 exact 布局与切片描述。`PackedGemmF32Args` 保留 F32 布局身份，`packed_b` 借用 byte storage，由 F32 driver 解释，不把 packed bytes 当作 plain RHS。

3. **params arena 硬约束**：`KernelParamsBuilder` 产物必须 trivially destructible 且 `params_size <= kMaxKernelParamsSize = 512`（`kernel_types.h`）。`PackingRecipe` 为 `{layout, alignment}` 纯数据；params 不重复保存已由 descriptor/plan 冻结的 recipe 身份，`PackedGemmF32Args` 只存 POD 切片（指针 + int64 切片尺寸）；layout 常量在每个 driver TU 内编译期绑定（§3.1 已立约 layout 名唯一确定 nr/kc，不引入 op/selector→layout 的二级查表，避免再添一层可漂移映射）。

4. **artifact 生命周期维持内存态**：`PackedWeightCollection` 不持久化；磁盘缓存/序列化不属本方案。

5. **QKV/GateUp 大 artifact 与 nr 对齐（修正）**：复合绑定下"三段 N 范围"只有在**每个 component 行数都是 nr 整数倍**时才成立（4096/1024/1024 恰好对齐是巧合不是合同）。否则一个 16 宽输出 tile 跨 Q/K 边界，无法写进单一输出 tensor。三选一：

   - (i) 要求 component 行数 nr 对齐，不对齐走 packed reference fallback；
   - (ii) 按 component 分别 pad/分别成块，artifact 记录 component 块偏移表（当前 `logical_shape` 只有 `[total_rows, in_features]`，无 component 表，需扩展 contract）；
   - (iii) 支持跨段 tile 拆分写出（复杂度最高）。

   默认选 (i)，M5 落地时再按 benchmark 决定是否升级。另：现有 alias/injectivity 校验基于"连续字节范围 + 三个连续行区间"（`qkv_linear_entry.cpp`），bpanel 布局下这套安全证明对 packed payload 仍成立（payload 是只读 opaque 缓冲），但"weight 与 input/output 不重叠"的证明对象从三段裸指针变成单个 artifact 缓冲，adapter 校验逻辑需重写而非复用。

6. **workspace 边界**：首版保持 zero-workspace（B 已 pack 免去 32KB `buf_b`，A 侧保留 96KB `buf_a` 栈缓冲）。若未来 A 也要 pad-to-kc / 面板驻留，须按母提案 §4.6 走 binding-dependent workspace 合同，不得在 kernel 内 `malloc`。

## 5. 里程碑与验证设计

| 里程碑 | 内容 | 退出证据 |
|---|---|---|
| M1 合同 | layout 命名/版本规则 + `cpu_packed_weight_layout.h` 常量头；nbytes 不变式两侧独立推导互证单测；**不扩展 PackingRecipe** | 合同单测通过 |
| M2 打包器 | KC512/NR16 B-panel 打包实现（identity 链路保持不动）；pad/对齐/放大公式单测（K 侧数值表入 params）；unpack 后与逻辑权重逐元素一致、pad 区为 0；打包吞吐与放大实测（kc=256 vs 512，作为 M3 决策输入） | 工作流 O0/O1 证据 |
| M3 packed primitive | 三个 driver；与 `RunGemmA32B32Reference` 对照覆盖母提案 §6.2 boundary shapes（含 M/N/K=0、非整除、pad 尾、masked/partial store 路径）；**测"移除 pack 的净收益"**并记录 B 流量模型（去掉 `BuildGemmBKMajorAvx2` 运行时打包不改变 B 总流量：无 NC 层级时每 `mb` 仍重扫 K 面板全部 n_blocks，只是省掉 transpose-gather 与 32KB 写） | O1 correctness + O2 prepared micro/operator benchmark |
| M4 传递链 | `KernelDef::packing_recipe` + backend recipe 查询入口 + 编排层注入 `Request::recipe` + `Pack(..., recipe)` 三处联动；mismatch（layout/alignment/nbytes）明确失败（注入点与三处联动均已落地，见 §3.5） | 母提案 §7「exact recipe 与 packed B」退出条件 |
| M5 消费者 | **前置已满足：Linear/RmsNorm/Embedding 的 packed descriptor 已补齐**（per-op packed 使能仍未做，图级开关仍在）；component nr 对齐立约（§4 第 5 条方案 i）+ adapter 校验重写；Qkv/GateUp 切 bpanel 待 benchmark 决议（当前 B-panel priority 10 低于 identity optimized 20，选举仍落 identity） | fused 数值全链路 + packing break-even + hot/streaming 双模式 |

依赖关系与母提案依赖图一致：M1-M3 可与「Decode direct-weight AVX2」并行；M4/M5 的前置（recipe 注入点、Linear/RmsNorm/Embedding 的 packed descriptor）均已落地，剩余为证据类退出项（packing break-even、fused 数值全链路、hot/streaming 双模式）。

验证方法补充：

- 全部 correctness 与 contract 单测走 `tests/unit/`；packed driver 在 ASAN 变体下跑，验证 pad 读取永不越 artifact 边界、masked store 不越输出边界。
- 消费侧校验复用/扩展 `packed_weight_validation.cpp` 闸口：新增 bpanel 校验项（layout 枚举、alignment、nbytes 不变式、logical rank/尺寸），identity 校验保持原样。
- packing 性能单独测（GB/s、size amplification、break-even invocation count），不混入 steady-state kernel loop。
- 性能结论遵守逐机噪声 floor 协议（母提案 §6.8.1），不外推跨机数值。

## 6. 风险

| 风险 | 缓解 |
|---|---|
| 打包期与 resolve 期 recipe 不一致 → `PackedWeightCollection::Insert` 在 key↔artifact 校验即失败（InvalidArgument），或 plan 组装 `Find(exact_key)` 返回 nullptr → "Packed weights not found"、模型无法组装（这是生产路径真实风险） | M4 端到端单测覆盖不一致时的明确失败与诊断信息；三处联动（§3.5） |
| ISA 特有 recipe 撞既有不变式（`cpu_capability_design.md`：recipe 只由 selector 导出、一份 packed 权重服务所有特征等级、key 机器无关）；layout 名含 `avx2` 使 key 变成 machine/policy 相关：feature policy 关 AVX2 或换机 → resolve 到别的 descriptor → recipe 变 → 已有 artifact 查不到 | 立约：packing 必须由将来 resolve kernel 的**同一 backend 实例/同一 feature policy** 驱动；mismatch → NotFound 作为预期行为 + 诊断要求写进 M4 测试 |
| 模型加载变慢（prepack 一次性成本） | M5 单独测 packing GB/s + break-even invocation count，不达标不提升 priority |
| **PRD 预算对齐**：冷启动 ≤2s、内存 ≤4GB、稳态零分配 | (a) bpanel 是 transpose-gather，单字节成本远高于 identity memcpy，2s 预算需按实测 packing GB/s 倒算可接受模型规模；(b) 打包期 raw + packed 双份驻留（fused 还会临时再复制 Q+K+V），需决策"打包后是否释放 raw weight backing storage"；(c) FP32 packed 7B 约 26GB 量级，与 4GB/INT4 目标不在一个数量级——**明确 FP32 packed-B 是合同/stepping-stone 里程碑，达标路径是量化 recipe** |
| 体积放大 | nbytes 不变式在 M1 单测保单；按 §4 第 1 条数值表逐 shape 记录 |
| packed driver 读超 logical 尾部的 pad 数据 | pad 写入 artifact 内（分配按 padded 尺寸），读取永不越 Buffer 边界；M3 ASAN 验证 |
| 未来 AVX-512/量化 layout 分叉 | layout 名内嵌 ISA 家族 + 版本；量化 metadata 按量化合同演进（另立提案，不混入本方案） |

## 7. 变更记录

| 日期 | 版本 | 变更 | 原因 |
|---|---|---|---|
| 2026-11-27 | 1.12 | 消费侧同步：blocked 首 K panel 覆盖写核心（不再预清零）；`ValidatePackedBArgs` 抽为 ISA 中立共享校验，checked 入口与 `RunGemmA32B32PackedBReference` 共用；reference 入口补直接单测。布局、打包字节与遍历序不变 | 消除首 panel 清零+读回流量，并消除两份校验规则漂移与未引用入口 |
| 2026-11-23 | 1.11 | 消费侧符号同步：`AccumulateF32Tile4x16Avx2` → `AccumulateF32Tile6x16Avx2`、`RunBlockedGemmAvx2` → `RunBlockedGemmTile6Avx2`；M 尾约定改为按 `m % 2` 判定、块内 6/4/2 行分解；打包布局、块内字节与遍历序不变 | FP32/W16/A16 blocked 路径统一到 6×16 内核后旧 4×16 内核被删除，文档引用与代码同步 |
| 2026-11-22 | 1.10 | 内部符号同步：`PackBPanel` → `BuildGemmBKMajorAvx2`、`MicroKernel4x16` → `AccumulateF32Tile4x16Avx2`，打包布局索引统一为 `CpuBPanelF32Kc512Nr16ElementIndex`；块内字节布局与遍历序不变 | GEMM 微内核与 B 面板打包器重复实现合并，文档引用与代码同步 |
| 2026-10-09 | 1.9 | PackingRecipe.layout 与 PackedWeightView.recipe_layout 改为 PackingLayout；None/未知值校验贯穿 producer/consumer，ToString 保留诊断标签；两种物理字节格式、tile 与 alignment 保持 | 封闭布局集合采用枚举身份，消除字符串借用与任意名称匹配 |
| 2026-10-08 | 1.8 | 文件职责同步：PackingRecipe、identity/B-panel 布局契约、请求数据、Store 和 inference recipe 解析各有对应单元；消费校验改名 packed_weight_validation；生产流程、布局及 recipe 身份保持 | 减少无关头文件依赖，消除声明与实现位置不对应 |
| 2026-10-05 | 1.7 | `PrepackWeightRequests` 签名同步为返回 `StatusOr<PackedWeightStore>`（§1 打包执行行、§3.5 传递链与要点末条）：store 由函数创建并绑定批内 source，失败全有或全无；recipe 缺失错误码据实为 `InvalidArgument` | out-param sink 语义不诚实（全部调用者都新建局部 store），循环中途失败会留下部分打包产物；返回 store 使全有或全无成为结构性保证 |
| 2026-09-23 | 1.6 | 缺口闭环同步（§3 设计已全部落地）：§1 与 §2 现状表按代码重写——打包服务改为"按显式 recipe 分派 identity/bpanel"、打包 request 的 recipe 由编排层注入、打包执行要求显式 recipe 且校验产物一致、resolve 期 recipe 来自 `descriptor->packing_recipe`、校验闸口扩为 identity+bpanel 双闸口、Linear/Qkv/GateUp 各有 bpanel 变体（同 priority，选举仍落 identity）；"缺口"清单改为逐条落地去向（`GetPackingRecipe`、`PackWeights(..., recipe)`、`gemm_a32_b32_packed_b_*.cpp`、`PackedGemmF32Args`）；§3.4 打包/消费两侧标注已落地（含分发入口 `RunGemmA32B32PackedB`）；§3.5 要点改为当前实现并补 recipe 注入点（`executable_model.cpp:248-262`）、`cpu_backend.cpp:113-118`；§3.7 警示句改为已落地；§5 M4/M5 前置更新为已满足，仅剩证据类退出项 | 并行工作落地 recipe 传递链（M4）、bpanel 打包器（M2）、packed-B driver（M3）与 6 个 kWeight 算子的 packed descriptor 后，本文件 §1/§2/§3.4/§3.5/§3.7/§5 的现状描述失真 |
| 2026-09-23 | 1.5 | 按当前代码状态逐条复核并修正：① 缺口 2 与 §3.5/§3.7 中的 `PrepackAndStore` 全部更正为 `PrepackWeightRequests(backend, store, requests)`（打包执行已经 `Backend::PackWeights`，recipe 由 backend 侧按 selector 导出）；② `PackedWeightStore::FindByBindingSelector` 已不存在，§3.5 共存期立约与 §6 风险行改为"`Store` 强制 key↔artifact 的 selector/recipe 一致 + plan 按 exact key 匹配"；③ 存储/定位行的"冻结期校验"改为实际的 exact-key 查不到即 `NotFound: Packed weights not found for ExecutionPlan node`；④ 行号校正（`cpu_backend.cpp:90`、`graph_lowering.cpp:116`）；⑤ legacy 行的路径说明改为合并后的 model/weight 单元 | 并行重构（`Backend::PackWeights` 落地、model/weight 三件套合并、store 查询面收敛）使 §1/§2/§3.5/§3.7/§6 的现状描述与仓库不一致 |
| 2026-09-23 | 1.4 | 命名同步：`WeightPrepackPlanner::PrepackAndStore` 函数化为自由函数 `PrepackWeightRequests`、`Request` 提为 `WeightPackingRequest`（头文件 `model/weight/weight_packing.h`，与 compiler 侧 `BuildWeightPackingRequests` 对称）；M4 传递链示意与关联代码/测试路径同步 | 静态工具类与该类"只执行、不规划"的现状不符，仓库已统一为自由函数形态 |
| 2026-09-23 | 1.3 | 现状同步：生产编排点已由 `PrepareExecutableModel`（improvement-plan 07 M2.4）落地，删除"编排点不存在"的表述，M4 前置改为"recipe 注入点落地"；`WeightPrepackPlanner::BuildRequests` legacy request 生成已删除，request 唯一生产来源为 `BuildWeightPackingRequests` | 07 M2.4 落地使 §1/§2/§3.5/§5 的现状描述与仓库不一致 |
| 2026-09-22 | 1.2 | 第二轮审核修订：scan driver 形态改为 MR∈{1..8} 广播变体（沿 N 向量化、无水平归约）；recipe 查询入口硬约束为复用 ResolveEligibleDescriptor、PrepareKernel 改读 descriptor->packing_recipe；新增 M5 前置（packed 使能是图级全局开关，须补齐 6 个 kWeight 算子的 packed descriptor 或 per-op 使能）；修正 N 尾三选一（NR<16 列变体/partial column store）、kc 取舍维度（C read-modify-write 趟数翻倍，定值归 M3）、layout 常量编译期绑定（去二级查表）、块内/块间布局表述、K 尾边界表述 | 块内布局与遍历序分开声明；scan driver 原"沿 K 向量化"形态在 bpanel 布局下丢失全部收益；图级开关使"首落 Linear"在端到端不成立 |
| 2026-09-22 | 1.1 | 按审核意见修订：recipe 不扩展（shape 派生字段不可实现）；pad-0 改为只统一块 stride、输出侧须 masked/partial store；传递链改指生产 `BuildWeightPackingRequests` 并指定 recipe 注入 API 与三处联动；补 K 侧放大量化表、PRD 预算、component nr 对齐、params arena 约束、合同收窄清单、真实风险（exact key NotFound）、编排点缺失标注；修容差公式与关联代码清单 | 初稿按字面实施会因 recipe 相等性合同失败、tail 处理越界、现状描述失真带偏实施顺序 |
| 2026-09-22 | 1.0 | 初稿：从 B panel 重复打包审核结论展开，具体化 exact recipe 与 packed-B 设计 | GEMM AVX2 kernel 审核提出长期方向 |
