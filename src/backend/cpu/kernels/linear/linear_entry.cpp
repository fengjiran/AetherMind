#include "aethermind/backend/cpu/cpu_capabilities.h"
#include "aethermind/backend/cpu/cpu_packed_weight_layout.h"
#include "aethermind/backend/cpu/kernels/common/alias_utils.h"
#include "aethermind/backend/cpu/kernels/common/layout_utils.h"
#include "aethermind/backend/cpu/packed_weight_validation.h"
#include "aethermind/backend/kernel_context.h"
#include "aethermind/backend/kernel_static_registration.h"
#include "aethermind/backend/kernel_types.h"
#include "aethermind/base/check.h"
#include "aethermind/dtypes/bfloat16.h"
#include "aethermind/dtypes/half.h"
#include "backend/cpu/kernels/gemm/gemm_a32_b32_policy.h"
#include "backend/cpu/kernels/gemm/gemm_internal.h"
#include "linear_internal.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <new>
#include <type_traits>
#include <utility>

namespace aethermind::cpu::detail {

namespace {

LinearArgs MakeLinearArgsFromGemmArgs(const GemmArgs& args) noexcept {
    return LinearArgs{
            .input = args.a,
            .weight = args.b,
            .output = args.c,
            .row_count = args.m,
            .in_features = args.k,
            .out_features = args.n,
            .input_row_stride = args.a_m_stride,
            .input_col_stride = args.a_k_stride,
            .weight_row_stride = args.b_n_stride,
            .weight_col_stride = args.b_k_stride,
            .output_row_stride = args.c_m_stride,
            .output_col_stride = args.c_n_stride,
    };
}

void RunLinearF32F16RefKernel(const GemmArgs& args) noexcept {
    (void) RunLinearF32F16Ref(MakeLinearArgsFromGemmArgs(args));
}

void RunLinearF32Bf16RefKernel(const GemmArgs& args) noexcept {
    (void) RunLinearF32Bf16Ref(MakeLinearArgsFromGemmArgs(args));
}

void RunLinearF32Bf16Avx2FmaKernel(const GemmArgs& args) noexcept {
#if defined(GEMM_HAS_AVX2_FMA_KERNEL)
    if (!TryRunGemmA32Bf16Avx2Fma(args)) {
        (void) RunLinearF32Bf16Ref(MakeLinearArgsFromGemmArgs(args));
    }
#else
    (void) RunLinearF32Bf16Ref(MakeLinearArgsFromGemmArgs(args));
#endif
}

void RunLinearF32F16Avx2FmaKernel(const GemmArgs& args) noexcept {
#if defined(GEMM_HAS_A32_F16_AVX2_FMA_KERNEL)
    if (!TryRunGemmA32F16Avx2Fma(args)) {
        (void) RunLinearF32F16Ref(MakeLinearArgsFromGemmArgs(args));
    }
#else
    (void) RunLinearF32F16Ref(MakeLinearArgsFromGemmArgs(args));
#endif
}

enum class A16KernelKind : uint8_t {
    kReference,
    kAvx2Fma,
    kAvx512Bf16,
    kAvx512Fp16,
};

template<typename ActT, typename OutputT, A16KernelKind Kind>
void RunLinearA16Kernel(const GemmArgs& gemm) noexcept {
    const GemmA16B16Args args{
            .gemm = gemm,
            .operand_dtype = DataType::Make<ActT>(),
            .output_dtype = DataType::Make<OutputT>(),
    };
    if constexpr (Kind == A16KernelKind::kReference) {
        (void) RunGemmA16B16Reference(args);
    } else if constexpr (Kind == A16KernelKind::kAvx2Fma) {
#if defined(A16_HAS_AVX2_FMA_KERNEL)
        (void) RunGemmA16B16Avx2Fma(args);
#else
        (void) RunGemmA16B16Reference(args);
#endif
    } else if constexpr (Kind == A16KernelKind::kAvx512Bf16) {
#if defined(A16_HAS_AVX512BF16_KERNEL)
        (void) RunGemmA16B16Avx512Bf16(args);
#else
        (void) RunGemmA16B16Reference(args);
#endif
    } else {
#if defined(A16_HAS_AVX512FP16_KERNEL)
        (void) RunGemmA16B16Avx512Fp16(args);
#else
        (void) RunGemmA16B16Reference(args);
#endif
    }
}

void RunLinearF32PackedBKernel(const GemmArgs& args) noexcept {
#if defined(GEMM_HAS_AVX2_FMA_KERNEL)
    const int64_t n_blocks = args.n / kCpuBPanelF32Kc512Nr16NR +
                             (args.n % kCpuBPanelF32Kc512Nr16NR != 0);
    const auto required_bytes = CpuBPanelF32Kc512Nr16PackedByteSize(args.n, args.k);
    if (!required_bytes.ok()) {
        return;
    }

    const GemmArgs gemm{
            .a = args.a,
            .c = args.c,
            .m = args.m,
            .n = args.n,
            .k = args.k,
            .a_m_stride = args.a_m_stride,
            .a_k_stride = args.a_k_stride,
            .c_m_stride = args.c_m_stride,
            .c_n_stride = args.c_n_stride,
    };

    const PackedGemmF32Args packed{
            .gemm = gemm,
            .packed_b = args.b,
            .packed_nbytes = *required_bytes,
            .logical_n = args.n,
            .logical_k = args.k,
            .weight_n_offset = 0,
            .n_blocks = n_blocks,
    };
    (void) RunGemmA32B32PackedB(packed);
#else
    (void) args;
#endif
}

GemmKernel SelectLinearF32Avx2Kernel(const GemmArgs& args) noexcept {
    if (RequiresLinearF32Reference(args)) {
        return &RunGemmA32B32Ref;
    }
#if defined(GEMM_HAS_AVX2_FMA_KERNEL)
    return SelectGemmA32B32Avx2(args);
#else
    return &RunGemmA32B32Scalar;
#endif
}

constexpr GemmKernel SelectLinearF16Avx2Kernel(const GemmArgs&) noexcept {
    return &RunLinearF32F16Avx2FmaKernel;
}

constexpr GemmKernel SelectLinearBf16Avx2Kernel(const GemmArgs&) noexcept {
    return &RunLinearF32Bf16Avx2FmaKernel;
}

template<typename ActT, typename OutputT, A16KernelKind Kind>
constexpr GemmKernel SelectLinearA16Kernel(const GemmArgs&) noexcept {
    return &RunLinearA16Kernel<ActT, OutputT, Kind>;
}

template<typename ActT,
         typename WeightT,
         typename OutputT,
         PackingLayout Layout = PackingLayout::kNone,
         auto SelectKernel = nullptr>
Status BuildLinearPreparedArgs(const KernelParamsBuildContext& context,
                               void* params_buffer) noexcept {
    static_assert(std::is_same_v<ActT, float> || std::is_same_v<ActT, Half> ||
                  std::is_same_v<ActT, BFloat16>);
    static_assert(std::is_same_v<WeightT, float> || std::is_same_v<WeightT, Half> ||
                  std::is_same_v<WeightT, BFloat16>);
    static_assert(std::is_same_v<OutputT, float> || std::is_same_v<OutputT, Half> ||
                  std::is_same_v<OutputT, BFloat16>);
    static_assert(std::is_same_v<ActT, float> || std::is_same_v<ActT, WeightT>);
    static_assert(
            std::is_same_v<ActT, float>
                    ? std::is_same_v<OutputT, float>
                    : std::is_same_v<OutputT, ActT> || std::is_same_v<OutputT, float>);
    static_assert(Layout == PackingLayout::kNone ||
                          Layout == PackingLayout::kCpuIdentity ||
                          Layout == PackingLayout::kCpuBPanelF32Kc512Nr16,
                  "Unsupported Linear weight packing layout");
    static_assert(Layout != PackingLayout::kCpuBPanelF32Kc512Nr16 ||
                  (std::is_same_v<ActT, float> && std::is_same_v<WeightT, float> &&
                   std::is_same_v<OutputT, float>) );

    constexpr bool is_a16 = std::is_same_v<ActT, Half> || std::is_same_v<ActT, BFloat16>;
    constexpr bool is_packed = Layout != PackingLayout::kNone;
    constexpr bool is_bpanel = Layout == PackingLayout::kCpuBPanelF32Kc512Nr16;

    const auto inputs = context.inputs;
    const auto outputs = context.outputs;
    const DataType input_dtype = DataType::Make<ActT>();
    const DataType weight_dtype = DataType::Make<WeightT>();
    const DataType output_dtype = DataType::Make<OutputT>();

    if constexpr (is_packed) {
        if (inputs.size() != 1U || outputs.size() != 1U ||
            !context.packed_weight.has_value()) {
            return Status::InvalidArgument(
                    "Packed Linear requires one activation, one output, and an artifact");
        }
    } else {
        if (inputs.size() != 2 || outputs.size() != 1) {
            return Status::InvalidArgument("Linear requires 2 inputs and 1 output");
        }
    }

    const TensorView& input = inputs[0];
    const MutableTensorView& output = outputs[0];
    if constexpr (!is_packed) {
        if (!input.is_valid() || !inputs[1].is_valid() || !output.is_valid()) {
            return Status::InvalidArgument(
                    "Linear requires valid input, weight, and output TensorViews");
        }
    } else {
        if (!input.is_valid() || !output.is_valid()) {
            return Status::InvalidArgument(
                    "Packed Linear requires valid input and output TensorViews");
        }
    }

    if (input.dtype() != input_dtype || output.dtype() != output_dtype ||
        (!is_packed && inputs[1].dtype() != weight_dtype)) {
        return Status::InvalidArgument(
                "Linear requires input, weight, and output dtypes matching the kernel selector");
    }

    int64_t in_features = 0;
    int64_t out_features = 0;
    int64_t row_count = 0;
    if constexpr (!is_packed) {
        const TensorView& weight = inputs[1];
        const int32_t rank = input.rank();
        if (rank < 1 || weight.rank() != 2 || output.rank() != rank) {
            return Status::InvalidArgument(
                    "Linear requires rank >= 1 input/output and rank-2 weight");
        }

        for (int32_t dim = 0; dim < rank - 1; ++dim) {
            if (output.dim(dim) != input.dim(dim)) {
                return Status::InvalidArgument(
                        "Linear requires output leading dimensions to match input");
            }
        }

        in_features = input.dim(rank - 1);
        out_features = weight.dim(0);
        if (weight.dim(1) != in_features ||
            output.dim(rank - 1) != out_features) {
            return Status::InvalidArgument(
                    "Linear input, weight, and output feature dimensions do not match");
        }
        AM_ASSIGN_OR_RETURN(row_count,
                            ComputeFlattenedRowCount(input, "Linear input"));
    } else {
        const int32_t rank = input.rank();
        if (rank < 1 || context.packed_weight->logical_shape.size() != 2U) {
            return Status::InvalidArgument(
                    "Packed Linear requires rank >= 1 input and a rank-2 weight artifact");
        }

        in_features = input.dim(rank - 1);
        out_features = context.packed_weight->logical_shape[0];
        if (out_features < 0 || context.packed_weight->logical_shape[1] != in_features) {
            return Status::InvalidArgument(
                    "Packed Linear weight shape does not match the input feature dimension");
        }

        const std::array expected_shape{out_features, in_features};
        if constexpr (is_bpanel) {
            AM_RETURN_IF_ERROR(ValidateBPanelF32PackedWeight(
                    *context.packed_weight, expected_shape, "LinearKernelEntry"));
        } else if constexpr (std::is_same_v<WeightT, float>) {
            AM_RETURN_IF_ERROR(ValidateIdentityPackedWeight(
                    *context.packed_weight, expected_shape, "LinearKernelEntry"));
        } else {
            AM_RETURN_IF_ERROR(ValidateIdentityPackedWeight(
                    *context.packed_weight, expected_shape, "LinearKernelEntry", weight_dtype));
        }

        if (output.rank() != rank) {
            return Status::InvalidArgument(
                    "Packed Linear requires output rank to match input rank");
        }

        for (int32_t dim = 0; dim < rank - 1; ++dim) {
            if (output.dim(dim) != input.dim(dim)) {
                return Status::InvalidArgument(
                        "Packed Linear requires output leading dimensions to match input");
            }
        }

        if (output.dim(rank - 1) != out_features) {
            return Status::InvalidArgument(
                    "Packed Linear output feature dimension does not match the weight");
        }
        AM_ASSIGN_OR_RETURN(row_count,
                            ComputeFlattenedRowCount(input, "Linear packed input"));
    }

    const auto finish = [&](const LinearArgs& args) noexcept -> Status {
        GemmArgs gemm = MakeLinearGemmArgs(args);
        if constexpr (is_bpanel) {
            gemm.b = static_cast<const std::byte*>(context.packed_weight->data);
        }

        GemmKernel kernel = nullptr;
        if constexpr (is_bpanel) {
            kernel = &RunLinearF32PackedBKernel;
        } else if constexpr (is_a16) {
            kernel = &RunLinearA16Kernel<ActT, OutputT, A16KernelKind::kReference>;
        } else if constexpr (std::is_same_v<WeightT, float>) {
            kernel = RequiresLinearF32Reference(gemm) ? &RunGemmA32B32Ref
                                                      : &RunGemmA32B32Scalar;
        } else if constexpr (std::is_same_v<WeightT, BFloat16>) {
            kernel = &RunLinearF32Bf16RefKernel;
        } else {
            kernel = &RunLinearF32F16RefKernel;
        }

        if constexpr (SelectKernel != nullptr) {
            kernel = SelectKernel(gemm);
        }
        ::new (params_buffer) LinearPreparedArgs{gemm, kernel};
        return Status::Ok();
    };

    if (row_count == 0 || out_features == 0) {
        return finish(LinearArgs{
                .row_count = row_count,
                .in_features = in_features,
                .out_features = out_features,
        });
    }

    if constexpr (!is_a16) {
        if constexpr (std::is_same_v<WeightT, float>) {
            AM_RETURN_IF_ERROR(ValidateF32GemmAlignment(
                    context.inputs, context.outputs,
                    is_packed ? "Packed Linear" : "LinearKernelEntry"));
        } else {
            if (reinterpret_cast<std::uintptr_t>(output.data()) % alignof(float) != 0 ||
                (in_features != 0 &&
                 reinterpret_cast<std::uintptr_t>(input.data()) % alignof(float) != 0)) {
                return Status::InvalidArgument(
                        "LinearF32W16 requires naturally aligned float32 input/output data");
            }
        }
    }

    AM_ASSIGN_OR_RETURN(const RowwiseViewAnalysis output_analysis,
                        AnalyzeRowwiseView(output, "Linear output"));
    AM_RETURN_IF_ERROR(ValidateRowwiseOutputLayout("Linear", output_analysis));
    if constexpr (!is_a16) {
        if (!IsSupportedGemmStridePair(output_analysis.row_stride(),
                                       output_analysis.column_stride())) {
            return Status::InvalidArgument(
                    "Linear requires one unit stride per accessed operand");
        }
    }

    if constexpr (is_packed) {
        if (output.data() == nullptr) {
            return Status::InvalidArgument(
                    "Packed Linear requires non-null output for non-empty tensors");
        }
    }

    if (in_features == 0) {
        const int64_t zero_k_rows = is_packed ? row_count : output_analysis.row_count();
        return finish(LinearArgs{
                .output = static_cast<std::byte*>(output.data()),
                .row_count = zero_k_rows,
                .in_features = 0,
                .out_features = out_features,
                .output_row_stride = output_analysis.row_stride(),
                .output_col_stride = output_analysis.column_stride(),
        });
    }

    if constexpr (!is_packed) {
        if (input.data() == nullptr || inputs[1].data() == nullptr ||
            output.data() == nullptr) {
            return Status::InvalidArgument(
                    "Linear requires non-null data pointers for non-empty tensors");
        }
    } else {
        if (input.data() == nullptr || context.packed_weight->data == nullptr) {
            return Status::InvalidArgument(
                    "Packed Linear requires non-null input and packed weight data");
        }
    }

    if constexpr (!is_packed) {
        AM_ASSIGN_OR_RETURN(const RowwiseViewAnalysis input_analysis,
                            AnalyzeRowwiseView(input, "Linear input"));
        AM_ASSIGN_OR_RETURN(const RowwiseViewAnalysis weight_analysis,
                            AnalyzeRowwiseView(inputs[1], "Linear weight"));
        if constexpr (is_a16) {
            AM_RETURN_IF_ERROR(ValidateRowwiseDisjoint(
                    "CPU Linear", output_analysis.footprint(), "output",
                    input_analysis.footprint(), "input"));
            AM_RETURN_IF_ERROR(ValidateRowwiseDisjoint(
                    "CPU Linear", output_analysis.footprint(), "output",
                    weight_analysis.footprint(), "weight"));
            if (!IsSupportedGemmStridePair(
                        input_analysis.row_stride(), input_analysis.column_stride(),
                        weight_analysis.column_stride(), weight_analysis.row_stride(),
                        output_analysis.row_stride(), output_analysis.column_stride())) {
                return Status::InvalidArgument(
                        "A16 Linear requires one unit stride per accessed operand");
            }
        } else {
            if (!IsSupportedGemmStridePair(input_analysis.row_stride(),
                                           input_analysis.column_stride()) ||
                !IsSupportedGemmStridePair(weight_analysis.row_stride(),
                                           weight_analysis.column_stride())) {
                return Status::InvalidArgument(
                        "Linear requires one unit stride per accessed operand");
            }
            AM_RETURN_IF_ERROR(ValidateRowwiseDisjoint(
                    "CPU Linear", output_analysis.footprint(), "output",
                    input_analysis.footprint(), "input"));
            AM_RETURN_IF_ERROR(ValidateRowwiseDisjoint(
                    "CPU Linear", output_analysis.footprint(), "output",
                    weight_analysis.footprint(), "weight"));
        }
        return finish(LinearArgs{
                .input = static_cast<const std::byte*>(input.data()),
                .weight = static_cast<const std::byte*>(inputs[1].data()),
                .output = static_cast<std::byte*>(output.data()),
                .row_count = input_analysis.row_count(),
                .in_features = in_features,
                .out_features = out_features,
                .input_row_stride = input_analysis.row_stride(),
                .input_col_stride = input_analysis.column_stride(),
                .weight_row_stride = weight_analysis.row_stride(),
                .weight_col_stride = weight_analysis.column_stride(),
                .output_row_stride = output_analysis.row_stride(),
                .output_col_stride = output_analysis.column_stride(),
        });
    } else {
        AM_ASSIGN_OR_RETURN(const RowwiseViewAnalysis input_analysis,
                            AnalyzeRowwiseView(input, "Linear input"));
        if constexpr (is_a16) {
            AM_RETURN_IF_ERROR(ValidateRowwiseDisjoint(
                    "CPU Linear", output_analysis.footprint(), "output",
                    input_analysis.footprint(), "input"));
            if (!std::in_range<int64_t>(context.packed_weight->nbytes)) {
                return Status::Overflow(
                        "Packed Linear artifact byte range exceeds int64_t");
            }
            AM_ASSIGN_OR_RETURN(const ByteAddrRange packed_range,
                                BuildContiguousByteRange(
                                        context.packed_weight->data,
                                        static_cast<int64_t>(context.packed_weight->nbytes),
                                        size_t{1}, "Linear packed weight"));
            AM_RETURN_IF_ERROR(ValidateContiguousDisjoint(
                    "CPU Linear", output_analysis.footprint().envelope(), "output",
                    packed_range, "packed weight"));
            if (!IsSupportedGemmStridePair(
                        input_analysis.row_stride(), input_analysis.column_stride(),
                        1, in_features,
                        output_analysis.row_stride(), output_analysis.column_stride())) {
                return Status::InvalidArgument(
                        "Packed A16 Linear requires one unit stride per accessed operand");
            }
        } else {
            if (!IsSupportedGemmStridePair(input_analysis.row_stride(),
                                           input_analysis.column_stride())) {
                return Status::InvalidArgument(
                        "Packed Linear requires one unit stride per accessed operand");
            }
            AM_RETURN_IF_ERROR(ValidateRowwiseDisjoint(
                    "CPU Linear", output_analysis.footprint(), "output",
                    input_analysis.footprint(), "input"));
            if (!std::in_range<int64_t>(context.packed_weight->nbytes)) {
                return Status::Overflow(
                        "Packed Linear artifact byte range exceeds int64_t");
            }
            AM_ASSIGN_OR_RETURN(const ByteAddrRange packed_range,
                                BuildContiguousByteRange(
                                        context.packed_weight->data,
                                        static_cast<int64_t>(context.packed_weight->nbytes),
                                        size_t{1}, "Linear packed weight"));
            AM_RETURN_IF_ERROR(ValidateContiguousDisjoint(
                    "CPU Linear", output_analysis.footprint().envelope(), "output",
                    packed_range, "packed weight"));
        }
        return finish(LinearArgs{
                .input = static_cast<const std::byte*>(input.data()),
                .weight = static_cast<const std::byte*>(context.packed_weight->data),
                .output = static_cast<std::byte*>(output.data()),
                .row_count = input_analysis.row_count(),
                .in_features = in_features,
                .out_features = out_features,
                .input_row_stride = input_analysis.row_stride(),
                .input_col_stride = input_analysis.column_stride(),
                .weight_row_stride = in_features,
                .weight_col_stride = 1,
                .output_row_stride = output_analysis.row_stride(),
                .output_col_stride = output_analysis.column_stride(),
        });
    }
}

Status LinearF32Entry(const KernelContext& ctx) noexcept {
    const auto* args = static_cast<const LinearPreparedArgs*>(ctx.kernel_params);
    AM_DCHECK(args != nullptr && args->kernel != nullptr);
    args->kernel(args->gemm_args);
    return Status::Ok();
}

template<typename T, bool Packed>
KernelDef MakeLinearDef(KernelFunc kernel_func,
                        std::string_view name,
                        int priority = 10,
                        CpuFeatureSet requirements = {},
                        KernelParamsBuilder params_builder =
                                &BuildLinearPreparedArgs < float,
                        T, float,
                        Packed ? PackingLayout::kCpuIdentity
                               : PackingLayout::kNone >) {
    static_assert(std::is_same_v<T, float> || std::is_same_v<T, Half> ||
                  std::is_same_v<T, BFloat16>);
    const auto dtype = DataType::Make<T>();
    return KernelDef{
            .op_type = OpType::kLinear,
            .selector = KernelSelector{
                    .device_type = DeviceType::kCPU,
                    .act_dtype = DataType::Float32(),
                    .output_dtype = DataType::Float32(),
                    .weight_dtype = dtype,
                    .weight_format = Packed ? WeightFormat::kPacked : WeightFormat::kPlain,
                    .phase = ExecPhase::kBoth,
            },
            .packing_recipe = Packed ? CpuIdentityPackingRecipe() : PackingRecipe{},
            .cpu_requirements = requirements,
            .kernel_func = kernel_func,
            .priority = priority,
            .params_size = sizeof(LinearPreparedArgs),
            .params_builder = params_builder,
            .name = name,
    };
}

template<bool Bfloat, bool Packed, bool Fp32Output, A16KernelKind Kind>
KernelDef A16LinearDef(std::string_view name,
                       int priority = 10,
                       CpuFeatureSet requirements = {}) {
    using ActT = std::conditional_t<Bfloat, BFloat16, Half>;
    using OutT = std::conditional_t<Fp32Output, float, ActT>;
    constexpr PackingLayout kLayout =
            Packed ? PackingLayout::kCpuIdentity : PackingLayout::kNone;
    const DataType act = DataType::Make<ActT>();
    return KernelDef{
            .op_type = OpType::kLinear,
            .selector = KernelSelector{
                    .device_type = DeviceType::kCPU,
                    .act_dtype = act,
                    .output_dtype = DataType::Make<OutT>(),
                    .weight_dtype = act,
                    .weight_format = Packed ? WeightFormat::kPacked : WeightFormat::kPlain,
                    .phase = ExecPhase::kBoth,
            },
            .packing_recipe = Packed ? CpuIdentityPackingRecipe() : PackingRecipe{},
            .cpu_requirements = requirements,
            .kernel_func = &LinearF32Entry,
            .priority = priority,
            .params_size = sizeof(LinearPreparedArgs),
            .params_builder = &BuildLinearPreparedArgs<ActT, ActT, OutT, kLayout, &SelectLinearA16Kernel<ActT, OutT, Kind>>,
            .name = name,
    };
}

} // namespace

static_assert(std::is_trivially_destructible_v<LinearArgs>);
static_assert(std::is_trivially_copyable_v<LinearPreparedArgs>);
static_assert(sizeof(LinearPreparedArgs) <= kMaxKernelParamsSize);
static_assert(alignof(LinearPreparedArgs) <= alignof(std::max_align_t));
static_assert(alignof(LinearArgs) <= alignof(std::max_align_t));
static_assert(sizeof(LinearArgs) <= kMaxKernelParamsSize);

AM_REGISTER_KERNEL(
        CpuLinearF32Scalar,
        (MakeLinearDef<float, false>(&LinearF32Entry, "cpu::linear_f32_w32_scalar")))

AM_REGISTER_KERNEL(
        CpuLinearF32F16Reference,
        (MakeLinearDef<Half, false>(&LinearF32Entry, "cpu::linear_f32_wf16_reference")))

AM_REGISTER_KERNEL(
        CpuLinearF32Bf16Reference,
        (MakeLinearDef<BFloat16, false>(&LinearF32Entry, "cpu::linear_f32_wbf16_reference")))

AM_REGISTER_KERNEL(
        CpuLinearF32F16PackedIdentityReference,
        (MakeLinearDef<Half, true>(
                &LinearF32Entry, "cpu::linear_f32_wf16_packed_identity_reference")))

AM_REGISTER_KERNEL(
        CpuLinearF32Bf16PackedIdentityReference,
        (MakeLinearDef<BFloat16, true>(
                &LinearF32Entry, "cpu::linear_f32_wbf16_packed_identity_reference")))


AM_REGISTER_KERNEL(
        CpuLinearF32PackedIdentityScalar,
        (MakeLinearDef<float, true>(
                &LinearF32Entry, "cpu::linear_f32_w32_packed_identity_scalar")))

#if defined(GEMM_HAS_AVX2_FMA_KERNEL)
static_assert(std::is_trivially_destructible_v<PackedGemmF32Args>);
static_assert(sizeof(PackedGemmF32Args) <= kMaxKernelParamsSize);
static_assert(alignof(PackedGemmF32Args) <= alignof(std::max_align_t));

AM_REGISTER_KERNEL(
        CpuLinearF32PackedBpanelCandidate,
        KernelDef{
                .op_type = OpType::kLinear,
                .selector = KernelSelector{
                        .device_type = DeviceType::kCPU,
                        .act_dtype = DataType::Float32(),
                        .output_dtype = DataType::Float32(),
                        .weight_dtype = DataType::Float32(),
                        .weight_format = WeightFormat::kPacked,
                        .phase = ExecPhase::kBoth,
                },
                .packing_recipe = CpuBPanelF32Kc512Nr16Recipe(),
                .cpu_requirements = CpuFeatureSet::From({CpuFeature::kAvx2, CpuFeature::kFma}),
                .kernel_func = &LinearF32Entry,
                .priority = 10,
                .params_size = sizeof(LinearPreparedArgs),
                .params_builder = &BuildLinearPreparedArgs<float, float, float, PackingLayout::kCpuBPanelF32Kc512Nr16>,
                .name = "cpu::linear_f32_w32_packed_bpanel_candidate"})
#endif

AM_REGISTER_KERNEL(
        CpuLinearA16F16Reference,
        (A16LinearDef<false, false, false, A16KernelKind::kReference>(
                "cpu::linear_f16_wf16_reference")))

AM_REGISTER_KERNEL(
        CpuLinearA16Bf16Reference,
        (A16LinearDef<true, false, false, A16KernelKind::kReference>(
                "cpu::linear_bf16_wbf16_reference")))

AM_REGISTER_KERNEL(
        CpuLinearA16F16Fp32OutputReference,
        (A16LinearDef<false, false, true, A16KernelKind::kReference>(
                "cpu::linear_f16_wf16_out32_reference")))

AM_REGISTER_KERNEL(
        CpuLinearA16Bf16Fp32OutputReference,
        (A16LinearDef<true, false, true, A16KernelKind::kReference>(
                "cpu::linear_bf16_wbf16_out32_reference")))

AM_REGISTER_KERNEL(
        CpuLinearA16F16PackedIdentityReference,
        (A16LinearDef<false, true, false, A16KernelKind::kReference>(
                "cpu::linear_f16_wf16_packed_identity_reference")))

AM_REGISTER_KERNEL(
        CpuLinearA16Bf16PackedIdentityReference,
        (A16LinearDef<true, true, false, A16KernelKind::kReference>(
                "cpu::linear_bf16_wbf16_packed_identity_reference")))

AM_REGISTER_KERNEL(
        CpuLinearA16F16Fp32OutputPackedIdentityReference,
        (A16LinearDef<false, true, true, A16KernelKind::kReference>(
                "cpu::linear_f16_wf16_out32_packed_identity_reference")))

AM_REGISTER_KERNEL(
        CpuLinearA16Bf16Fp32OutputPackedIdentityReference,
        (A16LinearDef<true, true, true, A16KernelKind::kReference>(
                "cpu::linear_bf16_wbf16_out32_packed_identity_reference")))

#if defined(A16_HAS_AVX2_FMA_KERNEL)
AM_REGISTER_KERNEL(
        CpuLinearA16F16Avx2Fma,
        (A16LinearDef<false, false, false, A16KernelKind::kAvx2Fma>(
                "cpu::linear_f16_wf16_avx2_fma", 20,
                CpuFeatureSet::From({CpuFeature::kAvx2, CpuFeature::kFma, CpuFeature::kF16c}))))
AM_REGISTER_KERNEL(
        CpuLinearA16Bf16Avx2Fma,
        (A16LinearDef<true, false, false, A16KernelKind::kAvx2Fma>(
                "cpu::linear_bf16_wbf16_avx2_fma", 20,
                CpuFeatureSet::From({CpuFeature::kAvx2, CpuFeature::kFma}))))
AM_REGISTER_KERNEL(
        CpuLinearA16F16Fp32OutputAvx2Fma,
        (A16LinearDef<false, false, true, A16KernelKind::kAvx2Fma>(
                "cpu::linear_f16_wf16_out32_avx2_fma", 20,
                CpuFeatureSet::From({CpuFeature::kAvx2, CpuFeature::kFma, CpuFeature::kF16c}))))
AM_REGISTER_KERNEL(
        CpuLinearA16Bf16Fp32OutputAvx2Fma,
        (A16LinearDef<true, false, true, A16KernelKind::kAvx2Fma>(
                "cpu::linear_bf16_wbf16_out32_avx2_fma", 20,
                CpuFeatureSet::From({CpuFeature::kAvx2, CpuFeature::kFma}))))
AM_REGISTER_KERNEL(
        CpuLinearA16F16PackedIdentityAvx2Fma,
        (A16LinearDef<false, true, false, A16KernelKind::kAvx2Fma>(
                "cpu::linear_f16_wf16_packed_identity_avx2_fma", 20,
                CpuFeatureSet::From({CpuFeature::kAvx2, CpuFeature::kFma, CpuFeature::kF16c}))))
AM_REGISTER_KERNEL(
        CpuLinearA16Bf16PackedIdentityAvx2Fma,
        (A16LinearDef<true, true, false, A16KernelKind::kAvx2Fma>(
                "cpu::linear_bf16_wbf16_packed_identity_avx2_fma", 20,
                CpuFeatureSet::From({CpuFeature::kAvx2, CpuFeature::kFma}))))
AM_REGISTER_KERNEL(
        CpuLinearA16F16Fp32OutputPackedIdentityAvx2Fma,
        (A16LinearDef<false, true, true, A16KernelKind::kAvx2Fma>(
                "cpu::linear_f16_wf16_out32_packed_identity_avx2_fma", 20,
                CpuFeatureSet::From({CpuFeature::kAvx2, CpuFeature::kFma, CpuFeature::kF16c}))))
AM_REGISTER_KERNEL(
        CpuLinearA16Bf16Fp32OutputPackedIdentityAvx2Fma,
        (A16LinearDef<true, true, true, A16KernelKind::kAvx2Fma>(
                "cpu::linear_bf16_wbf16_out32_packed_identity_avx2_fma", 20,
                CpuFeatureSet::From({CpuFeature::kAvx2, CpuFeature::kFma}))))
#endif

#if defined(A16_HAS_AVX512BF16_KERNEL)
AM_REGISTER_KERNEL(
        CpuLinearA16Bf16Avx512Bf16,
        (A16LinearDef<true, false, false, A16KernelKind::kAvx512Bf16>(
                "cpu::linear_bf16_wbf16_avx512_bf16", 30,
                CpuFeatureSet::From({CpuFeature::kAvx512F, CpuFeature::kAvx512Bf16}))))
AM_REGISTER_KERNEL(
        CpuLinearA16Bf16Fp32OutputAvx512Bf16,
        (A16LinearDef<true, false, true, A16KernelKind::kAvx512Bf16>(
                "cpu::linear_bf16_wbf16_out32_avx512_bf16", 30,
                CpuFeatureSet::From({CpuFeature::kAvx512F, CpuFeature::kAvx512Bf16}))))
AM_REGISTER_KERNEL(
        CpuLinearA16Bf16PackedIdentityAvx512Bf16,
        (A16LinearDef<true, true, false, A16KernelKind::kAvx512Bf16>(
                "cpu::linear_bf16_wbf16_packed_identity_avx512_bf16", 30,
                CpuFeatureSet::From({CpuFeature::kAvx512F, CpuFeature::kAvx512Bf16}))))
AM_REGISTER_KERNEL(
        CpuLinearA16Bf16Fp32OutputPackedIdentityAvx512Bf16,
        (A16LinearDef<true, true, true, A16KernelKind::kAvx512Bf16>(
                "cpu::linear_bf16_wbf16_out32_packed_identity_avx512_bf16", 30,
                CpuFeatureSet::From({CpuFeature::kAvx512F, CpuFeature::kAvx512Bf16}))))
#endif

#if defined(A16_HAS_AVX512FP16_KERNEL)
AM_REGISTER_KERNEL(
        CpuLinearA16F16Avx512Fp16,
        (A16LinearDef<false, false, false, A16KernelKind::kAvx512Fp16>(
                "cpu::linear_f16_wf16_avx512_fp16", 30,
                CpuFeatureSet::From({CpuFeature::kAvx512F, CpuFeature::kAvx512Fp16}))))
AM_REGISTER_KERNEL(
        CpuLinearA16F16Fp32OutputAvx512Fp16,
        (A16LinearDef<false, false, true, A16KernelKind::kAvx512Fp16>(
                "cpu::linear_f16_wf16_out32_avx512_fp16", 30,
                CpuFeatureSet::From({CpuFeature::kAvx512F, CpuFeature::kAvx512Fp16}))))
AM_REGISTER_KERNEL(
        CpuLinearA16F16PackedIdentityAvx512Fp16,
        (A16LinearDef<false, true, false, A16KernelKind::kAvx512Fp16>(
                "cpu::linear_f16_wf16_packed_identity_avx512_fp16", 30,
                CpuFeatureSet::From({CpuFeature::kAvx512F, CpuFeature::kAvx512Fp16}))))
AM_REGISTER_KERNEL(
        CpuLinearA16F16Fp32OutputPackedIdentityAvx512Fp16,
        (A16LinearDef<false, true, true, A16KernelKind::kAvx512Fp16>(
                "cpu::linear_f16_wf16_out32_packed_identity_avx512_fp16", 30,
                CpuFeatureSet::From({CpuFeature::kAvx512F, CpuFeature::kAvx512Fp16}))))
#endif

#if defined(GEMM_HAS_AVX2_FMA_KERNEL)
AM_REGISTER_KERNEL(CpuLinearF32Avx2Optimized,
                   (MakeLinearDef<float, false>(
                           &LinearF32Entry, "cpu::linear_f32_w32_avx2_fma", 20,
                           CpuFeatureSet::From({CpuFeature::kAvx2, CpuFeature::kFma}),
                           &BuildLinearPreparedArgs<float, float, float,
                                                    PackingLayout::kNone,
                                                    &SelectLinearF32Avx2Kernel>)))
AM_REGISTER_KERNEL(
        CpuLinearF32PackedIdentityAvx2Optimized,
        (MakeLinearDef<float, true>(
                &LinearF32Entry, "cpu::linear_f32_w32_packed_identity_avx2_fma", 20,
                CpuFeatureSet::From({CpuFeature::kAvx2, CpuFeature::kFma}),
                &BuildLinearPreparedArgs<float, float, float,
                                         PackingLayout::kCpuIdentity,
                                         &SelectLinearF32Avx2Kernel>)))
#endif

#if defined(GEMM_HAS_AVX2_FMA_KERNEL)
AM_REGISTER_KERNEL(
        CpuLinearBf16Avx2Optimized,
        (MakeLinearDef<BFloat16, false>(
                &LinearF32Entry, "cpu::linear_f32_wbf16_avx2_fma", 20,
                CpuFeatureSet::From({CpuFeature::kAvx2, CpuFeature::kFma}),
                &BuildLinearPreparedArgs<float, BFloat16, float,
                                         PackingLayout::kNone,
                                         &SelectLinearBf16Avx2Kernel>)))
AM_REGISTER_KERNEL(
        CpuLinearBf16PackedIdentityAvx2Optimized,
        (MakeLinearDef<BFloat16, true>(
                &LinearF32Entry, "cpu::linear_f32_wbf16_packed_identity_avx2_fma", 20,
                CpuFeatureSet::From({CpuFeature::kAvx2, CpuFeature::kFma}),
                &BuildLinearPreparedArgs<float, BFloat16, float,
                                         PackingLayout::kCpuIdentity,
                                         &SelectLinearBf16Avx2Kernel>)))
#endif

#if defined(GEMM_HAS_A32_F16_AVX2_FMA_KERNEL)
AM_REGISTER_KERNEL(
        CpuLinearF16Avx2Optimized,
        (MakeLinearDef<Half, false>(
                &LinearF32Entry, "cpu::linear_f32_wf16_avx2_fma", 20,
                CpuFeatureSet::From({CpuFeature::kAvx2, CpuFeature::kFma, CpuFeature::kF16c}),
                &BuildLinearPreparedArgs<float, Half, float,
                                         PackingLayout::kNone,
                                         &SelectLinearF16Avx2Kernel>)))
AM_REGISTER_KERNEL(
        CpuLinearF16PackedIdentityAvx2Optimized,
        (MakeLinearDef<Half, true>(
                &LinearF32Entry, "cpu::linear_f32_wf16_packed_identity_avx2_fma", 20,
                CpuFeatureSet::From({CpuFeature::kAvx2, CpuFeature::kFma, CpuFeature::kF16c}),
                &BuildLinearPreparedArgs<float, Half, float,
                                         PackingLayout::kCpuIdentity,
                                         &SelectLinearF16Avx2Kernel>)))
#endif

} // namespace aethermind::cpu::detail
