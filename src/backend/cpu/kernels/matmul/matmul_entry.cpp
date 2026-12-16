#include "aethermind/backend/cpu/kernels/common/alias_utils.h"
#include "aethermind/backend/cpu/kernels/common/layout_utils.h"
#include "aethermind/backend/kernel_context.h"
#include "aethermind/backend/kernel_static_registration.h"
#include "aethermind/backend/kernel_types.h"
#include "aethermind/base/check.h"
#include "aethermind/dtypes/bfloat16.h"
#include "aethermind/dtypes/half.h"
#include "aethermind/operators/op_params.h"
#include "matmul_gemm_internal.h"
#include "matmul_internal.h"
#include "utils/overflow_check.h"

#include <algorithm>
#include <cstddef>
#include <new>
#include <string_view>
#include <type_traits>

namespace aethermind::cpu::detail {
namespace {

Status BuildMatMulMetadata(const OpParams& params, std::vector<std::byte>& attrs) {
    const auto* matmul_params = std::get_if<MatMulParams>(&params);
    if (matmul_params == nullptr) {
        return Status::InvalidArgument("MatMul kernel requires MatMulParams");
    }

    attrs.assign(1, static_cast<std::byte>(matmul_params->transpose_rhs ? 1U : 0U));
    return Status::Ok();
}

Status BuildMatMulArgs(const KernelParamsBuildContext& context, DataType dtype,
                       void* params_buffer) noexcept {
    if (context.attrs.size() != 1) {
        return Status::InvalidArgument(
                "MatMulKernelEntry requires transpose_rhs metadata");
    }

    const auto transpose_rhs = std::to_integer<uint8_t>(context.attrs[0]);
    if (transpose_rhs > 1) {
        return Status::InvalidArgument(
                "MatMulKernelEntry has invalid transpose_rhs metadata");
    }

    if (context.inputs.size() != 2 || context.outputs.size() != 1) {
        return Status::InvalidArgument(
                "MatMul requires 2 inputs and 1 output");
    }

    const TensorView& lhs = context.inputs[0];
    const TensorView& rhs = context.inputs[1];
    const MutableTensorView& output = context.outputs[0];
    if (!lhs.is_valid() || !rhs.is_valid() || !output.is_valid()) {
        return Status::InvalidArgument(
                "MatMulKernelEntry requires valid TensorViews");
    }

    if (lhs.dtype() != dtype || rhs.dtype() != dtype || output.dtype() != dtype) {
        return Status::InvalidArgument(
                "MatMulKernelEntry requires both inputs and the output to match the kernel dtype");
    }

    if (lhs.rank() < 2 || rhs.rank() < 2) {
        return Status::InvalidArgument(
                "MatMulKernelEntry requires input rank >= 2");
    }

    const int32_t lhs_rank = lhs.rank();
    const int32_t rhs_rank = rhs.rank();
    const int32_t lhs_batch_rank = lhs_rank - 2;
    const int32_t rhs_batch_rank = rhs_rank - 2;
    const int32_t batch_rank = std::max(lhs_batch_rank, rhs_batch_rank);
    if (output.rank() != batch_rank + 2) {
        return Status::InvalidArgument(
                "MatMulKernelEntry output rank does not match broadcast rank");
    }

    const int64_t m = lhs.dim(lhs_rank - 2);
    const int64_t k = lhs.dim(lhs_rank - 1);
    const int32_t rhs_k_axis = transpose_rhs == 0 ? rhs_rank - 2 : rhs_rank - 1;
    const int32_t rhs_n_axis = transpose_rhs == 0 ? rhs_rank - 1 : rhs_rank - 2;
    if (rhs.dim(rhs_k_axis) != k) {
        return Status::InvalidArgument(
                "MatMul inner dimensions must be equal");
    }

    const int64_t n = rhs.dim(rhs_n_axis);
    if (output.dim(batch_rank) != m || output.dim(batch_rank + 1) != n) {
        return Status::InvalidArgument(
                "MatMulKernelEntry output matrix shape is incorrect");
    }

    MatMulArgs built_args{
            .lhs = static_cast<const std::byte*>(lhs.data()),
            .rhs = static_cast<const std::byte*>(rhs.data()),
            .output = static_cast<std::byte*>(output.data()),
            .batch_count = 1,
            .m = m,
            .n = n,
            .k = k,
            .lhs_m_stride = lhs.stride(lhs_rank - 2),
            .lhs_k_stride = lhs.stride(lhs_rank - 1),
            .rhs_k_stride = rhs.stride(rhs_k_axis),
            .rhs_n_stride = rhs.stride(rhs_n_axis),
            .output_m_stride = output.stride(batch_rank),
            .output_n_stride = output.stride(batch_rank + 1),
            .batch_rank = batch_rank,
    };

    for (int32_t axis = 0; axis < batch_rank; ++axis) {
        const int32_t lhs_axis = axis - (batch_rank - lhs_batch_rank);
        const int32_t rhs_axis = axis - (batch_rank - rhs_batch_rank);
        const int64_t lhs_dim = lhs_axis < 0 ? 1 : lhs.dim(lhs_axis);
        const int64_t rhs_dim = rhs_axis < 0 ? 1 : rhs.dim(rhs_axis);
        if (lhs_dim != rhs_dim && lhs_dim != 1 && rhs_dim != 1) {
            return Status::InvalidArgument(
                    "MatMul batch dimensions must be broadcastable");
        }

        const int64_t batch_dim = lhs_dim == 1 ? rhs_dim : lhs_dim;
        if (output.dim(axis) != batch_dim) {
            return Status::InvalidArgument(
                    "MatMulKernelEntry output batch shape is incorrect");
        }

        built_args.batch_dims[axis] = batch_dim;
        built_args.lhs_batch_strides[axis] =
                lhs_axis < 0 || lhs_dim == 1 ? 0 : lhs.stride(lhs_axis);
        built_args.rhs_batch_strides[axis] =
                rhs_axis < 0 || rhs_dim == 1 ? 0 : rhs.stride(rhs_axis);
        built_args.output_batch_strides[axis] = output.stride(axis);

        int64_t next_batch_count = 0;
        if (CheckOverflowMul(built_args.batch_count, batch_dim, &next_batch_count)) {
            return Status::InvalidArgument(
                    "MatMulKernelEntry batch count overflow");
        }
        built_args.batch_count = next_batch_count;
    }

    const bool has_output_elements =
            built_args.batch_count != 0 && built_args.m != 0 && built_args.n != 0;
    if (!has_output_elements) {
        ::new (params_buffer) MatMulArgs(built_args);
        return Status::Ok();
    }

    if (dtype == DataType::Float32()) {
        AM_RETURN_IF_ERROR(ValidateF32GemmAlignment(context.inputs, context.outputs, "MatMulKernelEntry"));
    }

    // Only an invocation that actually computes needs one unit stride per
    // accessed operand; empty batches, empty outputs and zero-K reductions all
    // returned above.
    if (!IsGemmContractExpressible(built_args)) {
        return Status::InvalidArgument(
                "MatMul requires every operand to carry exactly one unit stride");
    }

    AM_ASSIGN_OR_RETURN(const StridedAddressFootprint output_footprint,
                        BuildStridedAddressFootprint(output, "MatMulKernelEntry output"));
    AM_RETURN_IF_ERROR(ValidateLayoutInjectivity(
            "CPU MatMul", output_footprint.injectivity(), "output"));

    if (built_args.k != 0) {
        AM_ASSIGN_OR_RETURN(const StridedAddressFootprint lhs_footprint,
                            BuildStridedAddressFootprint(lhs, "MatMulKernelEntry lhs"));
        AM_ASSIGN_OR_RETURN(const StridedAddressFootprint rhs_footprint,
                            BuildStridedAddressFootprint(rhs, "MatMulKernelEntry rhs"));
        AM_RETURN_IF_ERROR(ValidateStridedDisjoint(
                "CPU MatMul", output_footprint, "output", lhs_footprint, "lhs"));
        AM_RETURN_IF_ERROR(ValidateStridedDisjoint(
                "CPU MatMul", output_footprint, "output", rhs_footprint, "rhs"));
    }

    ::new (params_buffer) MatMulArgs(built_args);
    return Status::Ok();
}

template<typename T>
Status BuildMatMulReferenceArgs(const KernelParamsBuildContext& context,
                                void* params_buffer) noexcept {
    return BuildMatMulArgs(context, DataType::Make<T>(), params_buffer);
}

Status MatMulF32ReferenceEntry(const KernelContext& context) noexcept {
    const auto* args = static_cast<const MatMulArgs*>(context.kernel_params);
    AM_DCHECK(args != nullptr);
    return RunMatMulF32Reference(*args);
}

Status MatMulF32ScalarEntry(const KernelContext& context) noexcept {
    const auto* args = static_cast<const MatMulArgs*>(context.kernel_params);
    AM_DCHECK(args != nullptr);
    return RunMatMulA32B32Scalar(*args);
}

#if defined(GEMM_HAS_AVX2_FMA_KERNEL)
Status MatMulF32Avx2FmaEntry(const KernelContext& context) noexcept {
    const auto* args = static_cast<const MatMulArgs*>(context.kernel_params);
    AM_DCHECK(args != nullptr);
    return RunMatMulA32B32Avx2Fma(*args);
}
#endif

template<typename T>
Status MatMulA16B16ReferenceEntry(const KernelContext& context) noexcept {
    const auto* args = static_cast<const MatMulArgs*>(context.kernel_params);
    AM_DCHECK(args != nullptr);
    return RunMatMulA16B16Reference(*args, DataType::Make<T>());
}

template<typename T>
KernelDef MakeMatMulReferenceDef(KernelFunc entry, std::string_view name) {
    const auto dtype = DataType::Make<T>();
    return KernelDef{
            .op_type = OpType::kMatMul,
            .selector = KernelSelector{
                    .device_type = DeviceType::kCPU,
                    .act_dtype = dtype,
                    .output_dtype = dtype,
                    .weight_dtype = dtype,
                    .weight_format = WeightFormat::kPlain,
                    .phase = ExecPhase::kBoth,
            },
            .kernel_func = entry,
            .priority = 10,
            .params_size = sizeof(MatMulArgs),
            .params_builder = &BuildMatMulReferenceArgs<T>,
            .metadata_builder = &BuildMatMulMetadata,
            .name = name,
    };
}

KernelDef MakeMatMulF32OptimizedDef(KernelFunc entry, int priority,
                                    CpuFeatureSet requirements,
                                    std::string_view name) {
    return KernelDef{
            .op_type = OpType::kMatMul,
            .selector = KernelSelector{
                    .device_type = DeviceType::kCPU,
                    .act_dtype = DataType::Float32(),
                    .output_dtype = DataType::Float32(),
                    .weight_dtype = DataType::Float32(),
                    .weight_format = WeightFormat::kPlain,
                    .phase = ExecPhase::kBoth,
            },
            .cpu_requirements = requirements,
            .kernel_func = entry,
            .priority = priority,
            .params_size = sizeof(MatMulArgs),
            .params_builder = &BuildMatMulReferenceArgs<float>,
            .metadata_builder = &BuildMatMulMetadata,
            .name = name,
    };
}

} // namespace

static_assert(std::is_trivially_destructible_v<MatMulArgs>);
static_assert(sizeof(MatMulArgs) <= kMaxKernelParamsSize);
static_assert(alignof(MatMulArgs) <= alignof(std::max_align_t));

AM_REGISTER_KERNEL(
        CpuMatMulF16Reference,
        MakeMatMulReferenceDef<Half>(&MatMulA16B16ReferenceEntry<Half>, "cpu::matmul_f16_reference"));
AM_REGISTER_KERNEL(
        CpuMatMulBf16Reference,
        MakeMatMulReferenceDef<BFloat16>(&MatMulA16B16ReferenceEntry<BFloat16>, "cpu::matmul_bf16_reference"));

// Scalar keeps FP32 accumulation for every reference-legal layout and falls
// back to the double-accumulation reference itself; it covers hosts without
// AVX2/FMA. AVX2/FMA wins on vector hosts and uses the layout selector once
// per batch.
AM_REGISTER_KERNEL(
        CpuMatMulF32Scalar,
        MakeMatMulF32OptimizedDef(&MatMulF32ScalarEntry, 10, CpuFeatureSet{},
                                  "cpu::matmul_f32_scalar"));
#if defined(GEMM_HAS_AVX2_FMA_KERNEL)
AM_REGISTER_KERNEL(
        CpuMatMulF32Avx2Fma,
        MakeMatMulF32OptimizedDef(&MatMulF32Avx2FmaEntry, 20,
                                  CpuFeatureSet::From({CpuFeature::kAvx2, CpuFeature::kFma}),
                                  "cpu::matmul_f32_avx2_fma"));
#endif

} // namespace aethermind::cpu::detail
