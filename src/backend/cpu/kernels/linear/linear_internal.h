#ifndef AETHERMIND_BACKEND_CPU_KERNELS_LINEAR_LINEAR_INTERNAL_H
#define AETHERMIND_BACKEND_CPU_KERNELS_LINEAR_LINEAR_INTERNAL_H

#include "aethermind/base/check.h"
#include "aethermind/base/status.h"
#include "backend/cpu/kernels/gemm/gemm_internal.h"

#include <cstddef>
#include <cstdint>

namespace aethermind::cpu::detail {

/// @brief Pre-validated arguments for one Linear kernel invocation.
///
/// Produced once by the registered KernelParamsBuilder and consumed on every
/// execution. `row_count` flattens input leading dimensions; rank-1 input is
/// represented by one row. The logical mapping is
/// `output[row, out] = sum(input[row, in] * weight[out, in])`.
///
/// Pointers are byte-addressed and borrow storage for the invocation; the
/// precision-specific entry defines dtype interpretation, alignment, and
/// object-access rules. F32 entries read all operands as naturally aligned
/// float storage; W16 entries read F32 input/output as aligned float storage
/// and 16-bit weight elements byte-safely. Strides count elements of the
/// corresponding operand.
struct LinearArgs {
    const std::byte* input{};
    const std::byte* weight{};
    std::byte* output{};
    int64_t row_count{};
    int64_t in_features{};
    int64_t out_features{};
    int64_t input_row_stride{};
    int64_t input_col_stride{1};
    int64_t weight_row_stride{};
    int64_t weight_col_stride{1};
    int64_t output_row_stride{};
    int64_t output_col_stride{1};
};

/// @brief Binding-time driver for one FP32 Linear invocation.
using LinearA32W32Driver = Status (*)(const LinearArgs&) noexcept;

/// @brief Binding-specialized F32 Linear invocation. The code pointer borrows the
///        same backend/library lifetime as the descriptor that prepared it.
struct LinearA32W32PreparedArgs {
    LinearArgs linear{};
    LinearA32W32Driver driver = nullptr;
};

/// @brief Selects the binding-time driver for validated FP32 Linear args.
///
/// The frozen reference conditions (empty extents, short K, non-unit
/// activation/output column strides, generic weight layouts) are applied
/// first. When `allow_avx2` is set in an AVX2/FMA build, the GEMM layout
/// selector binds the K- or N-contiguous entry; every other supported layout
/// keeps the scalar driver.
LinearA32W32Driver SelectLinearF32Driver(const LinearArgs& args,
                                         bool allow_avx2) noexcept;

/// @brief Runs the scalar FP32 Linear reference kernel through the GEMM
///        double-accumulation oracle.
///
/// `args` must have been produced by the binding-time params builder. A zero
/// `row_count` or `out_features` is a no-op. With zero `in_features`, the
/// kernel writes zero to every output element without reading input or weight.
Status RunLinearF32Ref(const LinearArgs& args) noexcept;

/// @brief Runs Linear as FP32 GEMM with a logical transpose of the weight.
///
/// The scalar GEMM accumulates in FP32 for supported strides and uses the
/// double-accumulation reference for zero K and other legal strides.
Status RunLinearF32Scalar(const LinearArgs& args) noexcept;
#if defined(GEMM_HAS_AVX2_FMA_KERNEL)
/// @brief Runs FP32 Linear through the K-contiguous RHS AVX2/FMA GEMM entry.
///
/// Binding selects this driver only when the bound strides satisfy the entry's
/// K-contiguous contract.
Status RunLinearF32Avx2RhsKContig(const LinearArgs& args) noexcept;

/// @brief Runs FP32 Linear through the N-contiguous RHS AVX2/FMA GEMM entry.
///
/// Binding selects this driver only when the bound strides satisfy the entry's
/// N-contiguous contract.
Status RunLinearF32Avx2RhsNContig(const LinearArgs& args) noexcept;
#endif

/// @brief Runs the scalar FP32-accumulating F16 Linear reference kernel.
///
/// Weight is byte-addressed as 16-bit elements; input/output are naturally
/// aligned float storage.
Status RunLinearF32F16Ref(const LinearArgs& args) noexcept;

/// @brief Runs the scalar FP32-accumulating BF16 Linear reference kernel.
///
/// Weight is byte-addressed as 16-bit elements; input/output are naturally
/// aligned float storage.
Status RunLinearF32Bf16Ref(const LinearArgs& args) noexcept;

#if defined(GEMM_HAS_AVX2_FMA_KERNEL)
/// @brief F32 x BF16 SIMD/blocking with full reference fallback on rejection.
Status RunLinearF32Bf16Avx2Fma(const LinearArgs& args) noexcept;
#endif
#if defined(GEMM_HAS_A32_F16_AVX2_FMA_KERNEL)
/// @brief F32 x F16 SIMD/blocking; requires AVX2/FMA/F16C.
Status RunLinearF32F16Avx2Fma(const LinearArgs& args) noexcept;
#endif

/// @brief Whether `args`' six Linear strides fit one GEMM contract.
///
/// Params builders must reject the inexpressible combinations; the execution
/// time conversion in MakeLinearGemmArgs is then a pure restatement.
constexpr bool IsGemmContractExpressible(const LinearArgs& args) noexcept {
    return IsSupportedGemmStridePair(args.input_row_stride, args.input_col_stride) &&
           IsSupportedGemmStridePair(args.weight_row_stride, args.weight_col_stride) &&
           IsSupportedGemmStridePair(args.output_row_stride, args.output_col_stride);
}

inline GemmArgs MakeLinearGemmArgs(const LinearArgs& args) noexcept {
    AM_DCHECK(args.row_count == 0 || args.out_features == 0 ||
              IsGemmContractExpressible(args));
    // Linear stores W as [N, K], while GEMM addresses its RHS as [K, N].
    return GemmArgs{
            .a = args.input,
            .b = args.weight,
            .c = args.output,
            .m = args.row_count,
            .n = args.out_features,
            .k = args.in_features,
            .a_m_stride = args.input_row_stride,
            .a_k_stride = args.input_col_stride,
            .b_k_stride = args.weight_col_stride,
            .b_n_stride = args.weight_row_stride,
            .c_m_stride = args.output_row_stride,
            .c_n_stride = args.output_col_stride,
    };
}

} // namespace aethermind::cpu::detail

#endif // AETHERMIND_BACKEND_CPU_KERNELS_LINEAR_LINEAR_INTERNAL_H
