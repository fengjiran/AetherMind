#ifndef AETHERMIND_BACKEND_CPU_KERNELS_LINEAR_LINEAR_INTERNAL_H
#define AETHERMIND_BACKEND_CPU_KERNELS_LINEAR_LINEAR_INTERNAL_H

#include "aethermind/base/status.h"
#include "aethermind/dtypes/data_type.h"

#include <cstddef>
#include <cstdint>

namespace aethermind::cpu::detail {

/// @brief Pre-validated FP32 arguments for one Linear kernel invocation.
///
/// Produced once by the registered KernelParamsBuilder and consumed on every
/// execution. `row_count` flattens input leading dimensions; rank-1 input is
/// represented by one row. The logical mapping is
/// `output[row, out] = sum(input[row, in] * weight[out, in])`.
struct LinearA32W32KernelArgs {
    const float* input{};
    const float* weight{};
    float* output{};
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
using LinearA32W32Driver = Status (*)(const LinearA32W32KernelArgs&) noexcept;

/// @brief Binding-specialized F32 Linear invocation. The code pointer borrows the
///        same backend/library lifetime as the descriptor that prepared it.
struct LinearA32W32PreparedArgs {
    LinearA32W32KernelArgs linear{};
    LinearA32W32Driver driver = nullptr;
};

/// @brief Selects the binding-time driver for validated FP32 Linear args.
///
/// The frozen reference conditions (empty extents, short K, non-unit
/// activation/output column strides, generic weight layouts) are applied
/// first. When `allow_avx2` is set in an AVX2/FMA build, the GEMM layout
/// selector binds the K- or N-contiguous entry; every other supported layout
/// keeps the scalar driver.
LinearA32W32Driver SelectLinearF32Driver(const LinearA32W32KernelArgs& args,
                                         bool allow_avx2) noexcept;

/// @brief Runs the scalar FP32 Linear reference kernel.
///
/// `args` must have been produced by the binding-time params builder. A zero
/// `row_count` or `out_features` is a no-op. With zero `in_features`, the
/// kernel writes zero to every output element without reading input or weight.
Status RunLinearF32Reference(const LinearA32W32KernelArgs& args) noexcept;

/// @brief Runs Linear as FP32 GEMM with a logical transpose of the weight.
///
/// The scalar GEMM accumulates in FP32 for supported strides and uses the
/// double-accumulation reference for zero K and other legal strides.
Status RunLinearF32Scalar(const LinearA32W32KernelArgs& args) noexcept;
#if defined(GEMM_HAS_AVX2_FMA_KERNEL)
/// @brief Runs FP32 Linear through the K-contiguous RHS AVX2/FMA GEMM entry.
///
/// Binding selects this driver only when the bound strides satisfy the entry's
/// K-contiguous contract.
Status RunLinearF32Avx2RhsKContiguous(const LinearA32W32KernelArgs& args) noexcept;

/// @brief Runs FP32 Linear through the N-contiguous RHS AVX2/FMA GEMM entry.
///
/// Binding selects this driver only when the bound strides satisfy the entry's
/// N-contiguous contract.
Status RunLinearF32Avx2RhsNContiguous(const LinearA32W32KernelArgs& args) noexcept;
#endif

/// @brief Pre-validated FP32-activation, reduced-precision-weight arguments.
///
/// Weight strides are element strides; `weight` is byte-addressed because raw
/// model storage need not contain live C++ Half/BFloat16 objects or meet their
/// alignment. The reference widens each element and accumulates in FP32.
/// FP32 input/output addresses that are accessed must satisfy alignof(float).
struct LinearA32W16KernelArgs {
    const float* input{};
    const std::byte* weight{};
    float* output{};
    DataType weight_dtype{};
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

/// @brief Runs the scalar FP32-accumulating F16/BF16 Linear reference kernel.
Status RunLinearF32W16Reference(const LinearA32W16KernelArgs& args) noexcept;

#if defined(GEMM_HAS_AVX2_FMA_KERNEL)
/// @brief F32 x BF16 SIMD/blocking with full reference fallback on rejection.
Status RunLinearF32Bf16Avx2Fma(const LinearA32W16KernelArgs& args) noexcept;
#endif
#if defined(GEMM_HAS_A32_F16_AVX2_FMA_KERNEL)
/// @brief F32 x F16 SIMD/blocking; requires AVX2/FMA/F16C.
Status RunLinearF32F16Avx2Fma(const LinearA32W16KernelArgs& args) noexcept;
#endif

} // namespace aethermind::cpu::detail

#endif // AETHERMIND_BACKEND_CPU_KERNELS_LINEAR_LINEAR_INTERNAL_H
