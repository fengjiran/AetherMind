#ifndef AETHERMIND_BACKEND_CPU_KERNELS_MATMUL_MATMUL_INTERNAL_H
#define AETHERMIND_BACKEND_CPU_KERNELS_MATMUL_MATMUL_INTERNAL_H

/// @file matmul_internal.h
/// @brief Backend-internal compute-ready MatMul arguments.

#include "aethermind/base/shape_and_stride.h"
#include "aethermind/base/status.h"
#include "aethermind/dtypes/data_type.h"

#include <array>
#include <cstddef>
#include <cstdint>

namespace aethermind::cpu::detail {

inline constexpr int32_t kMaxMatMulBatchRank =
        static_cast<int32_t>(ShapeAndStride::kMaxRank) - 2;

/// @brief Borrowed, pre-validated arguments for batched MatMul.
///
/// Strides count elements of the corresponding operand. The precision-specific
/// entry defines storage interpretation and alignment requirements.
/// Batch dimensions and input strides are right-aligned and broadcast-
/// normalized. A normalized zero input stride denotes a broadcast dimension.
/// Matrix strides describe the effective `[M, K] x [K, N]` operation, so
/// `transpose_rhs` is intentionally absent from this hot-path representation.
struct MatMulArgs {
    const std::byte* lhs{};
    const std::byte* rhs{};
    std::byte* output{};
    int64_t batch_count{};
    int64_t m{};
    int64_t n{};
    int64_t k{};
    int64_t lhs_m_stride{};
    int64_t lhs_k_stride{};
    int64_t rhs_k_stride{};
    int64_t rhs_n_stride{};
    int64_t output_m_stride{};
    int64_t output_n_stride{};
    int32_t batch_rank{};
    std::array<int64_t, kMaxMatMulBatchRank> batch_dims{};
    std::array<int64_t, kMaxMatMulBatchRank> lhs_batch_strides{};
    std::array<int64_t, kMaxMatMulBatchRank> rhs_batch_strides{};
    std::array<int64_t, kMaxMatMulBatchRank> output_batch_strides{};
};

/// @brief Executes a binding-specialized batched FP32 MatMul reference kernel.
Status RunMatMulF32Reference(const MatMulArgs& args) noexcept;

/// @brief Executes batched MatMul with same-type FP16 or BF16 operands and output.
/// The caller binds all three tensors to `dtype`. GEMM accumulates in FP32
/// with separate multiply and add operations in ascending K order.
Status RunMatMulA16B16Reference(const MatMulArgs& args, DataType dtype) noexcept;

/// @brief Executes a binding-specialized batched FP32 MatMul with scalar GEMM.
/// Eligible matrix layouts use FP32 accumulation. Other layouts and zero K
/// use the double-accumulation reference through the scalar GEMM driver.
Status RunMatMulA32B32Scalar(const MatMulArgs& args) noexcept;

#if defined(GEMM_HAS_AVX2_FMA_KERNEL)
/// @brief Executes a binding-specialized batched FP32 MatMul with AVX2/FMA GEMM.
/// Callers must check effective CPU support for both AVX2 and FMA. The GEMM
/// driver handles layout selection and fallback for each batch matrix.
Status RunMatMulA32B32Avx2Fma(const MatMulArgs& args) noexcept;
#endif

} // namespace aethermind::cpu::detail

#endif // AETHERMIND_BACKEND_CPU_KERNELS_MATMUL_MATMUL_INTERNAL_H
