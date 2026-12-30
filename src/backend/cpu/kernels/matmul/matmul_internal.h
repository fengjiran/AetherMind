#ifndef AETHERMIND_BACKEND_CPU_KERNELS_MATMUL_MATMUL_INTERNAL_H
#define AETHERMIND_BACKEND_CPU_KERNELS_MATMUL_MATMUL_INTERNAL_H

/// @file matmul_internal.h
/// @brief Backend-internal compute-ready MatMul arguments and batch runner.

#include "aethermind/base/check.h"
#include "aethermind/base/shape_and_stride.h"
#include "aethermind/base/status.h"
#include "aethermind/dtypes/data_type.h"
#include "backend/cpu/kernels/gemm/gemm_internal.h"
#if defined(GEMM_HAS_AVX2_FMA_KERNEL)
#include "backend/cpu/kernels/gemm/gemm_a32_b32_policy.h"
#endif

#include <array>
#include <cstddef>
#include <cstdint>
#include <type_traits>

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

/// @brief Whether `args`' accessed operand stride pairs are supported.
///
/// Degenerate extents are exempt: an empty batch or an empty output is never
/// written, and a zero-`k` reduction reads neither input, so the stride pairs
/// of the untouched operands carry no information. The binding-time builder
/// rejects every other inexpressible combination; the per-batch conversion
/// below is then a pure restatement.
constexpr bool IsGemmContractExpressible(const MatMulArgs& args) noexcept {
    if (args.batch_count == 0 || args.m == 0 || args.n == 0) {
        return true;
    }

    if (!IsSupportedGemmStridePair(args.output_m_stride, args.output_n_stride)) {
        return false;
    }

    if (args.k == 0) {
        return true;
    }
    return IsSupportedGemmStridePair(args.lhs_m_stride, args.lhs_k_stride) &&
           IsSupportedGemmStridePair(args.rhs_k_stride, args.rhs_n_stride);
}

template<size_t ElementBytes, typename GemmCallable>
Status RunBatchMatMul(const MatMulArgs& args, GemmCallable gemm_kernel) noexcept {
    if (args.batch_count == 0 || args.m == 0 || args.n == 0) {
        return Status::Ok();
    }
    AM_DCHECK(IsGemmContractExpressible(args));

    for (int64_t batch = 0; batch < args.batch_count; ++batch) {
        int64_t remainder = batch;
        // Binding bounds the accessed byte offsets. At zero K, the unused
        // input strides need not fit a signed offset and neither input is read.
        std::uintptr_t lhs_offset = 0;
        std::uintptr_t rhs_offset = 0;
        std::uintptr_t output_offset = 0;
        for (int32_t axis = args.batch_rank - 1; axis >= 0; --axis) {
            const auto coord = static_cast<std::uintptr_t>(remainder % args.batch_dims[axis]);
            remainder /= args.batch_dims[axis];
            lhs_offset += coord * static_cast<std::uintptr_t>(args.lhs_batch_strides[axis]);
            rhs_offset += coord * static_cast<std::uintptr_t>(args.rhs_batch_strides[axis]);
            output_offset += coord * static_cast<std::uintptr_t>(args.output_batch_strides[axis]);
        }

        GemmArgs gemm_args{
                .a = args.k == 0 ? nullptr : args.lhs + lhs_offset * ElementBytes,
                .b = args.k == 0 ? nullptr : args.rhs + rhs_offset * ElementBytes,
                .c = args.output + output_offset * ElementBytes,
                .m = args.m,
                .n = args.n,
                .k = args.k,
                .a_m_stride = args.lhs_m_stride,
                .a_k_stride = args.lhs_k_stride,
                .b_k_stride = args.rhs_k_stride,
                .b_n_stride = args.rhs_n_stride,
                .c_m_stride = args.output_m_stride,
                .c_n_stride = args.output_n_stride,
        };

        if constexpr (std::is_void_v<std::invoke_result_t<GemmCallable, const GemmArgs&>>) {
            gemm_kernel(gemm_args);
        } else {
            AM_RETURN_IF_ERROR(gemm_kernel(gemm_args));
        }
    }
    return Status::Ok();
}

/// @brief Executes a binding-specialized batched FP32 MatMul reference kernel.
inline Status RunMatMulF32Ref(const MatMulArgs& args) noexcept {
    return RunBatchMatMul<sizeof(float)>(args, RunGemmA32B32Ref);
}

/// @brief Executes a binding-specialized batched FP32 MatMul with scalar GEMM.
/// Eligible matrix layouts use FP32 accumulation. Other layouts and zero K
/// use the double-accumulation reference through the scalar GEMM driver.
inline Status RunMatMulA32B32Scalar(const MatMulArgs& args) noexcept {
    return RunBatchMatMul<sizeof(float)>(args, RunGemmA32B32Scalar);
}

/// @brief Executes batched MatMul with same-type FP16 or BF16 operands and output.
/// The caller binds all three tensors to `dtype`. GEMM accumulates in FP32
/// with separate multiply and add operations in ascending K order.
inline Status RunMatMulA16B16Ref(const MatMulArgs& args, DataType dtype) noexcept {
    return RunBatchMatMul<sizeof(uint16_t)>(
            args,
            [dtype](const GemmArgs& matrix) noexcept {
                return RunGemmA16B16Reference(GemmA16B16Args{
                        .gemm = matrix,
                        .operand_dtype = dtype,
                        .output_dtype = dtype,
                });
            });
}

#if defined(GEMM_HAS_AVX2_FMA_KERNEL)
/// @brief Executes a binding-specialized batched FP32 MatMul with AVX2/FMA GEMM.
/// Callers must check effective CPU support for both AVX2 and FMA.
inline Status RunMatMulA32B32Avx2(const MatMulArgs& args) noexcept {
    const GemmArgs probe{
            .m = args.m,
            .n = args.n,
            .k = args.k,
            .a_m_stride = args.lhs_m_stride,
            .a_k_stride = args.lhs_k_stride,
            .b_k_stride = args.rhs_k_stride,
            .b_n_stride = args.rhs_n_stride,
            .c_m_stride = args.output_m_stride,
            .c_n_stride = args.output_n_stride,
    };

    // All batches share the same extents and strides, so select the entry once.
    return RunBatchMatMul<sizeof(float)>(args, SelectGemmA32B32Avx2(probe));
}
#endif

} // namespace aethermind::cpu::detail

#endif // AETHERMIND_BACKEND_CPU_KERNELS_MATMUL_MATMUL_INTERNAL_H
